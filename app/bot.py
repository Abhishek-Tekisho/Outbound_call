"""
AI Outbound Voice Agent Pipeline.
Main event-driven conversation loop with barge-in support.
"""
import asyncio
import json
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
from fastapi import WebSocket

from app.config import config
from app.stt import DeepgramSTTService, TranscriptionResult, VADEvent, VADState
from app.tts import CoquiTTSService, AudioChunk
from app.llm import OpenAILLMService, LLMResponse, ConversationAction, ConversationIntent
from app.knowledge import knowledge_base
from app.conversation import conversation_manager, ConversationPhase, TurnType
from app.call_handler import TwilioCallHandler, CallMetadata, AnsweredBy


class PipelineState(Enum):
    """Voice pipeline states."""
    INITIALIZING = "initializing"
    GREETING = "greeting"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    WAITING = "waiting"
    ENDING = "ending"
    ENDED = "ended"


@dataclass
class PipelineConfig:
    """Pipeline configuration."""
    greeting_message: str = "Hello! This is an AI assistant. How can I help you today?"
    voicemail_message: str = "Hello, this is an AI assistant calling. Please call us back at your convenience. Thank you."
    closing_message: str = "Thank you for your time. Have a great day. Goodbye!"
    max_silence_seconds: float = 10.0
    barge_in_enabled: bool = True


class VoiceAgentPipeline:
    """
    Event-driven voice agent pipeline.
    
    Flow: Audio → STT → LLM → Knowledge → Response → TTS → Audio
    Supports barge-in (interruption) during TTS playback.
    """
    
    def __init__(
        self,
        websocket: WebSocket,
        call_sid: str,
        phone_number: str,
        system_prompt: str = "",
        initial_greeting: Optional[str] = None,
    ):
        self.websocket = websocket
        self.call_sid = call_sid
        self.phone_number = phone_number
        self.system_prompt = system_prompt
        
        self.pipeline_config = PipelineConfig(
            greeting_message=initial_greeting or PipelineConfig().greeting_message,
        )
        
        self._state = PipelineState.INITIALIZING
        self._stream_sid: Optional[str] = None
        self._running = False
        
        self.stt = DeepgramSTTService(
            on_transcript=self._on_transcript,
            on_speech_start=self._on_speech_start,
            on_speech_end=self._on_speech_end,
        )
        
        self.tts = CoquiTTSService(
            on_audio_chunk=self._on_audio_chunk,
            on_generation_complete=self._on_tts_complete,
            on_interrupted=self._on_tts_interrupted,
        )
        
        self.llm = OpenAILLMService(custom_system_prompt=system_prompt)
        
        self._pending_transcript = ""
        self._is_caller_speaking = False
        self._silence_timer: Optional[asyncio.Task] = None
        
    async def start(self) -> None:
        """Start the voice pipeline."""
        print(f"[Pipeline] Starting for call {self.call_sid}")
        self._running = True
        
        conversation_manager.create_session(
            call_sid=self.call_sid,
            phone_number=self.phone_number,
            metadata={"system_prompt": self.system_prompt},
        )
        
        await knowledge_base.initialize()
        
        await self.stt.connect()
        await self.tts.initialize()
        
        self._state = PipelineState.INITIALIZING
    
    async def process_media_message(self, message: Dict[str, Any]) -> None:
        """
        Process incoming Twilio media WebSocket message.
        Routes to appropriate handler based on event type.
        """
        event = message.get("event")
        
        if event == "connected":
            print("[Pipeline] WebSocket connected")
            
        elif event == "start":
            self._stream_sid = message.get("streamSid")
            start_data = message.get("start", {})
            print(f"[Pipeline] Stream started: {self._stream_sid}")
            
            self._state = PipelineState.GREETING
            await self._speak_greeting()
            
        elif event == "media":
            payload = message.get("media", {}).get("payload", "")
            if payload:
                await self.stt.send_audio_base64(payload)
                
        elif event == "mark":
            mark_name = message.get("mark", {}).get("name", "")
            await self._on_mark_received(mark_name)
            
        elif event == "stop":
            print("[Pipeline] Stream stopped")
            await self.stop()
    
    async def _speak_greeting(self) -> None:
        """Speak the initial greeting."""
        self._state = PipelineState.SPEAKING
        
        greeting = self.pipeline_config.greeting_message
        conversation_manager.add_agent_turn(self.call_sid, greeting)
        
        await self._speak(greeting)
        
        self._state = PipelineState.LISTENING
        self._start_silence_timer()
    
    async def _on_transcript(self, result: TranscriptionResult) -> None:
        """Handle transcription result from Deepgram."""
        if not result.text:
            return
        
        if result.is_final:
            self._pending_transcript += " " + result.text
            self._pending_transcript = self._pending_transcript.strip()
            
            if result.speech_final:
                await self._process_utterance(self._pending_transcript)
                self._pending_transcript = ""
        else:
            pass
    
    async def _on_speech_start(self) -> None:
        """Handle speech start (VAD event)."""
        self._is_caller_speaking = True
        self._cancel_silence_timer()
        
        if self._state == PipelineState.SPEAKING and self.pipeline_config.barge_in_enabled:
            print("[Pipeline] Barge-in detected - interrupting TTS")
            self.tts.interrupt()
            await self._send_clear()
            self._state = PipelineState.LISTENING
    
    async def _on_speech_end(self) -> None:
        """Handle speech end (VAD event)."""
        self._is_caller_speaking = False
    
    async def _process_utterance(self, text: str) -> None:
        """
        Process a complete caller utterance.
        Main conversation loop: STT → LLM → KB → Response → TTS
        """
        if not text.strip():
            return
        
        print(f"[Pipeline] Caller: {text}")
        self._state = PipelineState.PROCESSING
        
        history = conversation_manager.get_conversation_history(self.call_sid)
        
        response = await self.llm.generate_response(
            user_message=text,
            conversation_history=history,
        )
        
        if response.requires_knowledge:
            context = await knowledge_base.get_context(
                query=response.knowledge_query or text,
                call_sid=self.call_sid,
            )
            
            if context:
                conversation_manager.add_context(self.call_sid, context)
                response = await self.llm.generate_response(
                    user_message=text,
                    context=context,
                    conversation_history=history,
                )
        
        conversation_manager.add_caller_turn(
            self.call_sid,
            text,
            intent=response.intent.value,
        )
        
        await self._handle_response(response)
    
    async def _handle_response(self, response: LLMResponse) -> None:
        """Handle LLM response and take appropriate action."""
        
        if response.action == ConversationAction.END_CALL:
            await self._end_call(response.text or self.pipeline_config.closing_message)
            return
        
        if response.action == ConversationAction.SCHEDULE_CALLBACK:
            conversation_manager.set_outcome(self.call_sid, "callback_requested")
        
        if response.text:
            print(f"[Pipeline] Agent: {response.text}")
            conversation_manager.add_agent_turn(self.call_sid, response.text)
            
            self._state = PipelineState.SPEAKING
            await self._speak(response.text)
        
        self._state = PipelineState.LISTENING
        self._start_silence_timer()
    
    async def _speak(self, text: str) -> None:
        """Generate and stream TTS audio."""
        async for chunk in self.tts.synthesize_stream(text):
            if not self._running:
                break
            await self._send_audio(chunk.data)
        
        await self._send_mark("speech_end")
    
    async def _send_audio(self, audio_bytes: bytes) -> None:
        """Send audio to Twilio via WebSocket."""
        if not self._stream_sid:
            return
        
        import base64
        payload = base64.b64encode(audio_bytes).decode("utf-8")
        
        message = {
            "event": "media",
            "streamSid": self._stream_sid,
            "media": {
                "payload": payload,
            },
        }
        
        await self.websocket.send_text(json.dumps(message))
    
    async def _send_mark(self, name: str) -> None:
        """Send a mark message to track audio playback."""
        if not self._stream_sid:
            return
        
        message = {
            "event": "mark",
            "streamSid": self._stream_sid,
            "mark": {
                "name": name,
            },
        }
        
        await self.websocket.send_text(json.dumps(message))
    
    async def _send_clear(self) -> None:
        """Send clear message to stop audio playback (barge-in)."""
        if not self._stream_sid:
            return
        
        message = {
            "event": "clear",
            "streamSid": self._stream_sid,
        }
        
        await self.websocket.send_text(json.dumps(message))
    
    async def _on_mark_received(self, mark_name: str) -> None:
        """Handle mark acknowledgment from Twilio."""
        if mark_name == "speech_end":
            if self._state == PipelineState.SPEAKING:
                self._state = PipelineState.LISTENING
    
    async def _on_audio_chunk(self, chunk: AudioChunk) -> None:
        """Handle TTS audio chunk (already handled in _speak loop)."""
        pass
    
    async def _on_tts_complete(self) -> None:
        """Handle TTS generation complete."""
        pass
    
    async def _on_tts_interrupted(self) -> None:
        """Handle TTS interruption (barge-in)."""
        last_turn = conversation_manager.get_session(self.call_sid)
        if last_turn and last_turn.turns:
            last_turn.turns[-1].was_interrupted = True
    
    def _start_silence_timer(self) -> None:
        """Start timer for silence detection."""
        self._cancel_silence_timer()
        self._silence_timer = asyncio.create_task(self._silence_timeout())
    
    def _cancel_silence_timer(self) -> None:
        """Cancel silence timer."""
        if self._silence_timer:
            self._silence_timer.cancel()
            self._silence_timer = None
    
    async def _silence_timeout(self) -> None:
        """Handle silence timeout - prompt user or end call."""
        try:
            await asyncio.sleep(self.pipeline_config.max_silence_seconds)
            
            if self._state == PipelineState.LISTENING:
                if conversation_manager.is_caller_silent(self.call_sid, threshold_seconds=15.0):
                    await self._end_call("I haven't heard from you. I'll let you go. Goodbye!")
                else:
                    prompt = "Are you still there?"
                    conversation_manager.add_agent_turn(self.call_sid, prompt)
                    await self._speak(prompt)
                    self._start_silence_timer()
                    
        except asyncio.CancelledError:
            pass
    
    async def _end_call(self, closing_message: str) -> None:
        """End the call gracefully."""
        self._state = PipelineState.ENDING
        self._cancel_silence_timer()
        
        print(f"[Pipeline] Ending call: {closing_message}")
        
        conversation_manager.add_agent_turn(self.call_sid, closing_message)
        await self._speak(closing_message)
        
        session = conversation_manager.end_session(self.call_sid)
        if session and not session.outcome:
            session.outcome = "completed"
        
        self._state = PipelineState.ENDED
        await self.stop()
    
    async def handle_voicemail(self) -> None:
        """Handle voicemail detection."""
        print("[Pipeline] Voicemail detected")
        
        conversation_manager.update_phase(self.call_sid, ConversationPhase.ENDED)
        conversation_manager.set_outcome(self.call_sid, "voicemail")
        
        await self._speak(self.pipeline_config.voicemail_message)
        
        await self.stop()
    
    async def stop(self) -> None:
        """Stop the pipeline."""
        self._running = False
        self._cancel_silence_timer()
        
        await self.stt.disconnect()
        
        knowledge_base.clear_session(self.call_sid)
        
        print(f"[Pipeline] Stopped for call {self.call_sid}")
    
    @property
    def state(self) -> PipelineState:
        """Current pipeline state."""
        return self._state
    
    @property
    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._running


async def create_voice_pipeline(
    websocket: WebSocket,
    call_sid: str,
    phone_number: str,
    system_prompt: str = "",
    initial_greeting: Optional[str] = None,
) -> VoiceAgentPipeline:
    """
    Factory function to create and start a voice pipeline.
    
    Args:
        websocket: FastAPI WebSocket connection
        call_sid: Twilio call SID
        phone_number: Destination phone number
        system_prompt: Custom system prompt for LLM
        initial_greeting: Optional custom greeting message
    
    Returns:
        Started VoiceAgentPipeline instance
    """
    pipeline = VoiceAgentPipeline(
        websocket=websocket,
        call_sid=call_sid,
        phone_number=phone_number,
        system_prompt=system_prompt,
        initial_greeting=initial_greeting,
    )
    
    await pipeline.start()
    return pipeline
