"""
Deepgram Speech-to-Text Service with VAD and Noise Reduction.
Handles real-time audio streaming and voice activity detection.
"""
import asyncio
import json
import base64
from typing import Callable, Optional, AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
import aiohttp

from app.config import config


class VADState(Enum):
    """Voice Activity Detection states."""
    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH = "speech"
    SPEECH_END = "speech_end"


@dataclass
class TranscriptionResult:
    """Result from speech-to-text processing."""
    text: str
    is_final: bool
    confidence: float
    speech_final: bool  # True when speaker finished utterance
    words: list = field(default_factory=list)
    duration: float = 0.0


@dataclass
class VADEvent:
    """Voice Activity Detection event."""
    state: VADState
    timestamp: float


class DeepgramSTTService:
    """
    Deepgram STT service with VAD and noise reduction.
    Provides real-time transcription with voice activity detection.
    """
    
    DEEPGRAM_WS_URL = "wss://api.deepgram.com/v1/listen"
    
    def __init__(
        self,
        on_transcript: Optional[Callable[[TranscriptionResult], None]] = None,
        on_vad_event: Optional[Callable[[VADEvent], None]] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        on_speech_end: Optional[Callable[[], None]] = None,
    ):
        self.on_transcript = on_transcript
        self.on_vad_event = on_vad_event
        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end
        
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._current_vad_state = VADState.SILENCE
        
    def _build_url(self) -> str:
        """Build Deepgram WebSocket URL with parameters."""
        params = {
            "model": config.deepgram.model,
            "language": config.deepgram.language,
            "punctuate": str(config.deepgram.punctuate).lower(),
            "interim_results": str(config.deepgram.interim_results).lower(),
            "endpointing": str(config.deepgram.endpointing),
            "vad_events": str(config.deepgram.vad_events).lower(),
            "smart_format": str(config.deepgram.smart_format).lower(),
            "filler_words": str(config.deepgram.filler_words).lower(),
            "encoding": "mulaw",
            "sample_rate": "8000",
            "channels": "1",
        }
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{self.DEEPGRAM_WS_URL}?{query}"
    
    async def connect(self) -> bool:
        """Establish WebSocket connection to Deepgram."""
        try:
            self._session = aiohttp.ClientSession()
            headers = {
                "Authorization": f"Token {config.deepgram.api_key}",
            }
            self._ws = await self._session.ws_connect(
                self._build_url(),
                headers=headers,
            )
            self._running = True
            asyncio.create_task(self._receive_loop())
            return True
        except Exception as e:
            print(f"[STT] Connection failed: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Close WebSocket connection."""
        self._running = False
        if self._ws:
            await self._ws.close()
            self._ws = None
        if self._session:
            await self._session.close()
            self._session = None
    
    async def send_audio(self, audio_data: bytes) -> None:
        """
        Send audio data to Deepgram for transcription.
        Audio should be 8kHz mulaw encoded (Twilio format).
        """
        if self._ws and self._running:
            try:
                await self._ws.send_bytes(audio_data)
            except Exception as e:
                print(f"[STT] Send error: {e}")
    
    async def send_audio_base64(self, audio_b64: str) -> None:
        """Send base64-encoded audio data."""
        audio_bytes = base64.b64decode(audio_b64)
        await self.send_audio(audio_bytes)
    
    async def finalize(self) -> None:
        """Send finalize message to get final transcript."""
        if self._ws and self._running:
            await self._ws.send_str(json.dumps({"type": "CloseStream"}))
    
    async def _receive_loop(self) -> None:
        """Process incoming messages from Deepgram."""
        while self._running and self._ws:
            try:
                msg = await self._ws.receive()
                
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await self._handle_message(json.loads(msg.data))
                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    print(f"[STT] WebSocket error: {msg.data}")
                    break
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[STT] Receive error: {e}")
                break
    
    async def _handle_message(self, data: dict) -> None:
        """Handle incoming Deepgram message."""
        msg_type = data.get("type", "")
        
        if msg_type == "Results":
            await self._handle_transcription(data)
        elif msg_type == "SpeechStarted":
            await self._handle_speech_started(data)
        elif msg_type == "UtteranceEnd":
            await self._handle_utterance_end(data)
        elif msg_type == "Metadata":
            pass  # Initial connection metadata
        elif msg_type == "Error":
            print(f"[STT] Deepgram error: {data}")
    
    async def _handle_transcription(self, data: dict) -> None:
        """Process transcription result."""
        channel = data.get("channel", {})
        alternatives = channel.get("alternatives", [])
        
        if not alternatives:
            return
        
        alt = alternatives[0]
        transcript = alt.get("transcript", "").strip()
        
        if not transcript:
            return
        
        result = TranscriptionResult(
            text=transcript,
            is_final=data.get("is_final", False),
            confidence=alt.get("confidence", 0.0),
            speech_final=data.get("speech_final", False),
            words=alt.get("words", []),
            duration=data.get("duration", 0.0),
        )
        
        if self.on_transcript:
            await self._call_handler(self.on_transcript, result)
    
    async def _handle_speech_started(self, data: dict) -> None:
        """Handle speech start VAD event."""
        self._current_vad_state = VADState.SPEECH_START
        
        event = VADEvent(
            state=VADState.SPEECH_START,
            timestamp=data.get("timestamp", 0.0),
        )
        
        if self.on_vad_event:
            await self._call_handler(self.on_vad_event, event)
        
        if self.on_speech_start:
            await self._call_handler(self.on_speech_start)
    
    async def _handle_utterance_end(self, data: dict) -> None:
        """Handle utterance end VAD event."""
        self._current_vad_state = VADState.SPEECH_END
        
        event = VADEvent(
            state=VADState.SPEECH_END,
            timestamp=data.get("last_word_end", 0.0),
        )
        
        if self.on_vad_event:
            await self._call_handler(self.on_vad_event, event)
        
        if self.on_speech_end:
            await self._call_handler(self.on_speech_end)
    
    async def _call_handler(self, handler: Callable, *args) -> None:
        """Call handler, supporting both sync and async functions."""
        if asyncio.iscoroutinefunction(handler):
            await handler(*args)
        else:
            handler(*args)
    
    @property
    def is_speaking(self) -> bool:
        """Check if speaker is currently speaking."""
        return self._current_vad_state in (VADState.SPEECH_START, VADState.SPEECH)
    
    @property
    def is_connected(self) -> bool:
        """Check if connected to Deepgram."""
        return self._ws is not None and self._running
