"""
Twilio Call Handler.
Manages call states, media streams, and telephony events.
"""
import asyncio
import json
import base64
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream

from app.config import config


class CallState(Enum):
    """Call state machine states."""
    INITIATED = "initiated"
    RINGING = "ringing"
    IN_PROGRESS = "in_progress"
    VOICEMAIL = "voicemail"
    BUSY = "busy"
    NO_ANSWER = "no_answer"
    FAILED = "failed"
    COMPLETED = "completed"
    CANCELED = "canceled"


class CallDirection(Enum):
    """Call direction."""
    OUTBOUND = "outbound"
    INBOUND = "inbound"


class AnsweredBy(Enum):
    """Who answered the call (AMD result)."""
    HUMAN = "human"
    MACHINE_START = "machine_start"
    MACHINE_END_BEEP = "machine_end_beep"
    MACHINE_END_SILENCE = "machine_end_silence"
    MACHINE_END_OTHER = "machine_end_other"
    FAX = "fax"
    UNKNOWN = "unknown"


@dataclass
class CallMetadata:
    """Metadata for a call session."""
    call_sid: str
    from_number: str
    to_number: str
    direction: CallDirection
    state: CallState = CallState.INITIATED
    answered_by: AnsweredBy = AnsweredBy.UNKNOWN
    start_time: Optional[datetime] = None
    answer_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration_seconds: int = 0
    prompt_intro: str = ""
    stream_sid: Optional[str] = None
    custom_data: Dict[str, Any] = field(default_factory=dict)


class TwilioCallHandler:
    """
    Handles Twilio call lifecycle and media streaming.
    Manages call states, AMD detection, and audio streaming.
    """
    
    def __init__(
        self,
        on_call_answered: Optional[Callable[[CallMetadata], None]] = None,
        on_voicemail_detected: Optional[Callable[[CallMetadata], None]] = None,
        on_call_ended: Optional[Callable[[CallMetadata], None]] = None,
        on_audio_received: Optional[Callable[[bytes, str], None]] = None,
    ):
        self.client = Client(config.twilio.account_sid, config.twilio.auth_token)
        self.on_call_answered = on_call_answered
        self.on_voicemail_detected = on_voicemail_detected
        self.on_call_ended = on_call_ended
        self.on_audio_received = on_audio_received
        
        self._active_calls: Dict[str, CallMetadata] = {}
    
    def initiate_call(
        self,
        to_number: str,
        prompt_intro: str = "",
        webhook_url: Optional[str] = None,
        status_callback_url: Optional[str] = None,
    ) -> Optional[str]:
        """
        Initiate an outbound call.
        
        Args:
            to_number: Destination phone number
            prompt_intro: Initial prompt/greeting text
            webhook_url: URL for TwiML instructions
            status_callback_url: URL for call status updates
        
        Returns:
            Call SID if successful, None otherwise
        """
        try:
            base_url = config.server.url.rstrip("/")
            
            call = self.client.calls.create(
                to=to_number,
                from_=config.twilio.from_number,
                url=webhook_url or f"{base_url}/outbound-webhook",
                status_callback=status_callback_url or f"{base_url}/call-status",
                status_callback_event=["initiated", "ringing", "answered", "completed"],
                machine_detection="Enable",
                async_amd="true",
                async_amd_status_callback=f"{base_url}/amd-status",
                async_amd_status_callback_method="POST",
            )
            
            metadata = CallMetadata(
                call_sid=call.sid,
                from_number=config.twilio.from_number,
                to_number=to_number,
                direction=CallDirection.OUTBOUND,
                state=CallState.INITIATED,
                start_time=datetime.utcnow(),
                prompt_intro=prompt_intro,
            )
            
            self._active_calls[call.sid] = metadata
            print(f"[Call] Initiated call {call.sid} to {to_number}")
            return call.sid
            
        except Exception as e:
            print(f"[Call] Failed to initiate call: {e}")
            return None
    
    def generate_stream_twiml(self, websocket_url: str) -> str:
        """
        Generate TwiML response that connects to WebSocket for media streaming.
        
        Args:
            websocket_url: WebSocket URL for media stream
        
        Returns:
            TwiML XML string
        """
        response = VoiceResponse()
        connect = Connect()
        stream = Stream(url=websocket_url)
        stream.parameter(name="track", value="both_tracks")
        connect.append(stream)
        response.append(connect)
        return str(response)
    
    def generate_voicemail_twiml(self, message: str) -> str:
        """Generate TwiML for leaving a voicemail message."""
        response = VoiceResponse()
        response.pause(length=2)  # Wait for beep
        response.say(message, voice="alice")
        response.hangup()
        return str(response)
    
    async def handle_status_callback(self, data: Dict[str, Any]) -> None:
        """
        Handle Twilio status callback events.
        
        Args:
            data: Callback data from Twilio
        """
        call_sid = data.get("CallSid")
        call_status = data.get("CallStatus", "").lower()
        
        if not call_sid:
            return
        
        metadata = self._active_calls.get(call_sid)
        if not metadata:
            metadata = CallMetadata(
                call_sid=call_sid,
                from_number=data.get("From", ""),
                to_number=data.get("To", ""),
                direction=CallDirection.OUTBOUND,
            )
            self._active_calls[call_sid] = metadata
        
        state_map = {
            "initiated": CallState.INITIATED,
            "ringing": CallState.RINGING,
            "in-progress": CallState.IN_PROGRESS,
            "busy": CallState.BUSY,
            "no-answer": CallState.NO_ANSWER,
            "failed": CallState.FAILED,
            "completed": CallState.COMPLETED,
            "canceled": CallState.CANCELED,
        }
        
        new_state = state_map.get(call_status, metadata.state)
        metadata.state = new_state
        
        if new_state == CallState.IN_PROGRESS and not metadata.answer_time:
            metadata.answer_time = datetime.utcnow()
            if self.on_call_answered:
                await self._call_handler(self.on_call_answered, metadata)
        
        if new_state in (CallState.COMPLETED, CallState.BUSY, CallState.NO_ANSWER, CallState.FAILED):
            metadata.end_time = datetime.utcnow()
            if data.get("CallDuration"):
                metadata.duration_seconds = int(data.get("CallDuration", 0))
            if self.on_call_ended:
                await self._call_handler(self.on_call_ended, metadata)
        
        print(f"[Call] {call_sid} status: {call_status}")
    
    async def handle_amd_callback(self, data: Dict[str, Any]) -> None:
        """
        Handle Answering Machine Detection callback.
        
        Args:
            data: AMD callback data from Twilio
        """
        call_sid = data.get("CallSid")
        answered_by = data.get("AnsweredBy", "unknown").lower()
        
        if not call_sid:
            return
        
        metadata = self._active_calls.get(call_sid)
        if not metadata:
            return
        
        amd_map = {
            "human": AnsweredBy.HUMAN,
            "machine_start": AnsweredBy.MACHINE_START,
            "machine_end_beep": AnsweredBy.MACHINE_END_BEEP,
            "machine_end_silence": AnsweredBy.MACHINE_END_SILENCE,
            "machine_end_other": AnsweredBy.MACHINE_END_OTHER,
            "fax": AnsweredBy.FAX,
        }
        
        metadata.answered_by = amd_map.get(answered_by, AnsweredBy.UNKNOWN)
        
        if metadata.answered_by in (
            AnsweredBy.MACHINE_START,
            AnsweredBy.MACHINE_END_BEEP,
            AnsweredBy.MACHINE_END_SILENCE,
            AnsweredBy.MACHINE_END_OTHER,
        ):
            metadata.state = CallState.VOICEMAIL
            if self.on_voicemail_detected:
                await self._call_handler(self.on_voicemail_detected, metadata)
        
        print(f"[Call] {call_sid} AMD: {answered_by}")
    
    def handle_media_message(self, message: Dict[str, Any]) -> Optional[bytes]:
        """
        Process incoming WebSocket media message from Twilio.
        
        Args:
            message: Parsed WebSocket message
        
        Returns:
            Decoded audio bytes if media message, None otherwise
        """
        event = message.get("event")
        
        if event == "connected":
            print("[Call] Media stream connected")
            return None
        
        elif event == "start":
            stream_sid = message.get("streamSid")
            call_sid = message.get("start", {}).get("callSid")
            if call_sid and call_sid in self._active_calls:
                self._active_calls[call_sid].stream_sid = stream_sid
            print(f"[Call] Media stream started: {stream_sid}")
            return None
        
        elif event == "media":
            payload = message.get("media", {}).get("payload", "")
            if payload:
                audio_bytes = base64.b64decode(payload)
                return audio_bytes
        
        elif event == "stop":
            print("[Call] Media stream stopped")
            return None
        
        return None
    
    def create_media_message(self, audio_bytes: bytes, stream_sid: str) -> str:
        """
        Create WebSocket media message for sending audio to Twilio.
        
        Args:
            audio_bytes: Audio data (mulaw 8kHz)
            stream_sid: Stream SID from media stream
        
        Returns:
            JSON string for WebSocket message
        """
        payload = base64.b64encode(audio_bytes).decode("utf-8")
        message = {
            "event": "media",
            "streamSid": stream_sid,
            "media": {
                "payload": payload,
            },
        }
        return json.dumps(message)
    
    def create_mark_message(self, stream_sid: str, name: str) -> str:
        """Create a mark message for tracking audio playback."""
        message = {
            "event": "mark",
            "streamSid": stream_sid,
            "mark": {
                "name": name,
            },
        }
        return json.dumps(message)
    
    def create_clear_message(self, stream_sid: str) -> str:
        """Create a clear message to stop audio playback (for barge-in)."""
        message = {
            "event": "clear",
            "streamSid": stream_sid,
        }
        return json.dumps(message)
    
    def end_call(self, call_sid: str) -> bool:
        """
        End an active call.
        
        Args:
            call_sid: SID of call to end
        
        Returns:
            True if successful
        """
        try:
            self.client.calls(call_sid).update(status="completed")
            print(f"[Call] Ended call {call_sid}")
            return True
        except Exception as e:
            print(f"[Call] Failed to end call {call_sid}: {e}")
            return False
    
    def get_call_metadata(self, call_sid: str) -> Optional[CallMetadata]:
        """Get metadata for an active call."""
        return self._active_calls.get(call_sid)
    
    def update_call_metadata(self, call_sid: str, **kwargs) -> None:
        """Update metadata for an active call."""
        if call_sid in self._active_calls:
            for key, value in kwargs.items():
                if hasattr(self._active_calls[call_sid], key):
                    setattr(self._active_calls[call_sid], key, value)
    
    def remove_call(self, call_sid: str) -> Optional[CallMetadata]:
        """Remove and return call metadata."""
        return self._active_calls.pop(call_sid, None)
    
    async def _call_handler(self, handler: Callable, *args) -> None:
        """Call handler, supporting both sync and async functions."""
        if asyncio.iscoroutinefunction(handler):
            await handler(*args)
        else:
            handler(*args)
