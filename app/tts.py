"""
Coqui Text-to-Speech Service with Interruption Support.
Generates natural speech audio with barge-in detection.
"""
import asyncio
import base64
import io
import struct
import threading
from typing import Optional, Callable, AsyncIterator
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy import signal

from app.config import config


class TTSState(Enum):
    """TTS playback states."""
    IDLE = "idle"
    GENERATING = "generating"
    STREAMING = "streaming"
    INTERRUPTED = "interrupted"


@dataclass
class AudioChunk:
    """Audio chunk for streaming."""
    data: bytes
    sample_rate: int
    duration_ms: float
    is_final: bool = False


class CoquiTTSService:
    """
    Coqui TTS service with interruption support.
    Generates speech audio and streams it in chunks for low latency.
    """
    
    TWILIO_SAMPLE_RATE = 8000
    CHUNK_DURATION_MS = 20  # 20ms chunks for low latency
    
    def __init__(
        self,
        on_audio_chunk: Optional[Callable[[AudioChunk], None]] = None,
        on_generation_complete: Optional[Callable[[], None]] = None,
        on_interrupted: Optional[Callable[[], None]] = None,
    ):
        self.on_audio_chunk = on_audio_chunk
        self.on_generation_complete = on_generation_complete
        self.on_interrupted = on_interrupted
        
        self._state = TTSState.IDLE
        self._tts_model = None
        self._interrupt_flag = asyncio.Event()
        self._generation_lock = asyncio.Lock()
        self._model_lock = threading.Lock()
        
    async def initialize(self) -> bool:
        """Initialize Coqui TTS model (lazy loading)."""
        if self._tts_model is not None:
            return True
        
        try:
            from TTS.api import TTS
            
            with self._model_lock:
                self._tts_model = TTS(
                    model_name=config.coqui.model_name,
                    gpu=config.coqui.gpu,
                )
            print(f"[TTS] Loaded model: {config.coqui.model_name}")
            return True
        except Exception as e:
            print(f"[TTS] Failed to load model: {e}")
            return False
    
    async def synthesize(self, text: str) -> Optional[bytes]:
        """
        Synthesize text to audio bytes (full generation).
        Returns mulaw-encoded audio at 8kHz for Twilio.
        """
        if not await self.initialize():
            return None
        
        try:
            async with self._generation_lock:
                self._state = TTSState.GENERATING
                self._interrupt_flag.clear()
                
                audio = await self._generate_audio(text)
                
                if self._interrupt_flag.is_set():
                    self._state = TTSState.INTERRUPTED
                    return None
                
                mulaw_audio = self._convert_to_mulaw(audio)
                self._state = TTSState.IDLE
                return mulaw_audio
                
        except Exception as e:
            print(f"[TTS] Synthesis error: {e}")
            self._state = TTSState.IDLE
            return None
    
    async def synthesize_stream(self, text: str) -> AsyncIterator[AudioChunk]:
        """
        Synthesize text and stream audio chunks for low latency.
        Yields chunks that can be interrupted.
        """
        if not await self.initialize():
            return
        
        try:
            async with self._generation_lock:
                self._state = TTSState.GENERATING
                self._interrupt_flag.clear()
                
                audio = await self._generate_audio(text)
                
                if self._interrupt_flag.is_set():
                    self._state = TTSState.INTERRUPTED
                    if self.on_interrupted:
                        await self._call_handler(self.on_interrupted)
                    return
                
                self._state = TTSState.STREAMING
                mulaw_audio = self._convert_to_mulaw(audio)
                
                chunk_size = int(self.TWILIO_SAMPLE_RATE * self.CHUNK_DURATION_MS / 1000)
                total_chunks = len(mulaw_audio) // chunk_size
                
                for i in range(0, len(mulaw_audio), chunk_size):
                    if self._interrupt_flag.is_set():
                        self._state = TTSState.INTERRUPTED
                        if self.on_interrupted:
                            await self._call_handler(self.on_interrupted)
                        return
                    
                    chunk_data = mulaw_audio[i:i + chunk_size]
                    is_final = (i + chunk_size >= len(mulaw_audio))
                    
                    chunk = AudioChunk(
                        data=chunk_data,
                        sample_rate=self.TWILIO_SAMPLE_RATE,
                        duration_ms=self.CHUNK_DURATION_MS,
                        is_final=is_final,
                    )
                    
                    if self.on_audio_chunk:
                        await self._call_handler(self.on_audio_chunk, chunk)
                    
                    yield chunk
                    
                    await asyncio.sleep(self.CHUNK_DURATION_MS / 1000 * 0.8)
                
                self._state = TTSState.IDLE
                if self.on_generation_complete:
                    await self._call_handler(self.on_generation_complete)
                    
        except Exception as e:
            print(f"[TTS] Stream error: {e}")
            self._state = TTSState.IDLE
    
    async def synthesize_to_base64(self, text: str) -> Optional[str]:
        """Synthesize and return base64-encoded audio for Twilio."""
        audio = await self.synthesize(text)
        if audio:
            return base64.b64encode(audio).decode("utf-8")
        return None
    
    def interrupt(self) -> None:
        """Interrupt current TTS generation/playback."""
        self._interrupt_flag.set()
        print("[TTS] Interrupted")
    
    async def _generate_audio(self, text: str) -> np.ndarray:
        """Generate audio using Coqui TTS (runs in thread pool)."""
        loop = asyncio.get_event_loop()
        
        def _synthesize():
            with self._model_lock:
                wav = self._tts_model.tts(text=text)
                return np.array(wav)
        
        audio = await loop.run_in_executor(None, _synthesize)
        return audio
    
    def _convert_to_mulaw(self, audio: np.ndarray) -> bytes:
        """
        Convert audio to 8kHz mulaw format for Twilio.
        Coqui outputs 22050Hz float audio.
        """
        source_rate = 22050
        target_rate = self.TWILIO_SAMPLE_RATE
        
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        num_samples = int(len(audio) * target_rate / source_rate)
        resampled = signal.resample(audio, num_samples)
        
        resampled = np.clip(resampled, -1.0, 1.0)
        
        mulaw = self._linear_to_mulaw(resampled)
        
        return mulaw.tobytes()
    
    def _linear_to_mulaw(self, audio: np.ndarray, mu: int = 255) -> np.ndarray:
        """Convert linear PCM to mu-law encoding."""
        audio = np.clip(audio, -1.0, 1.0)
        
        sign = np.sign(audio)
        magnitude = np.log1p(mu * np.abs(audio)) / np.log1p(mu)
        mulaw = sign * magnitude
        
        mulaw_bytes = ((mulaw + 1) / 2 * 255).astype(np.uint8)
        
        return mulaw_bytes
    
    async def _call_handler(self, handler: Callable, *args) -> None:
        """Call handler, supporting both sync and async functions."""
        if asyncio.iscoroutinefunction(handler):
            await handler(*args)
        else:
            handler(*args)
    
    @property
    def state(self) -> TTSState:
        """Current TTS state."""
        return self._state
    
    @property
    def is_speaking(self) -> bool:
        """Check if TTS is currently generating or streaming audio."""
        return self._state in (TTSState.GENERATING, TTSState.STREAMING)
    
    @property
    def can_interrupt(self) -> bool:
        """Check if TTS can be interrupted."""
        return self.is_speaking
