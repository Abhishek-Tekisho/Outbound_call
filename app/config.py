"""
Centralized configuration for the AI Outbound Voice Agent.
All environment variables and settings are managed here.
No Redis/Docker dependencies.
"""
import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class TwilioConfig:
    """Twilio telephony configuration."""
    account_sid: str = field(default_factory=lambda: os.getenv("TWILIO_ACCOUNT_SID", ""))
    auth_token: str = field(default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    from_number: str = field(default_factory=lambda: os.getenv("TWILIO_FROM_NUMBER", ""))
    
    def validate(self) -> bool:
        return all([self.account_sid, self.auth_token, self.from_number])


@dataclass
class DeepgramConfig:
    """Deepgram STT configuration with VAD settings."""
    api_key: str = field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", ""))
    model: str = "nova-2"
    language: str = "en-US"
    punctuate: bool = True
    interim_results: bool = True
    endpointing: int = 300  # ms silence before final result
    vad_events: bool = True  # Enable VAD events
    smart_format: bool = True
    filler_words: bool = False
    
    def validate(self) -> bool:
        return bool(self.api_key)


@dataclass
class CoquiConfig:
    """Coqui TTS configuration."""
    model_name: str = field(default_factory=lambda: os.getenv("COQUI_MODEL", "tts_models/en/ljspeech/tacotron2-DDC"))
    gpu: bool = field(default_factory=lambda: os.getenv("COQUI_USE_GPU", "false").lower() == "true")
    sample_rate: int = 8000  # Twilio requires 8kHz mulaw
    
    def validate(self) -> bool:
        return True  # Coqui uses local models


@dataclass
class OpenAIConfig:
    """OpenAI LLM configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview"))
    temperature: float = 0.7
    max_tokens: int = 256
    
    def validate(self) -> bool:
        return bool(self.api_key)


@dataclass
class QdrantConfig:
    """Qdrant vector database configuration."""
    host: str = field(default_factory=lambda: os.getenv("QDRANT_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("QDRANT_PORT", "6333")))
    collection_name: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "knowledge_base"))
    vector_size: int = 1536  # OpenAI embedding size
    
    def validate(self) -> bool:
        return all([self.host, self.port])


@dataclass
class SupabaseConfig:
    """Supabase database configuration."""
    url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", ""))
    key: str = field(default_factory=lambda: os.getenv("SUPABASE_KEY", ""))
    
    def validate(self) -> bool:
        return all([self.url, self.key])


@dataclass
class ServerConfig:
    """Server configuration."""
    url: str = field(default_factory=lambda: os.getenv("SERVER_URL", "http://localhost:8000"))
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))


@dataclass
class SchedulerConfig:
    """Background task scheduler configuration."""
    max_workers: int = field(default_factory=lambda: int(os.getenv("MAX_WORKERS", "4")))
    call_delay_seconds: int = 30  # Delay between batch calls


@dataclass
class ConversationConfig:
    """Conversation behavior configuration."""
    max_silence_seconds: float = 10.0  # Max silence before prompting
    max_conversation_minutes: int = 10  # Max call duration
    greeting_timeout_seconds: float = 5.0  # Wait for response after greeting
    barge_in_enabled: bool = True  # Allow interruptions
    

@dataclass
class AppConfig:
    """Main application configuration container."""
    twilio: TwilioConfig = field(default_factory=TwilioConfig)
    deepgram: DeepgramConfig = field(default_factory=DeepgramConfig)
    coqui: CoquiConfig = field(default_factory=CoquiConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    supabase: SupabaseConfig = field(default_factory=SupabaseConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    
    def validate_all(self) -> dict[str, bool]:
        """Validate all configurations and return status."""
        return {
            "twilio": self.twilio.validate(),
            "deepgram": self.deepgram.validate(),
            "coqui": self.coqui.validate(),
            "openai": self.openai.validate(),
            "qdrant": self.qdrant.validate(),
            "supabase": self.supabase.validate(),
        }


# Global config instance
config = AppConfig()
