"""
Conversation State Manager.
Maintains multi-turn conversation context and session state.
"""
import asyncio
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import time


class ConversationPhase(Enum):
    """Phases of the conversation."""
    GREETING = "greeting"
    DISCOVERY = "discovery"
    ENGAGEMENT = "engagement"
    OBJECTION_HANDLING = "objection_handling"
    CLOSING = "closing"
    ENDED = "ended"


class TurnType(Enum):
    """Type of conversation turn."""
    AGENT = "agent"
    CALLER = "caller"
    SYSTEM = "system"


@dataclass
class ConversationTurn:
    """Single turn in the conversation."""
    turn_id: int
    turn_type: TurnType
    text: str
    timestamp: float
    duration_ms: float = 0.0
    intent: Optional[str] = None
    was_interrupted: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationSession:
    """Complete conversation session state."""
    session_id: str
    call_sid: str
    phone_number: str
    start_time: datetime
    end_time: Optional[datetime] = None
    phase: ConversationPhase = ConversationPhase.GREETING
    turns: List[ConversationTurn] = field(default_factory=list)
    context_retrieved: List[str] = field(default_factory=list)
    detected_intents: List[str] = field(default_factory=list)
    outcome: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def duration_seconds(self) -> float:
        """Calculate session duration."""
        end = self.end_time or datetime.utcnow()
        return (end - self.start_time).total_seconds()
    
    @property
    def turn_count(self) -> int:
        """Total number of turns."""
        return len(self.turns)
    
    @property
    def caller_turn_count(self) -> int:
        """Number of caller turns."""
        return sum(1 for t in self.turns if t.turn_type == TurnType.CALLER)


class ConversationManager:
    """
    Manages conversation state and context across turns.
    Provides session persistence and turn tracking.
    """
    
    MAX_CONTEXT_TURNS = 10  # Max turns to include in LLM context
    
    def __init__(self):
        self._sessions: Dict[str, ConversationSession] = {}
        self._turn_counter: Dict[str, int] = {}
    
    def create_session(
        self,
        call_sid: str,
        phone_number: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationSession:
        """
        Create a new conversation session.
        
        Args:
            call_sid: Twilio call SID
            phone_number: Caller phone number
            metadata: Additional session metadata
        
        Returns:
            New ConversationSession
        """
        session = ConversationSession(
            session_id=call_sid,
            call_sid=call_sid,
            phone_number=phone_number,
            start_time=datetime.utcnow(),
            metadata=metadata or {},
        )
        
        self._sessions[call_sid] = session
        self._turn_counter[call_sid] = 0
        
        print(f"[Conversation] Created session for {call_sid}")
        return session
    
    def get_session(self, call_sid: str) -> Optional[ConversationSession]:
        """Get session by call SID."""
        return self._sessions.get(call_sid)
    
    def add_turn(
        self,
        call_sid: str,
        turn_type: TurnType,
        text: str,
        intent: Optional[str] = None,
        was_interrupted: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[ConversationTurn]:
        """
        Add a turn to the conversation.
        
        Args:
            call_sid: Call SID
            turn_type: Who spoke (agent/caller)
            text: Transcribed or generated text
            intent: Detected intent
            was_interrupted: Whether turn was interrupted
            metadata: Additional turn data
        
        Returns:
            Created ConversationTurn or None
        """
        session = self._sessions.get(call_sid)
        if not session:
            return None
        
        self._turn_counter[call_sid] = self._turn_counter.get(call_sid, 0) + 1
        
        turn = ConversationTurn(
            turn_id=self._turn_counter[call_sid],
            turn_type=turn_type,
            text=text,
            timestamp=time.time(),
            intent=intent,
            was_interrupted=was_interrupted,
            metadata=metadata or {},
        )
        
        session.turns.append(turn)
        
        if intent and intent not in session.detected_intents:
            session.detected_intents.append(intent)
        
        return turn
    
    def add_agent_turn(
        self,
        call_sid: str,
        text: str,
        was_interrupted: bool = False,
    ) -> Optional[ConversationTurn]:
        """Add an agent turn."""
        return self.add_turn(
            call_sid=call_sid,
            turn_type=TurnType.AGENT,
            text=text,
            was_interrupted=was_interrupted,
        )
    
    def add_caller_turn(
        self,
        call_sid: str,
        text: str,
        intent: Optional[str] = None,
    ) -> Optional[ConversationTurn]:
        """Add a caller turn."""
        return self.add_turn(
            call_sid=call_sid,
            turn_type=TurnType.CALLER,
            text=text,
            intent=intent,
        )
    
    def add_context(self, call_sid: str, context: str) -> None:
        """Add retrieved knowledge context to session."""
        session = self._sessions.get(call_sid)
        if session:
            session.context_retrieved.append(context)
    
    def update_phase(self, call_sid: str, phase: ConversationPhase) -> None:
        """Update conversation phase."""
        session = self._sessions.get(call_sid)
        if session:
            session.phase = phase
            print(f"[Conversation] {call_sid} phase: {phase.value}")
    
    def set_outcome(self, call_sid: str, outcome: str) -> None:
        """Set conversation outcome."""
        session = self._sessions.get(call_sid)
        if session:
            session.outcome = outcome
    
    def end_session(self, call_sid: str, outcome: Optional[str] = None) -> Optional[ConversationSession]:
        """
        End a conversation session.
        
        Args:
            call_sid: Call SID
            outcome: Final outcome (interested, not_interested, callback, etc.)
        
        Returns:
            Ended session or None
        """
        session = self._sessions.get(call_sid)
        if not session:
            return None
        
        session.end_time = datetime.utcnow()
        session.phase = ConversationPhase.ENDED
        if outcome:
            session.outcome = outcome
        
        print(f"[Conversation] Ended session {call_sid}: {outcome}")
        return session
    
    def get_conversation_history(
        self,
        call_sid: str,
        max_turns: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Get conversation history formatted for LLM.
        
        Args:
            call_sid: Call SID
            max_turns: Maximum turns to include
        
        Returns:
            List of role/content dicts for OpenAI messages
        """
        session = self._sessions.get(call_sid)
        if not session:
            return []
        
        limit = max_turns or self.MAX_CONTEXT_TURNS
        recent_turns = session.turns[-limit:]
        
        history = []
        for turn in recent_turns:
            if turn.turn_type == TurnType.AGENT:
                role = "assistant"
            elif turn.turn_type == TurnType.CALLER:
                role = "user"
            else:
                continue
            
            history.append({"role": role, "content": turn.text})
        
        return history
    
    def get_transcript(self, call_sid: str) -> List[Dict[str, Any]]:
        """
        Get full transcript for storage.
        
        Returns list with role, content, timestamp, and metadata.
        """
        session = self._sessions.get(call_sid)
        if not session:
            return []
        
        transcript = []
        for turn in session.turns:
            transcript.append({
                "role": turn.turn_type.value,
                "content": turn.text,
                "timestamp": turn.timestamp,
                "intent": turn.intent,
                "was_interrupted": turn.was_interrupted,
            })
        
        return transcript
    
    def get_session_summary(self, call_sid: str) -> Dict[str, Any]:
        """Get summary data for a session."""
        session = self._sessions.get(call_sid)
        if not session:
            return {}
        
        return {
            "session_id": session.session_id,
            "call_sid": session.call_sid,
            "phone_number": session.phone_number,
            "start_time": session.start_time.isoformat(),
            "end_time": session.end_time.isoformat() if session.end_time else None,
            "duration_seconds": session.duration_seconds,
            "phase": session.phase.value,
            "turn_count": session.turn_count,
            "caller_turn_count": session.caller_turn_count,
            "detected_intents": session.detected_intents,
            "outcome": session.outcome,
        }
    
    def remove_session(self, call_sid: str) -> Optional[ConversationSession]:
        """Remove and return session."""
        if call_sid in self._turn_counter:
            del self._turn_counter[call_sid]
        return self._sessions.pop(call_sid, None)
    
    def get_last_caller_message(self, call_sid: str) -> Optional[str]:
        """Get the last message from the caller."""
        session = self._sessions.get(call_sid)
        if not session:
            return None
        
        for turn in reversed(session.turns):
            if turn.turn_type == TurnType.CALLER:
                return turn.text
        return None
    
    def get_silence_duration(self, call_sid: str) -> float:
        """Get duration since last turn in seconds."""
        session = self._sessions.get(call_sid)
        if not session or not session.turns:
            return 0.0
        
        last_turn = session.turns[-1]
        return time.time() - last_turn.timestamp
    
    def is_caller_silent(self, call_sid: str, threshold_seconds: float = 5.0) -> bool:
        """Check if caller has been silent for too long."""
        return self.get_silence_duration(call_sid) > threshold_seconds


conversation_manager = ConversationManager()
