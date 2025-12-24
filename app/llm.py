"""
OpenAI LLM Service for Conversational Intelligence.
Handles intent detection, response generation, and conversation flow decisions.
"""
import asyncio
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from openai import AsyncOpenAI

from app.config import config


class ConversationIntent(Enum):
    """Detected conversation intents."""
    GREETING = "greeting"
    QUESTION = "question"
    AFFIRMATIVE = "affirmative"
    NEGATIVE = "negative"
    INTERESTED = "interested"
    NOT_INTERESTED = "not_interested"
    CALLBACK_REQUEST = "callback_request"
    TRANSFER_REQUEST = "transfer_request"
    CONFUSED = "confused"
    GOODBYE = "goodbye"
    VOICEMAIL = "voicemail"
    UNKNOWN = "unknown"


class ConversationAction(Enum):
    """Actions to take based on LLM decision."""
    CONTINUE = "continue"
    END_CALL = "end_call"
    TRANSFER = "transfer"
    SCHEDULE_CALLBACK = "schedule_callback"
    FETCH_KNOWLEDGE = "fetch_knowledge"
    WAIT_FOR_INPUT = "wait_for_input"


@dataclass
class LLMResponse:
    """Response from LLM processing."""
    text: str
    intent: ConversationIntent
    action: ConversationAction
    requires_knowledge: bool = False
    knowledge_query: Optional[str] = None
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationMessage:
    """Single message in conversation history."""
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: float = 0.0


class OpenAILLMService:
    """
    OpenAI LLM service for conversational intelligence.
    Analyzes user input, detects intent, and generates contextual responses.
    """
    
    SYSTEM_PROMPT_TEMPLATE = """You are an AI assistant conducting an outbound phone call. Your role is to:
1. Be polite, professional, and conversational
2. Keep responses SHORT (1-2 sentences max) - this is a phone call, not a text chat
3. Listen actively and respond appropriately to the caller's tone
4. Detect when the caller wants to end the call and wrap up gracefully
5. If you need specific information to answer a question, indicate that you need to look it up

{custom_prompt}

IMPORTANT RULES:
- Keep responses under 30 words when possible
- Sound natural and human-like
- If interrupted, acknowledge and adapt
- If the caller says "not interested", politely thank them and end the call
- If asked to call back later, confirm and schedule
- Never be pushy or aggressive

Current context:
{context}
"""

    INTENT_DETECTION_PROMPT = """Analyze the user's message and determine:
1. Their intent (greeting, question, interested, not_interested, callback_request, confused, goodbye, etc.)
2. Whether external knowledge is needed to respond
3. The appropriate action (continue, end_call, transfer, schedule_callback, fetch_knowledge)

Respond in JSON format:
{
    "intent": "string",
    "requires_knowledge": boolean,
    "knowledge_query": "string or null",
    "action": "string",
    "confidence": float
}

User message: {message}
"""
    
    def __init__(self, custom_system_prompt: str = ""):
        self.client = AsyncOpenAI(api_key=config.openai.api_key)
        self.custom_system_prompt = custom_system_prompt
        self.conversation_history: List[ConversationMessage] = []
        
    def set_system_prompt(self, prompt: str) -> None:
        """Update the custom system prompt."""
        self.custom_system_prompt = prompt
    
    def add_context(self, context: str) -> None:
        """Add context to conversation (e.g., from knowledge base)."""
        self._current_context = context
    
    async def analyze_intent(self, user_message: str) -> Dict[str, Any]:
        """Analyze user message for intent and required actions."""
        try:
            prompt = self.INTENT_DETECTION_PROMPT.format(message=user_message)
            
            response = await self.client.chat.completions.create(
                model=config.openai.model,
                messages=[
                    {"role": "system", "content": "You are an intent classification system. Respond only in valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=150,
                response_format={"type": "json_object"},
            )
            
            import json
            result = json.loads(response.choices[0].message.content)
            return result
            
        except Exception as e:
            print(f"[LLM] Intent analysis error: {e}")
            return {
                "intent": "unknown",
                "requires_knowledge": False,
                "knowledge_query": None,
                "action": "continue",
                "confidence": 0.0,
            }
    
    async def generate_response(
        self,
        user_message: str,
        context: str = "",
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResponse:
        """
        Generate a contextual response to user input.
        
        Args:
            user_message: The user's transcribed speech
            context: Retrieved knowledge base context
            conversation_history: Previous conversation turns
        
        Returns:
            LLMResponse with text, intent, and action
        """
        intent_result = await self.analyze_intent(user_message)
        
        intent = self._parse_intent(intent_result.get("intent", "unknown"))
        action = self._parse_action(intent_result.get("action", "continue"))
        
        if intent_result.get("requires_knowledge") and action != ConversationAction.END_CALL:
            return LLMResponse(
                text="",
                intent=intent,
                action=ConversationAction.FETCH_KNOWLEDGE,
                requires_knowledge=True,
                knowledge_query=intent_result.get("knowledge_query", user_message),
                confidence=intent_result.get("confidence", 0.5),
            )
        
        system_prompt = self.SYSTEM_PROMPT_TEMPLATE.format(
            custom_prompt=self.custom_system_prompt,
            context=context if context else "No specific context available.",
        )
        
        messages = [{"role": "system", "content": system_prompt}]
        
        if conversation_history:
            messages.extend(conversation_history)
        else:
            for msg in self.conversation_history[-10:]:
                messages.append({"role": msg.role, "content": msg.content})
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = await self.client.chat.completions.create(
                model=config.openai.model,
                messages=messages,
                temperature=config.openai.temperature,
                max_tokens=config.openai.max_tokens,
            )
            
            response_text = response.choices[0].message.content.strip()
            
            self.conversation_history.append(
                ConversationMessage(role="user", content=user_message)
            )
            self.conversation_history.append(
                ConversationMessage(role="assistant", content=response_text)
            )
            
            return LLMResponse(
                text=response_text,
                intent=intent,
                action=action,
                confidence=intent_result.get("confidence", 0.8),
            )
            
        except Exception as e:
            print(f"[LLM] Response generation error: {e}")
            return LLMResponse(
                text="I apologize, I'm having trouble processing that. Could you repeat that?",
                intent=ConversationIntent.UNKNOWN,
                action=ConversationAction.CONTINUE,
                confidence=0.0,
            )
    
    async def generate_summary(self, transcript: List[Dict[str, str]]) -> str:
        """Generate a summary of the conversation."""
        try:
            transcript_text = "\n".join(
                f"{msg['role'].upper()}: {msg['content']}" for msg in transcript
            )
            
            response = await self.client.chat.completions.create(
                model=config.openai.model,
                messages=[
                    {
                        "role": "system",
                        "content": "Summarize this phone call transcript. Include: main topics discussed, caller's sentiment, outcome (interested/not interested/callback requested), and any action items. Be concise.",
                    },
                    {"role": "user", "content": transcript_text},
                ],
                temperature=0.3,
                max_tokens=300,
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"[LLM] Summary generation error: {e}")
            return "Summary generation failed."
    
    async def detect_voicemail(self, initial_audio_text: str) -> bool:
        """Detect if the call reached voicemail."""
        voicemail_indicators = [
            "leave a message",
            "voicemail",
            "not available",
            "after the beep",
            "after the tone",
            "record your message",
            "mailbox",
        ]
        text_lower = initial_audio_text.lower()
        return any(indicator in text_lower for indicator in voicemail_indicators)
    
    def _parse_intent(self, intent_str: str) -> ConversationIntent:
        """Parse intent string to enum."""
        intent_map = {
            "greeting": ConversationIntent.GREETING,
            "question": ConversationIntent.QUESTION,
            "affirmative": ConversationIntent.AFFIRMATIVE,
            "negative": ConversationIntent.NEGATIVE,
            "interested": ConversationIntent.INTERESTED,
            "not_interested": ConversationIntent.NOT_INTERESTED,
            "callback_request": ConversationIntent.CALLBACK_REQUEST,
            "transfer_request": ConversationIntent.TRANSFER_REQUEST,
            "confused": ConversationIntent.CONFUSED,
            "goodbye": ConversationIntent.GOODBYE,
            "voicemail": ConversationIntent.VOICEMAIL,
        }
        return intent_map.get(intent_str.lower(), ConversationIntent.UNKNOWN)
    
    def _parse_action(self, action_str: str) -> ConversationAction:
        """Parse action string to enum."""
        action_map = {
            "continue": ConversationAction.CONTINUE,
            "end_call": ConversationAction.END_CALL,
            "transfer": ConversationAction.TRANSFER,
            "schedule_callback": ConversationAction.SCHEDULE_CALLBACK,
            "fetch_knowledge": ConversationAction.FETCH_KNOWLEDGE,
            "wait_for_input": ConversationAction.WAIT_FOR_INPUT,
        }
        return action_map.get(action_str.lower(), ConversationAction.CONTINUE)
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get conversation history as list of dicts."""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.conversation_history
        ]
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []
