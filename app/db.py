"""
Supabase Database Service.
Handles call records, transcripts, summaries, and metadata storage.
"""
import os
from typing import Optional, List, Dict, Any
from datetime import datetime
import json

from dotenv import load_dotenv
from supabase import create_client, Client

from app.config import config

load_dotenv()

_supabase_client: Optional[Client] = None


def get_supabase_client() -> Client:
    """Get or create Supabase client singleton."""
    global _supabase_client
    
    if _supabase_client is None:
        if not config.supabase.url or not config.supabase.key:
            raise RuntimeError("Supabase credentials not configured")
        _supabase_client = create_client(config.supabase.url, config.supabase.key)
    
    return _supabase_client


async def store_call_record(
    phone_number: str,
    prompt_intro: str = "",
    system_prompt: str = "",
    status: str = "queued",
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Store a new call record.
    
    Args:
        phone_number: Destination phone number
        prompt_intro: Introduction prompt
        system_prompt: System prompt for LLM
        status: Initial status
        metadata: Additional metadata
    
    Returns:
        Database record ID
    """
    try:
        supabase = get_supabase_client()
        
        record = {
            "phone_number": phone_number,
            "prompt_intro": prompt_intro,
            "system_prompt": system_prompt,
            "status": status,
            "created_at": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        }
        
        result = supabase.table("calls").insert(record).execute()
        
        if result.data:
            return result.data[0].get("id")
        return None
        
    except Exception as e:
        print(f"[DB] Failed to store call record: {e}")
        return None


async def update_call_status(
    call_sid: str,
    status: str,
    answered_by: Optional[str] = None,
    duration_seconds: Optional[int] = None,
) -> bool:
    """
    Update call status by Twilio Call SID.
    
    Args:
        call_sid: Twilio call SID
        status: New status
        answered_by: Who answered (human/machine)
        duration_seconds: Call duration
    
    Returns:
        True if successful
    """
    try:
        supabase = get_supabase_client()
        
        update_data = {
            "status": status,
            "updated_at": datetime.utcnow().isoformat(),
        }
        
        if answered_by:
            update_data["answered_by"] = answered_by
        if duration_seconds is not None:
            update_data["duration_seconds"] = duration_seconds
        
        if status in ("completed", "failed", "busy", "no-answer", "canceled"):
            update_data["ended_at"] = datetime.utcnow().isoformat()
        
        supabase.table("calls").update(update_data).eq("call_sid", call_sid).execute()
        
        return True
        
    except Exception as e:
        print(f"[DB] Failed to update call status: {e}")
        return False


async def store_transcript(
    call_sid: str,
    transcript: List[Dict[str, Any]],
) -> Optional[str]:
    """
    Store conversation transcript.
    
    Args:
        call_sid: Twilio call SID
        transcript: List of conversation turns
    
    Returns:
        Transcript record ID
    """
    try:
        supabase = get_supabase_client()
        
        record = {
            "call_sid": call_sid,
            "transcript": transcript,
            "turn_count": len(transcript),
            "created_at": datetime.utcnow().isoformat(),
        }
        
        result = supabase.table("transcripts").insert(record).execute()
        
        if result.data:
            print(f"[DB] Stored transcript for {call_sid}: {len(transcript)} turns")
            return result.data[0].get("id")
        return None
        
    except Exception as e:
        print(f"[DB] Failed to store transcript: {e}")
        return None


async def store_call_summary(
    call_sid: str,
    summary: str,
    outcome: str,
    intents: List[str],
    duration_seconds: float,
    turn_count: int,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Store call summary and outcome.
    
    Args:
        call_sid: Twilio call SID
        summary: LLM-generated call summary
        outcome: Call outcome (interested, not_interested, callback, etc.)
        intents: Detected intents during call
        duration_seconds: Call duration
        turn_count: Number of conversation turns
        metadata: Additional metadata
    
    Returns:
        Summary record ID
    """
    try:
        supabase = get_supabase_client()
        
        record = {
            "call_sid": call_sid,
            "summary": summary,
            "outcome": outcome,
            "intents": intents,
            "duration_seconds": duration_seconds,
            "turn_count": turn_count,
            "metadata": metadata or {},
            "created_at": datetime.utcnow().isoformat(),
        }
        
        result = supabase.table("call_summaries").insert(record).execute()
        
        supabase.table("calls").update({
            "outcome": outcome,
            "summary": summary,
            "duration_seconds": int(duration_seconds),
        }).eq("call_sid", call_sid).execute()
        
        if result.data:
            print(f"[DB] Stored summary for {call_sid}: {outcome}")
            return result.data[0].get("id")
        return None
        
    except Exception as e:
        print(f"[DB] Failed to store summary: {e}")
        return None


async def get_call_by_sid(call_sid: str) -> Optional[Dict[str, Any]]:
    """Get call record by Twilio Call SID."""
    try:
        supabase = get_supabase_client()
        result = supabase.table("calls").select("*").eq("call_sid", call_sid).execute()
        return result.data[0] if result.data else None
    except Exception as e:
        print(f"[DB] Failed to get call: {e}")
        return None


async def get_transcript(call_sid: str) -> Optional[List[Dict[str, Any]]]:
    """Get transcript by call SID."""
    try:
        supabase = get_supabase_client()
        result = supabase.table("transcripts").select("transcript").eq("call_sid", call_sid).execute()
        if result.data:
            return result.data[0].get("transcript", [])
        return None
    except Exception as e:
        print(f"[DB] Failed to get transcript: {e}")
        return None


async def get_call_summary(call_sid: str) -> Optional[Dict[str, Any]]:
    """Get call summary by call SID."""
    try:
        supabase = get_supabase_client()
        result = supabase.table("call_summaries").select("*").eq("call_sid", call_sid).execute()
        return result.data[0] if result.data else None
    except Exception as e:
        print(f"[DB] Failed to get summary: {e}")
        return None


async def get_calls_by_status(
    status: str,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Get calls by status with pagination."""
    try:
        supabase = get_supabase_client()
        result = (
            supabase.table("calls")
            .select("*")
            .eq("status", status)
            .order("created_at", desc=True)
            .range(offset, offset + limit - 1)
            .execute()
        )
        return result.data or []
    except Exception as e:
        print(f"[DB] Failed to get calls by status: {e}")
        return []


async def get_calls_by_outcome(
    outcome: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Get calls by outcome with optional date range."""
    try:
        supabase = get_supabase_client()
        query = supabase.table("calls").select("*").eq("outcome", outcome)
        
        if start_date:
            query = query.gte("created_at", start_date)
        if end_date:
            query = query.lte("created_at", end_date)
        
        result = query.order("created_at", desc=True).limit(limit).execute()
        return result.data or []
    except Exception as e:
        print(f"[DB] Failed to get calls by outcome: {e}")
        return []


async def get_call_statistics(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Get call statistics for a date range."""
    try:
        supabase = get_supabase_client()
        
        query = supabase.table("calls").select("status, outcome, duration_seconds")
        
        if start_date:
            query = query.gte("created_at", start_date)
        if end_date:
            query = query.lte("created_at", end_date)
        
        result = query.execute()
        calls = result.data or []
        
        stats = {
            "total_calls": len(calls),
            "by_status": {},
            "by_outcome": {},
            "total_duration_seconds": 0,
            "avg_duration_seconds": 0,
        }
        
        for call in calls:
            status = call.get("status", "unknown")
            outcome = call.get("outcome", "unknown")
            duration = call.get("duration_seconds", 0) or 0
            
            stats["by_status"][status] = stats["by_status"].get(status, 0) + 1
            if outcome:
                stats["by_outcome"][outcome] = stats["by_outcome"].get(outcome, 0) + 1
            stats["total_duration_seconds"] += duration
        
        if stats["total_calls"] > 0:
            stats["avg_duration_seconds"] = stats["total_duration_seconds"] / stats["total_calls"]
        
        return stats
        
    except Exception as e:
        print(f"[DB] Failed to get statistics: {e}")
        return {}


SCHEMA_SQL = """
-- Calls table
CREATE TABLE IF NOT EXISTS calls (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_sid TEXT UNIQUE,
    phone_number TEXT NOT NULL,
    prompt_intro TEXT,
    system_prompt TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    outcome TEXT,
    summary TEXT,
    answered_by TEXT,
    duration_seconds INTEGER,
    scheduled_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    ended_at TIMESTAMPTZ,
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Transcripts table
CREATE TABLE IF NOT EXISTS transcripts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_sid TEXT NOT NULL REFERENCES calls(call_sid),
    transcript JSONB NOT NULL,
    turn_count INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Call summaries table
CREATE TABLE IF NOT EXISTS call_summaries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_sid TEXT NOT NULL REFERENCES calls(call_sid),
    summary TEXT,
    outcome TEXT,
    intents TEXT[],
    duration_seconds FLOAT,
    turn_count INTEGER,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Scheduled jobs table (for cron)
CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    phone_numbers TEXT[] NOT NULL,
    prompt_intro TEXT,
    system_prompt TEXT,
    cron_expression TEXT NOT NULL,
    active BOOLEAN DEFAULT true,
    last_run TIMESTAMPTZ,
    run_count INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_calls_status ON calls(status);
CREATE INDEX IF NOT EXISTS idx_calls_outcome ON calls(outcome);
CREATE INDEX IF NOT EXISTS idx_calls_phone ON calls(phone_number);
CREATE INDEX IF NOT EXISTS idx_calls_created ON calls(created_at);
CREATE INDEX IF NOT EXISTS idx_transcripts_call_sid ON transcripts(call_sid);
CREATE INDEX IF NOT EXISTS idx_summaries_call_sid ON call_summaries(call_sid);
"""


def get_schema_sql() -> str:
    """Return SQL schema for Supabase tables."""
    return SCHEMA_SQL
