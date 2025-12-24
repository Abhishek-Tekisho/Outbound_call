"""
FastAPI Application - Outbound Voice Agent API.
Handles Twilio webhooks, media streams, and call management.
Uses Python-native scheduling (no Redis/Celery).
"""
import os
import json
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream

from dotenv import load_dotenv

from app.config import config
from app.bot import create_voice_pipeline, VoiceAgentPipeline
from app.scheduler import task_queue, call_scheduler, trigger_outbound_call
from app.db import (
    get_supabase_client,
    store_call_record,
    update_call_status,
    store_transcript,
    store_call_summary,
)
from app.call_handler import TwilioCallHandler
from app.conversation import conversation_manager
from app.llm import OpenAILLMService
from app.knowledge import knowledge_base, Document

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown."""
    print("[App] Starting up...")
    
    await knowledge_base.initialize()
    await task_queue.start()
    call_scheduler.start()
    
    yield
    
    print("[App] Shutting down...")
    call_scheduler.stop()
    await task_queue.stop()


app = FastAPI(
    title="AI Outbound Voice Agent",
    description="Production-ready AI-powered outbound calling system",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

call_handler = TwilioCallHandler()

active_pipelines: dict[str, VoiceAgentPipeline] = {}


class CallRequest(BaseModel):
    """Request body for initiating an outbound call."""
    phone_number: str
    prompt_intro: str = ""
    system_prompt: str = ""
    greeting: Optional[str] = None


class DocumentRequest(BaseModel):
    """Request body for adding a document to knowledge base."""
    content: str
    metadata: dict = {}
    doc_id: Optional[str] = None


class ScheduleRequest(BaseModel):
    """Request body for scheduling calls via cron."""
    phone_numbers: list[str]
    prompt_intro: str = ""
    system_prompt: str = ""
    cron_expression: str = "0 9 * * 1-5"  # Default: 9 AM Mon-Fri


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    validation = config.validate_all()
    return {
        "status": "healthy",
        "config_valid": validation,
        "active_calls": len(active_pipelines),
        "scheduler_running": call_scheduler.scheduler.running,
    }


@app.post("/dial")
async def dial(request: CallRequest):
    """
    Queue an outbound call.
    Logs to Supabase and triggers background task.
    """
    try:
        call_db_id = await store_call_record(
            phone_number=request.phone_number,
            prompt_intro=request.prompt_intro,
            system_prompt=request.system_prompt,
            status="queued",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    
    task_id = await task_queue.enqueue(
        "outbound_call",
        phone_number=request.phone_number,
        prompt_intro=request.prompt_intro,
        system_prompt=request.system_prompt,
        greeting=request.greeting,
        db_call_id=call_db_id,
    )
    
    return {
        "task_id": task_id,
        "call_db_id": call_db_id,
        "status": "queued",
    }


@app.post("/outbound-webhook")
async def outbound_webhook(request: Request):
    """
    Twilio webhook for outbound calls.
    Returns TwiML that connects to WebSocket media stream.
    """
    form_data = await request.form()
    call_sid = form_data.get("CallSid", "")
    
    server_url = config.server.url.rstrip("/")
    ws_scheme = "wss" if server_url.startswith("https") else "ws"
    ws_host = server_url.replace("https://", "").replace("http://", "")
    ws_url = f"{ws_scheme}://{ws_host}/media-stream/{call_sid}"
    
    response = VoiceResponse()
    connect = Connect()
    stream = Stream(url=ws_url)
    stream.parameter(name="track", value="both_tracks")
    connect.append(stream)
    response.append(connect)
    
    return Response(content=str(response), media_type="application/xml")


@app.post("/call-status")
async def call_status_webhook(request: Request):
    """
    Twilio status callback webhook.
    Handles call state transitions.
    """
    form_data = await request.form()
    data = dict(form_data)
    
    await call_handler.handle_status_callback(data)
    
    call_sid = data.get("CallSid")
    call_status = data.get("CallStatus", "")
    
    if call_sid:
        await update_call_status(call_sid, call_status)
    
    if call_status in ("completed", "busy", "no-answer", "failed", "canceled"):
        await _finalize_call(call_sid)
    
    return Response(status_code=200)


@app.post("/amd-status")
async def amd_status_webhook(request: Request):
    """
    Twilio Answering Machine Detection callback.
    Handles voicemail detection.
    """
    form_data = await request.form()
    data = dict(form_data)
    
    await call_handler.handle_amd_callback(data)
    
    call_sid = data.get("CallSid")
    answered_by = data.get("AnsweredBy", "")
    
    if call_sid and answered_by in ("machine_start", "machine_end_beep", "machine_end_silence"):
        pipeline = active_pipelines.get(call_sid)
        if pipeline:
            await pipeline.handle_voicemail()
    
    return Response(status_code=200)


@app.websocket("/media-stream/{call_sid}")
async def media_stream(websocket: WebSocket, call_sid: str):
    """
    WebSocket endpoint for Twilio media stream.
    Handles real-time audio streaming for the voice pipeline.
    """
    await websocket.accept()
    
    call_metadata = call_handler.get_call_metadata(call_sid)
    phone_number = call_metadata.to_number if call_metadata else ""
    system_prompt = call_metadata.custom_data.get("system_prompt", "") if call_metadata else ""
    greeting = call_metadata.custom_data.get("greeting") if call_metadata else None
    
    try:
        pipeline = await create_voice_pipeline(
            websocket=websocket,
            call_sid=call_sid,
            phone_number=phone_number,
            system_prompt=system_prompt,
            initial_greeting=greeting,
        )
        
        active_pipelines[call_sid] = pipeline
        
        while pipeline.is_running:
            try:
                data = await websocket.receive_text()
                message = json.loads(data)
                await pipeline.process_media_message(message)
            except WebSocketDisconnect:
                print(f"[WebSocket] Disconnected: {call_sid}")
                break
            except json.JSONDecodeError:
                continue
        
    except WebSocketDisconnect:
        print(f"[WebSocket] Client disconnected: {call_sid}")
    except Exception as e:
        print(f"[WebSocket] Error: {e}")
    finally:
        if call_sid in active_pipelines:
            await active_pipelines[call_sid].stop()
            del active_pipelines[call_sid]
        
        await _finalize_call(call_sid)


async def _finalize_call(call_sid: str) -> None:
    """
    Finalize call - store transcript and summary.
    Called when call ends.
    """
    session = conversation_manager.get_session(call_sid)
    if not session:
        return
    
    try:
        transcript = conversation_manager.get_transcript(call_sid)
        if transcript:
            await store_transcript(call_sid, transcript)
        
        if transcript:
            llm = OpenAILLMService()
            summary = await llm.generate_summary(transcript)
            
            await store_call_summary(
                call_sid=call_sid,
                summary=summary,
                outcome=session.outcome or "unknown",
                intents=session.detected_intents,
                duration_seconds=session.duration_seconds,
                turn_count=session.turn_count,
            )
        
        conversation_manager.remove_session(call_sid)
        
    except Exception as e:
        print(f"[Finalize] Error storing call data: {e}")


@app.post("/knowledge/add")
async def add_document(request: DocumentRequest):
    """Add a document to the knowledge base."""
    try:
        doc = Document(
            content=request.content,
            metadata=request.metadata,
            doc_id=request.doc_id,
        )
        doc_id = await knowledge_base.add_document(doc)
        return {"doc_id": doc_id, "status": "added"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to add document: {e}")


@app.get("/knowledge/search")
async def search_knowledge(query: str, limit: int = 3):
    """Search the knowledge base."""
    try:
        results = await knowledge_base.search(query, limit=limit)
        return {
            "query": query,
            "results": [
                {"text": r.text, "score": r.score, "metadata": r.metadata}
                for r in results
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")


@app.delete("/knowledge/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document from the knowledge base."""
    try:
        success = await knowledge_base.delete_document(doc_id)
        return {"doc_id": doc_id, "deleted": success}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete failed: {e}")


@app.post("/schedule")
async def schedule_calls(request: ScheduleRequest):
    """
    Schedule outbound calls using cron expression.
    Uses APScheduler instead of Celery Beat.
    """
    job_id = call_scheduler.schedule_batch(
        phone_numbers=request.phone_numbers,
        prompt_intro=request.prompt_intro,
        system_prompt=request.system_prompt,
        cron_expression=request.cron_expression,
    )
    
    return {
        "job_id": job_id,
        "phone_count": len(request.phone_numbers),
        "cron": request.cron_expression,
        "status": "scheduled",
    }


@app.get("/schedule/jobs")
async def list_scheduled_jobs():
    """List all scheduled jobs."""
    return {"jobs": call_scheduler.list_jobs()}


@app.delete("/schedule/{job_id}")
async def cancel_scheduled_job(job_id: str):
    """Cancel a scheduled job."""
    success = call_scheduler.cancel_job(job_id)
    return {"job_id": job_id, "cancelled": success}


@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Get background task status."""
    task = task_queue.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return {
        "task_id": task.task_id,
        "name": task.name,
        "status": task.status.value,
        "result": task.result,
        "error": task.error,
        "created_at": task.created_at.isoformat(),
        "completed_at": task.completed_at.isoformat() if task.completed_at else None,
    }


@app.get("/calls/{call_sid}")
async def get_call(call_sid: str):
    """Get call details and status."""
    metadata = call_handler.get_call_metadata(call_sid)
    session = conversation_manager.get_session(call_sid)
    
    if not metadata and not session:
        raise HTTPException(status_code=404, detail="Call not found")
    
    return {
        "call_sid": call_sid,
        "state": metadata.state.value if metadata else None,
        "answered_by": metadata.answered_by.value if metadata else None,
        "session": conversation_manager.get_session_summary(call_sid) if session else None,
    }


@app.post("/calls/{call_sid}/end")
async def end_call(call_sid: str):
    """Force end an active call."""
    pipeline = active_pipelines.get(call_sid)
    if pipeline:
        await pipeline.stop()
    
    success = call_handler.end_call(call_sid)
    
    return {"call_sid": call_sid, "ended": success}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=True,
    )
