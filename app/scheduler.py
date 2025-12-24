"""
Task Scheduler and Background Queue.
Replaces Celery/Redis with Python-native APScheduler and asyncio.
"""
import asyncio
from typing import Optional, List, Dict, Any, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid
from concurrent.futures import ThreadPoolExecutor

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.jobstores.memory import MemoryJobStore
from twilio.rest import Client

from app.config import config


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    """Background task."""
    task_id: str
    name: str
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class BackgroundTaskQueue:
    """
    In-memory async task queue.
    Replaces Redis/Celery for background task processing.
    """
    
    def __init__(self, max_workers: int = 4):
        self._queue: asyncio.Queue[Task] = asyncio.Queue()
        self._tasks: Dict[str, Task] = {}
        self._handlers: Dict[str, Callable] = {}
        self._running = False
        self._workers: List[asyncio.Task] = []
        self._max_workers = max_workers
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
    
    def register(self, name: str, handler: Callable) -> None:
        """Register a task handler."""
        self._handlers[name] = handler
    
    async def enqueue(
        self,
        name: str,
        *args,
        delay_seconds: float = 0,
        **kwargs
    ) -> str:
        """
        Add a task to the queue.
        
        Args:
            name: Registered task name
            args: Positional arguments for handler
            delay_seconds: Delay before execution
            kwargs: Keyword arguments for handler
        
        Returns:
            Task ID
        """
        task_id = str(uuid.uuid4())
        
        task = Task(
            task_id=task_id,
            name=name,
            args=args,
            kwargs=kwargs,
        )
        
        self._tasks[task_id] = task
        
        if delay_seconds > 0:
            asyncio.create_task(self._delayed_enqueue(task, delay_seconds))
        else:
            await self._queue.put(task)
        
        return task_id
    
    async def _delayed_enqueue(self, task: Task, delay: float) -> None:
        """Enqueue task after delay."""
        await asyncio.sleep(delay)
        await self._queue.put(task)
    
    async def start(self) -> None:
        """Start background workers."""
        if self._running:
            return
        
        self._running = True
        
        for i in range(self._max_workers):
            worker = asyncio.create_task(self._worker(i))
            self._workers.append(worker)
        
        print(f"[Queue] Started {self._max_workers} workers")
    
    async def stop(self) -> None:
        """Stop background workers."""
        self._running = False
        
        for worker in self._workers:
            worker.cancel()
        
        self._workers.clear()
        self._executor.shutdown(wait=False)
        print("[Queue] Stopped workers")
    
    async def _worker(self, worker_id: int) -> None:
        """Worker loop that processes tasks."""
        while self._running:
            try:
                task = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0
                )
                
                await self._execute_task(task)
                self._queue.task_done()
                
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[Worker {worker_id}] Error: {e}")
    
    async def _execute_task(self, task: Task) -> None:
        """Execute a single task."""
        handler = self._handlers.get(task.name)
        
        if not handler:
            task.status = TaskStatus.FAILED
            task.error = f"Unknown task: {task.name}"
            return
        
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.utcnow()
        
        try:
            if asyncio.iscoroutinefunction(handler):
                result = await handler(*task.args, **task.kwargs)
            else:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    self._executor,
                    lambda: handler(*task.args, **task.kwargs)
                )
            
            task.result = result
            task.status = TaskStatus.COMPLETED
            
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            print(f"[Task] {task.name} failed: {e}")
        
        finally:
            task.completed_at = datetime.utcnow()
    
    def get_task(self, task_id: str) -> Optional[Task]:
        """Get task by ID."""
        return self._tasks.get(task_id)
    
    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        """Get task status."""
        task = self._tasks.get(task_id)
        return task.status if task else None


class CallScheduler:
    """
    Cron-based call scheduler using APScheduler.
    Replaces Celery Beat.
    """
    
    def __init__(self, task_queue: BackgroundTaskQueue):
        self.task_queue = task_queue
        self.scheduler = AsyncIOScheduler(
            jobstores={"default": MemoryJobStore()},
            timezone="UTC",
        )
        self._jobs: Dict[str, Dict[str, Any]] = {}
    
    def start(self) -> None:
        """Start the scheduler."""
        if not self.scheduler.running:
            self.scheduler.start()
            print("[Scheduler] Started")
    
    def stop(self) -> None:
        """Stop the scheduler."""
        if self.scheduler.running:
            self.scheduler.shutdown()
            print("[Scheduler] Stopped")
    
    def schedule_call(
        self,
        phone_number: str,
        prompt_intro: str = "",
        system_prompt: str = "",
        greeting: Optional[str] = None,
        run_at: Optional[datetime] = None,
    ) -> str:
        """
        Schedule a single call.
        
        Args:
            phone_number: Destination number
            prompt_intro: Introduction prompt
            system_prompt: LLM system prompt
            greeting: Custom greeting
            run_at: When to run (None = immediately)
        
        Returns:
            Job ID
        """
        job_id = str(uuid.uuid4())
        
        async def trigger_call():
            await self.task_queue.enqueue(
                "outbound_call",
                phone_number=phone_number,
                prompt_intro=prompt_intro,
                system_prompt=system_prompt,
                greeting=greeting,
            )
        
        if run_at:
            self.scheduler.add_job(
                trigger_call,
                "date",
                run_date=run_at,
                id=job_id,
            )
        else:
            asyncio.create_task(trigger_call())
        
        self._jobs[job_id] = {
            "phone_number": phone_number,
            "scheduled_at": run_at,
        }
        
        return job_id
    
    def schedule_batch(
        self,
        phone_numbers: List[str],
        prompt_intro: str = "",
        system_prompt: str = "",
        cron_expression: str = "0 9 * * 1-5",
        job_name: str = "batch_calls",
    ) -> str:
        """
        Schedule recurring batch calls with cron expression.
        
        Args:
            phone_numbers: List of phone numbers
            prompt_intro: Introduction prompt
            system_prompt: LLM system prompt
            cron_expression: Cron schedule (e.g., "0 9 * * 1-5")
            job_name: Job identifier
        
        Returns:
            Job ID
        """
        job_id = f"{job_name}_{uuid.uuid4().hex[:8]}"
        
        async def trigger_batch():
            for i, phone in enumerate(phone_numbers):
                await self.task_queue.enqueue(
                    "outbound_call",
                    phone_number=phone,
                    prompt_intro=prompt_intro,
                    system_prompt=system_prompt,
                    delay_seconds=i * 30,  # 30 second delay between calls
                )
        
        parts = cron_expression.split()
        if len(parts) == 5:
            trigger = CronTrigger(
                minute=parts[0],
                hour=parts[1],
                day=parts[2],
                month=parts[3],
                day_of_week=parts[4],
            )
            
            self.scheduler.add_job(
                trigger_batch,
                trigger,
                id=job_id,
            )
        
        self._jobs[job_id] = {
            "phone_numbers": phone_numbers,
            "cron": cron_expression,
            "active": True,
        }
        
        print(f"[Scheduler] Created batch job {job_id}: {len(phone_numbers)} numbers")
        return job_id
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a scheduled job."""
        try:
            self.scheduler.remove_job(job_id)
            if job_id in self._jobs:
                del self._jobs[job_id]
            return True
        except Exception:
            return False
    
    def list_jobs(self) -> List[Dict[str, Any]]:
        """List all scheduled jobs."""
        return [
            {"job_id": job_id, **data}
            for job_id, data in self._jobs.items()
        ]


task_queue = BackgroundTaskQueue(max_workers=4)
call_scheduler = CallScheduler(task_queue)


def trigger_outbound_call(
    phone_number: str,
    prompt_intro: str = "",
    system_prompt: str = "",
    greeting: Optional[str] = None,
    db_call_id: Optional[str] = None,
) -> Optional[str]:
    """
    Synchronous function to trigger an outbound call via Twilio.
    Registered as a task handler.
    """
    try:
        client = Client(
            config.twilio.account_sid,
            config.twilio.auth_token,
        )
        
        server_url = config.server.url.rstrip("/")
        
        call = client.calls.create(
            to=phone_number,
            from_=config.twilio.from_number,
            url=f"{server_url}/outbound-webhook",
            status_callback=f"{server_url}/call-status",
            status_callback_event=["initiated", "ringing", "answered", "completed"],
            machine_detection="Enable",
            async_amd="true",
            async_amd_status_callback=f"{server_url}/amd-status",
            async_amd_status_callback_method="POST",
        )
        
        print(f"[Call] Initiated to {phone_number} (SID: {call.sid})")
        return call.sid
        
    except Exception as e:
        print(f"[Call] Failed to initiate to {phone_number}: {e}")
        return None


task_queue.register("outbound_call", trigger_outbound_call)
