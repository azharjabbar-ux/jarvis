"""Task Queue — Async multi-worker task management"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — TASK QUEUE                                       ║
║                core/task_queue.py                                            ║
║                                                                              ║
║  Async multi-worker task queue with priority, retries, timeouts,             ║
║  dependency chains, and task lifecycle management.                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Optional

logger = logging.getLogger("JARVIS.TaskQueue")


class TaskStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    DONE      = "done"
    FAILED    = "failed"
    CANCELLED = "cancelled"
    RETRYING  = "retrying"


@dataclass
class Task:
    """A unit of work in the JARVIS task queue."""
    task_id: str
    name: str
    coro_fn: Callable[..., Coroutine]
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    priority: int = 5                        # 1=highest, 10=lowest
    max_retries: int = 2
    timeout: float = 30.0
    depends_on: List[str] = field(default_factory=list)   # task_ids
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    retries: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    source: str = "system"
    tags: List[str] = field(default_factory=list)

    def duration(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return self.finished_at - self.started_at
        return None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "status": self.status.value,
            "priority": self.priority,
            "retries": self.retries,
            "duration": self.duration(),
            "error": self.error,
            "source": self.source,
            "tags": self.tags,
        }


class TaskQueue:
    """
    Async priority task queue with multiple workers.

    Features:
    - Priority-based scheduling (1=highest)
    - Configurable worker pool
    - Auto-retry with exponential backoff
    - Task timeout enforcement
    - Dependency resolution
    - Full task lifecycle tracking
    - Pause/resume individual tasks or full queue
    """

    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._tasks: Dict[str, Task] = {}
        self._workers: List[asyncio.Task] = []
        self._running = False
        self._paused = False
        self._completed: List[Task] = []
        self._failed: List[Task] = []
        self._stats = {
            "submitted": 0, "completed": 0,
            "failed": 0, "retried": 0, "cancelled": 0,
        }
        logger.info(f"TaskQueue initialized with {max_workers} workers")

    # ── LIFECYCLE ─────────────────────────────────────────────────────────────

    async def start(self):
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker(i))
            for i in range(self.max_workers)
        ]
        logger.info(f"TaskQueue started — {self.max_workers} workers active")

    async def stop(self):
        self._running = False
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        logger.info(f"TaskQueue stopped | stats={self._stats}")

    def pause(self):
        self._paused = True
        logger.info("TaskQueue paused")

    def resume(self):
        self._paused = False
        logger.info("TaskQueue resumed")

    # ── SUBMIT ────────────────────────────────────────────────────────────────

    async def submit(
        self,
        coro_fn: Callable[..., Coroutine],
        *args,
        name: str = "",
        priority: int = 5,
        timeout: float = 30.0,
        max_retries: int = 2,
        depends_on: List[str] = None,
        source: str = "system",
        tags: List[str] = None,
        **kwargs,
    ) -> str:
        """Submit a coroutine function to the queue. Returns task_id."""
        task_id = str(uuid.uuid4())
        task = Task(
            task_id=task_id,
            name=name or getattr(coro_fn, "__name__", "unknown"),
            coro_fn=coro_fn,
            args=args,
            kwargs=kwargs,
            priority=priority,
            timeout=timeout,
            max_retries=max_retries,
            depends_on=depends_on or [],
            source=source,
            tags=tags or [],
        )
        self._tasks[task_id] = task
        await self._queue.put((priority, time.time(), task_id))
        self._stats["submitted"] += 1
        logger.debug(f"Task submitted [{task.name}] id={task_id[:8]} priority={priority}")
        return task_id

    async def submit_and_wait(self, coro_fn: Callable, *args, timeout: float = 30.0, **kwargs) -> Any:
        """Submit a task and wait for its result."""
        task_id = await self.submit(coro_fn, *args, timeout=timeout, **kwargs)
        return await self.wait_for_task(task_id, timeout=timeout + 5)

    # ── CONTROL ───────────────────────────────────────────────────────────────

    def cancel(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task and task.status == TaskStatus.PENDING:
            task.status = TaskStatus.CANCELLED
            self._stats["cancelled"] += 1
            logger.info(f"Task cancelled: {task_id[:8]}")
            return True
        return False

    async def wait_for_task(self, task_id: str, timeout: float = 60.0) -> Any:
        """Wait for a specific task to complete, return its result."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            task = self._tasks.get(task_id)
            if task:
                if task.status == TaskStatus.DONE:
                    return task.result
                if task.status in (TaskStatus.FAILED, TaskStatus.CANCELLED):
                    raise RuntimeError(f"Task {task_id[:8]} {task.status.value}: {task.error}")
            await asyncio.sleep(0.1)
        raise asyncio.TimeoutError(f"Task {task_id[:8]} timed out after {timeout}s")

    # ── WORKER ────────────────────────────────────────────────────────────────

    async def _worker(self, worker_id: int):
        logger.debug(f"Worker-{worker_id} started")
        while self._running:
            if self._paused:
                await asyncio.sleep(0.2)
                continue

            try:
                try:
                    _, _, task_id = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue

                task = self._tasks.get(task_id)
                if not task or task.status == TaskStatus.CANCELLED:
                    self._queue.task_done()
                    continue

                # Dependency check
                if not await self._deps_satisfied(task):
                    # Re-queue with small delay
                    await asyncio.sleep(0.5)
                    await self._queue.put((task.priority, time.time(), task_id))
                    self._queue.task_done()
                    continue

                await self._execute(task, worker_id)
                self._queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker-{worker_id} error: {e}", exc_info=True)

        logger.debug(f"Worker-{worker_id} stopped")

    async def _execute(self, task: Task, worker_id: int):
        task.status = TaskStatus.RUNNING
        task.started_at = time.time()
        logger.debug(f"Worker-{worker_id} running [{task.name}] id={task.task_id[:8]}")

        for attempt in range(task.max_retries + 1):
            try:
                coro = task.coro_fn(*task.args, **task.kwargs)
                task.result = await asyncio.wait_for(coro, timeout=task.timeout)
                task.status = TaskStatus.DONE
                task.finished_at = time.time()
                self._completed.append(task)
                self._stats["completed"] += 1
                logger.debug(f"Task DONE [{task.name}] in {task.duration():.2f}s")
                return

            except asyncio.TimeoutError:
                task.error = f"Timeout after {task.timeout}s"
                logger.warning(f"Task timeout [{task.name}] attempt {attempt+1}")
            except Exception as e:
                task.error = str(e)
                logger.warning(f"Task error [{task.name}] attempt {attempt+1}: {e}")

            if attempt < task.max_retries:
                task.status = TaskStatus.RETRYING
                task.retries += 1
                self._stats["retried"] += 1
                backoff = 2 ** attempt
                await asyncio.sleep(backoff)
            else:
                task.status = TaskStatus.FAILED
                task.finished_at = time.time()
                self._failed.append(task)
                self._stats["failed"] += 1
                logger.error(f"Task FAILED [{task.name}]: {task.error}")

    async def _deps_satisfied(self, task: Task) -> bool:
        for dep_id in task.depends_on:
            dep = self._tasks.get(dep_id)
            if dep is None or dep.status != TaskStatus.DONE:
                return False
        return True

    # ── QUERY ─────────────────────────────────────────────────────────────────

    def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "queue_size": self._queue.qsize(),
            "total_tasks": len(self._tasks),
            "workers": self.max_workers,
            "paused": self._paused,
        }

    def get_running(self) -> List[dict]:
        return [t.to_dict() for t in self._tasks.values() if t.status == TaskStatus.RUNNING]

    def get_pending(self) -> List[dict]:
        return [t.to_dict() for t in self._tasks.values() if t.status == TaskStatus.PENDING]

    def get_failed(self) -> List[dict]:
        return [t.to_dict() for t in self._failed]

    def clear_completed(self, older_than_sec: float = 3600):
        cutoff = time.time() - older_than_sec
        before = len(self._completed)
        self._completed = [t for t in self._completed if (t.finished_at or 0) > cutoff]
        pruned = before - len(self._completed)
        if pruned:
            logger.debug(f"Pruned {pruned} completed tasks")

    def __repr__(self):
        return f"<TaskQueue workers={self.max_workers} queued={self._queue.qsize()} tasks={len(self._tasks)}>"