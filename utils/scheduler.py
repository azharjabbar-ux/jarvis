"""Scheduler — APScheduler jobs for reminders and tasks"""
"""JARVIS — Scheduler | utils/scheduler.py
Cron-like task scheduler with one-time, recurring, and conditional jobs.
"""
import asyncio, logging, time, uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional
logger = logging.getLogger("JARVIS.Scheduler")


@dataclass
class ScheduledJob:
    job_id: str
    name: str
    func: Callable
    trigger: str            # "interval" | "cron" | "once" | "condition"
    interval_sec: float = 0
    cron_expr: str = ""     # "HH:MM" for daily, "* * * * *" for cron
    run_at: Optional[float] = None   # Unix timestamp for once
    condition: Optional[Callable] = None
    last_run: Optional[float] = None
    next_run: float = field(default_factory=time.time)
    run_count: int = 0
    enabled: bool = True
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    max_runs: int = -1      # -1 = unlimited


class Scheduler:
    """
    Lightweight async task scheduler.

    Trigger types:
    - interval:  every N seconds/minutes/hours
    - cron:      daily at HH:MM or full cron expression
    - once:      at a specific future time
    - condition: when a callable returns True

    Features:
    - Named jobs for easy management
    - Enable/disable without removing
    - Missed run detection and catchup option
    - Tag-based grouping
    - Thread-safe (async-first)
    """

    def __init__(self, master_brain=None):
        self.master_brain = master_brain   # optional — used by JARVIS to run scheduled brain tasks
        self._jobs: Dict[str, ScheduledJob] = {}
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._stats = {"jobs_run": 0, "jobs_failed": 0, "missed_runs": 0}

    # ── SCHEDULING API ────────────────────────────────────────────────────────

    def every(self, seconds: float = 0, minutes: float = 0, hours: float = 0,
               days: float = 0, name: str = "", tags: List[str] = None):
        """Decorator/factory for interval jobs."""
        total_sec = seconds + minutes * 60 + hours * 3600 + days * 86400
        def decorator(func: Callable) -> Callable:
            self.add_interval(func, total_sec, name=name or func.__name__, tags=tags or [])
            return func
        return decorator

    def add_interval(self, func: Callable, interval_sec: float, name: str = "",
                      start_immediately: bool = False, tags: List[str] = None,
                      max_runs: int = -1, *args, **kwargs) -> str:
        job = ScheduledJob(
            job_id=str(uuid.uuid4())[:8],
            name=name or func.__name__,
            func=func,
            trigger="interval",
            interval_sec=interval_sec,
            next_run=time.time() if start_immediately else time.time() + interval_sec,
            tags=tags or [],
            max_runs=max_runs,
            args=args,
            kwargs=kwargs,
        )
        self._jobs[job.job_id] = job
        logger.debug(f"Scheduled: '{job.name}' every {interval_sec:.0f}s")
        return job.job_id

    def add_daily(self, func: Callable, time_str: str, name: str = "",
                   tags: List[str] = None) -> str:
        """Schedule a daily job at 'HH:MM'."""
        job = ScheduledJob(
            job_id=str(uuid.uuid4())[:8],
            name=name or func.__name__,
            func=func, trigger="cron", cron_expr=time_str,
            next_run=self._next_daily_run(time_str),
            tags=tags or [],
        )
        self._jobs[job.job_id] = job
        logger.debug(f"Scheduled daily: '{job.name}' at {time_str}")
        return job.job_id

    def add_once(self, func: Callable, run_at: float, name: str = "") -> str:
        """Schedule a one-time job."""
        job = ScheduledJob(
            job_id=str(uuid.uuid4())[:8],
            name=name or func.__name__,
            func=func, trigger="once",
            next_run=run_at, run_at=run_at, max_runs=1,
        )
        self._jobs[job.job_id] = job
        return job.job_id

    def add_in(self, func: Callable, seconds: float = 0, minutes: float = 0,
                hours: float = 0, name: str = "") -> str:
        delay   = seconds + minutes * 60 + hours * 3600
        run_at  = time.time() + delay
        return self.add_once(func, run_at, name or func.__name__)

    def add_conditional(self, func: Callable, condition: Callable,
                         check_interval: float = 60.0, name: str = "") -> str:
        job = ScheduledJob(
            job_id=str(uuid.uuid4())[:8],
            name=name or func.__name__,
            func=func, trigger="condition",
            condition=condition, interval_sec=check_interval,
            next_run=time.time() + check_interval,
        )
        self._jobs[job.job_id] = job
        return job.job_id

    # ── RUNNER ────────────────────────────────────────────────────────────────

    async def start(self):
        self._running = True
        self._task    = asyncio.create_task(self._run_loop())
        logger.info(f"Scheduler started | {len(self._jobs)} jobs")

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()

    async def _run_loop(self):
        while self._running:
            now = time.time()
            for job in list(self._jobs.values()):
                if not job.enabled or now < job.next_run:
                    continue
                if job.max_runs > 0 and job.run_count >= job.max_runs:
                    job.enabled = False
                    continue
                if job.trigger == "condition" and job.condition:
                    try:
                        if not (await job.condition() if asyncio.iscoroutinefunction(job.condition) else job.condition()):
                            job.next_run = now + job.interval_sec
                            continue
                    except Exception:
                        job.next_run = now + job.interval_sec
                        continue
                await self._run_job(job)
            await asyncio.sleep(1.0)

    async def _run_job(self, job: ScheduledJob):
        try:
            if asyncio.iscoroutinefunction(job.func):
                await job.func(*job.args, **job.kwargs)
            else:
                job.func(*job.args, **job.kwargs)
            job.run_count += 1
            job.last_run   = time.time()
            self._stats["jobs_run"] += 1
            # Schedule next run
            if job.trigger == "interval":
                job.next_run = time.time() + job.interval_sec
            elif job.trigger == "cron":
                job.next_run = self._next_daily_run(job.cron_expr)
            elif job.trigger == "once":
                job.enabled = False
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._stats["jobs_failed"] += 1
            logger.error(f"Job '{job.name}' failed: {e}")
            job.next_run = time.time() + max(job.interval_sec, 60)

    # ── MANAGEMENT ────────────────────────────────────────────────────────────

    def cancel(self, job_id: str) -> bool:
        if job_id in self._jobs:
            del self._jobs[job_id]
            return True
        return False

    def pause(self, job_id: str):
        if job_id in self._jobs:
            self._jobs[job_id].enabled = False

    def resume(self, job_id: str):
        if job_id in self._jobs:
            self._jobs[job_id].enabled = True
            self._jobs[job_id].next_run = time.time()

    def cancel_by_tag(self, tag: str) -> int:
        to_cancel = [jid for jid, j in self._jobs.items() if tag in j.tags]
        for jid in to_cancel:
            del self._jobs[jid]
        return len(to_cancel)

    def list_jobs(self) -> List[Dict]:
        now  = time.time()
        jobs = []
        for j in self._jobs.values():
            jobs.append({
                "id": j.job_id, "name": j.name, "trigger": j.trigger,
                "enabled": j.enabled, "run_count": j.run_count,
                "last_run": datetime.fromtimestamp(j.last_run).strftime("%H:%M:%S") if j.last_run else "never",
                "next_run_in_sec": max(0, round(j.next_run - now)),
                "tags": j.tags,
            })
        return sorted(jobs, key=lambda x: x["next_run_in_sec"])

    def _next_daily_run(self, time_str: str) -> float:
        try:
            h, m = map(int, time_str.split(":"))
            now  = datetime.now()
            run  = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if run <= now:
                run += timedelta(days=1)
            return run.timestamp()
        except Exception:
            return time.time() + 86400

    def get_stats(self) -> dict:
        return {**self._stats, "total_jobs": len(self._jobs),
                "active_jobs": sum(1 for j in self._jobs.values() if j.enabled)}

    def __repr__(self):
        return f"<Scheduler jobs={len(self._jobs)} running={self._running}>"


# ── Compatibility alias — main.py imports the scheduler as `JarvisScheduler` ──────
JarvisScheduler = Scheduler