"""Task Memory — Projects, deadlines, ongoing assignments"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — TASK MEMORY                                      ║
║                memory/task_memory.py                                         ║
║                                                                              ║
║  Stores and manages tasks, projects, deadlines, reminders, goals.            ║
║  Persists to JSON. Provides upcoming event queries for proactive engine.     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio, json, logging, os, time, uuid
_time = time  # module alias — some dataclasses below define a field named `time` that shadows the module
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.TaskMemory")


class TaskStatus(Enum):
    PENDING   = "pending"
    IN_PROGRESS = "in_progress"
    DONE      = "done"
    CANCELLED = "cancelled"
    OVERDUE   = "overdue"


class Priority(Enum):
    LOW    = 1
    MEDIUM = 2
    HIGH   = 3
    URGENT = 4


@dataclass
class Task:
    task_id: str
    title: str
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    priority: Priority = Priority.MEDIUM
    due_date: Optional[str] = None       # ISO date string YYYY-MM-DD
    due_time: Optional[str] = None       # HH:MM
    project: str = ""
    tags: List[str] = field(default_factory=list)
    subtasks: List[str] = field(default_factory=list)
    reminder_min: int = 15               # minutes before due
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_overdue(self) -> bool:
        if not self.due_date:
            return False
        try:
            due = datetime.strptime(self.due_date, "%Y-%m-%d")
            return due.date() < datetime.now().date() and self.status == TaskStatus.PENDING
        except Exception:
            return False

    def due_in_minutes(self) -> Optional[float]:
        if not self.due_date:
            return None
        try:
            dt_str = f"{self.due_date} {self.due_time or '23:59'}"
            due_dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
            return (due_dt - datetime.now()).total_seconds() / 60
        except Exception:
            return None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "priority": self.priority.value,
            "due_date": self.due_date,
            "due_time": self.due_time,
            "project": self.project,
            "tags": self.tags,
            "subtasks": self.subtasks,
            "reminder_min": self.reminder_min,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        t = cls(task_id=d["task_id"], title=d["title"])
        t.description  = d.get("description", "")
        t.status       = TaskStatus(d.get("status", "pending"))
        t.priority     = Priority(d.get("priority", 2))
        t.due_date     = d.get("due_date")
        t.due_time     = d.get("due_time")
        t.project      = d.get("project", "")
        t.tags         = d.get("tags", [])
        t.subtasks     = d.get("subtasks", [])
        t.reminder_min = d.get("reminder_min", 15)
        t.created_at   = d.get("created_at", time.time())
        t.completed_at = d.get("completed_at")
        t.metadata     = d.get("metadata", {})
        return t


@dataclass
class CalendarEvent:
    event_id: str
    title: str
    date: str
    time: str = "09:00"
    duration_min: int = 60
    type: str = "event"            # event | reminder | deadline
    notes: str = ""
    location: str = ""
    attendees: List[str] = field(default_factory=list)
    recurring: str = ""            # daily | weekly | monthly | ""
    created_at: float = field(default_factory=_time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def start_timestamp(self) -> Optional[float]:
        try:
            dt = datetime.strptime(f"{self.date} {self.time}", "%Y-%m-%d %H:%M")
            return dt.timestamp()
        except Exception:
            return None

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "title": self.title,
            "date": self.date,
            "time": self.time,
            "duration_min": self.duration_min,
            "type": self.type,
            "notes": self.notes,
            "location": self.location,
            "attendees": self.attendees,
            "recurring": self.recurring,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CalendarEvent":
        e = cls(event_id=d["event_id"], title=d["title"], date=d["date"])
        e.time         = d.get("time", "09:00")
        e.duration_min = d.get("duration_min", 60)
        e.type         = d.get("type", "event")
        e.notes        = d.get("notes", "")
        e.location     = d.get("location", "")
        e.attendees    = d.get("attendees", [])
        e.recurring    = d.get("recurring", "")
        e.created_at   = d.get("created_at", time.time())
        e.metadata     = d.get("metadata", {})
        return e


class TaskMemory:
    """
    Persistent task and calendar event store.

    - CRUD for tasks with priority, status, due dates
    - Calendar events with conflict detection
    - Upcoming event queries for proactive engine
    - Overdue task detection
    - Project grouping
    - JSON persistence
    """

    def __init__(self, data_dir: str = "data"):
        self._tasks_file  = os.path.join(data_dir, "memory_store", "tasks.json")
        self._events_file = os.path.join(data_dir, "memory_store", "events.json")
        self._tasks:  Dict[str, Task]          = {}
        self._events: Dict[str, CalendarEvent] = {}
        self._lock    = asyncio.Lock()
        os.makedirs(os.path.dirname(self._tasks_file), exist_ok=True)

    async def initialize(self):
        self._load_tasks()
        self._load_events()
        logger.info(f"TaskMemory loaded {len(self._tasks)} tasks, {len(self._events)} events")

    # ── TASKS ─────────────────────────────────────────────────────────────────

    async def add_task(
        self,
        title: str,
        description: str = "",
        due_date: str = None,
        due_time: str = None,
        priority: int = 2,
        project: str = "",
        tags: List[str] = None,
    ) -> Task:
        async with self._lock:
            task = Task(
                task_id=str(uuid.uuid4()),
                title=title,
                description=description,
                due_date=due_date,
                due_time=due_time,
                priority=Priority(priority),
                project=project,
                tags=tags or [],
            )
            self._tasks[task.task_id] = task
            self._save_tasks()
            return task

    async def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    async def update_task(self, task_id: str, **updates) -> bool:
        async with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            for key, val in updates.items():
                if hasattr(task, key):
                    setattr(task, key, val)
            self._save_tasks()
            return True

    async def complete_task(self, task_id: str) -> bool:
        return await self.update_task(task_id, status=TaskStatus.DONE,
                                      completed_at=time.time())

    async def delete_task(self, task_id: str) -> bool:
        async with self._lock:
            if task_id in self._tasks:
                del self._tasks[task_id]
                self._save_tasks()
                return True
            return False

    def get_all_tasks(self, status: TaskStatus = None, project: str = None) -> List[Task]:
        tasks = list(self._tasks.values())
        if status:
            tasks = [t for t in tasks if t.status == status]
        if project:
            tasks = [t for t in tasks if t.project == project]
        return sorted(tasks, key=lambda t: (-t.priority.value, t.created_at))

    def get_overdue_tasks(self) -> List[Task]:
        return [t for t in self._tasks.values() if t.is_overdue()]

    def get_due_soon(self, hours: int = 24) -> List[Task]:
        """Tasks due within the next N hours."""
        results = []
        for task in self._tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            mins = task.due_in_minutes()
            if mins is not None and 0 <= mins <= hours * 60:
                results.append(task)
        return sorted(results, key=lambda t: t.due_in_minutes() or 9999)

    def get_by_project(self) -> Dict[str, List[Task]]:
        projects: Dict[str, List[Task]] = {}
        for task in self._tasks.values():
            p = task.project or "Inbox"
            projects.setdefault(p, []).append(task)
        return projects

    # ── CALENDAR EVENTS ───────────────────────────────────────────────────────

    async def add_event(self, event_data: dict) -> CalendarEvent:
        async with self._lock:
            event_id = event_data.get("id", str(uuid.uuid4()))
            event = CalendarEvent(
                event_id=event_id,
                title=event_data.get("title", "Event"),
                date=event_data.get("date", datetime.now().strftime("%Y-%m-%d")),
                time=event_data.get("time", "09:00"),
                duration_min=int(event_data.get("duration_min", 60)),
                type=event_data.get("type", "event"),
                notes=event_data.get("notes", ""),
                location=event_data.get("location", ""),
            )
            self._events[event_id] = event
            self._save_events()
            return event

    async def get_upcoming_events(
        self,
        minutes_ahead: int = 60,
        days_ahead: int = 0,
    ) -> List[Dict]:
        """Return events occurring within the next N minutes (or days)."""
        now     = datetime.now()
        cutoff  = now + timedelta(minutes=minutes_ahead, days=days_ahead)
        results = []
        for event in self._events.values():
            try:
                dt_str = f"{event.date} {event.time}"
                dt     = datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
                if now <= dt <= cutoff:
                    results.append({
                        **event.to_dict(),
                        "start_time": dt.timestamp(),
                        "in_minutes": int((dt - now).total_seconds() / 60),
                    })
            except Exception:
                pass
        return sorted(results, key=lambda e: e["start_time"])

    async def get_today_events(self) -> List[CalendarEvent]:
        today = datetime.now().strftime("%Y-%m-%d")
        return sorted(
            [e for e in self._events.values() if e.date == today],
            key=lambda e: e.time,
        )

    async def delete_event(self, event_id: str) -> bool:
        async with self._lock:
            if event_id in self._events:
                del self._events[event_id]
                self._save_events()
                return True
            return False

    def check_conflicts(self, date: str, time_: str, duration: int) -> List[CalendarEvent]:
        """Find events that overlap with the given time slot."""
        try:
            new_start = datetime.strptime(f"{date} {time_}", "%Y-%m-%d %H:%M")
            new_end   = new_start + timedelta(minutes=duration)
            conflicts = []
            for event in self._events.values():
                if event.date != date:
                    continue
                e_start = datetime.strptime(f"{event.date} {event.time}", "%Y-%m-%d %H:%M")
                e_end   = e_start + timedelta(minutes=event.duration_min)
                if new_start < e_end and new_end > e_start:
                    conflicts.append(event)
            return conflicts
        except Exception:
            return []

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_tasks(self):
        try:
            with open(self._tasks_file, "w") as f:
                json.dump([t.to_dict() for t in self._tasks.values()], f, indent=2)
        except Exception as e:
            logger.warning(f"Task save failed: {e}")

    def _load_tasks(self):
        if not os.path.exists(self._tasks_file):
            return
        try:
            with open(self._tasks_file) as f:
                for d in json.load(f):
                    t = Task.from_dict(d)
                    self._tasks[t.task_id] = t
        except Exception as e:
            logger.warning(f"Task load failed: {e}")

    def _save_events(self):
        try:
            with open(self._events_file, "w") as f:
                json.dump([e.to_dict() for e in self._events.values()], f, indent=2)
        except Exception as e:
            logger.warning(f"Event save failed: {e}")

    def _load_events(self):
        if not os.path.exists(self._events_file):
            return
        try:
            with open(self._events_file) as f:
                for d in json.load(f):
                    e = CalendarEvent.from_dict(d)
                    self._events[e.event_id] = e
        except Exception as e:
            logger.warning(f"Event load failed: {e}")

    # ── STATS ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        pending   = sum(1 for t in self._tasks.values() if t.status == TaskStatus.PENDING)
        done      = sum(1 for t in self._tasks.values() if t.status == TaskStatus.DONE)
        overdue   = len(self.get_overdue_tasks())
        return {
            "total_tasks": len(self._tasks),
            "pending": pending,
            "done": done,
            "overdue": overdue,
            "total_events": len(self._events),
        }

    def __repr__(self):
        return f"<TaskMemory tasks={len(self._tasks)} events={len(self._events)}>"