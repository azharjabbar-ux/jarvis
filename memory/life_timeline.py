"""Life Timeline — Major life events and memories across time"""
"""JARVIS — Life Timeline | memory/life_timeline.py
Records major life events, milestones, experiences across time.
"""
import asyncio, json, logging, os, time, uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.LifeTimeline")

CATEGORIES = ["achievement","health","personal","career","learning","travel","relationship","system","other"]

@dataclass
class LifeEvent:
    event_id: str
    title: str
    description: str = ""
    category: str = "personal"
    date: str = ""
    emotion: str = "neutral"
    importance: float = 0.5
    tags: List[str] = field(default_factory=list)
    linked_people: List[str] = field(default_factory=list)
    media_paths: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id, "title": self.title,
            "description": self.description, "category": self.category,
            "date": self.date, "emotion": self.emotion,
            "importance": self.importance, "tags": self.tags,
            "linked_people": self.linked_people,
            "created_at": self.created_at, "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LifeEvent":
        e = cls(event_id=d["event_id"], title=d["title"])
        for k in ["description","category","date","emotion","importance",
                  "tags","linked_people","created_at","metadata"]:
            if k in d:
                setattr(e, k, d[k])
        return e


class LifeTimeline:
    """
    Chronological record of major life events.
    Provides timeline queries, milestone detection, and anniversary reminders.
    """

    def __init__(self, data_dir: str = "data"):
        self._file   = os.path.join(data_dir, "memory_store", "life_timeline.json")
        self._events: Dict[str, LifeEvent] = {}
        self._lock   = asyncio.Lock()
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    async def initialize(self):
        logger.info(f"LifeTimeline ready | {len(self._events)} events")

    async def add_event(
        self,
        title: str,
        description: str = "",
        category: str = "personal",
        date: str = "",
        emotion: str = "neutral",
        importance: float = 0.5,
        tags: List[str] = None,
        linked_people: List[str] = None,
    ) -> LifeEvent:
        from datetime import datetime
        async with self._lock:
            event = LifeEvent(
                event_id=str(uuid.uuid4()),
                title=title, description=description,
                category=category,
                date=date or datetime.now().strftime("%Y-%m-%d"),
                emotion=emotion, importance=importance,
                tags=tags or [], linked_people=linked_people or [],
            )
            self._events[event.event_id] = event
            self._save()
            logger.info(f"Life event recorded: {title}")
            return event

    async def get_by_category(self, category: str) -> List[LifeEvent]:
        return sorted(
            [e for e in self._events.values() if e.category == category],
            key=lambda e: e.date, reverse=True
        )

    async def get_by_date_range(self, start: str, end: str) -> List[LifeEvent]:
        return sorted(
            [e for e in self._events.values() if start <= e.date <= end],
            key=lambda e: e.date
        )

    async def get_recent(self, limit: int = 20) -> List[LifeEvent]:
        return sorted(self._events.values(), key=lambda e: e.created_at, reverse=True)[:limit]

    async def get_highlights(self, min_importance: float = 0.7) -> List[LifeEvent]:
        return sorted(
            [e for e in self._events.values() if e.importance >= min_importance],
            key=lambda e: -e.importance
        )

    def search(self, query: str) -> List[LifeEvent]:
        q = query.lower()
        return [
            e for e in self._events.values()
            if q in e.title.lower() or q in e.description.lower()
               or any(q in t.lower() for t in e.tags)
        ]

    def get_anniversary_reminders(self, days_ahead: int = 7) -> List[Dict]:
        from datetime import datetime, timedelta
        today    = datetime.now()
        results  = []
        for event in self._events.values():
            if not event.date or event.importance < 0.6:
                continue
            try:
                event_date = datetime.strptime(event.date, "%Y-%m-%d")
                this_year  = datetime(today.year, event_date.month, event_date.day)
                if this_year < today:
                    this_year = datetime(today.year + 1, event_date.month, event_date.day)
                days_until = (this_year - today).days
                if days_until <= days_ahead:
                    years_ago = today.year - event_date.year
                    results.append({
                        "title": event.title, "date": event.date,
                        "days_until": days_until, "years_ago": years_ago,
                        "category": event.category,
                    })
            except Exception:
                pass
        return sorted(results, key=lambda x: x["days_until"])

    def generate_summary(self) -> str:
        if not self._events:
            return "No life events recorded yet."
        by_cat = {}
        for e in self._events.values():
            by_cat.setdefault(e.category, []).append(e.title)
        lines = [f"**{cat.capitalize()}** ({len(events)} events): {', '.join(events[:3])}"
                 for cat, events in by_cat.items()]
        return f"Life Timeline Summary ({len(self._events)} events):\n" + "\n".join(lines)

    def _save(self):
        try:
            with open(self._file, "w") as f:
                json.dump([e.to_dict() for e in self._events.values()], f, indent=2)
        except Exception as ex:
            logger.warning(f"Timeline save failed: {ex}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                for d in json.load(f):
                    e = LifeEvent.from_dict(d)
                    self._events[e.event_id] = e
        except Exception as ex:
            logger.warning(f"Timeline load failed: {ex}")

    def get_stats(self) -> dict:
        by_cat = {}
        for e in self._events.values():
            by_cat[e.category] = by_cat.get(e.category, 0) + 1
        return {"total": len(self._events), "by_category": by_cat}

    def __repr__(self):
        return f"<LifeTimeline events={len(self._events)}>"