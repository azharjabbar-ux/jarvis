"""Behavioral Memory — Daily routines, app habits, schedules"""
"""JARVIS — Behavioral Memory | memory/behavioral_memory.py
Tracks daily routines, app usage, typing patterns, work habits, schedules.
"""
import asyncio, json, logging, os, time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.BehavioralMemory")


@dataclass
class AppUsageEntry:
    app_name: str
    duration_sec: float
    timestamp: float = field(default_factory=time.time)
    date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))


class BehavioralMemory:
    """
    Learns and stores user behavioral patterns.

    Tracks:
    - App usage frequency and duration
    - Active hours (when user works)
    - Typing speed patterns (stress indicator)
    - Screen content categories
    - Daily routine patterns
    - Preferred workflows
    """

    def __init__(self, data_dir: str = "data"):
        self._file        = os.path.join(data_dir, "memory_store", "behavioral.json")
        self._kv: Dict[str, Any]                  = {}
        self._app_usage: List[AppUsageEntry]      = []
        self._active_hours: Dict[int, int]        = defaultdict(int)   # hour → usage_count
        self._typing_speeds: List[float]          = []
        self._screen_categories: Dict[str, int]   = defaultdict(int)
        self._daily_patterns: Dict[str, List]     = defaultdict(list)
        self._lock = asyncio.Lock()
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    async def initialize(self):
        logger.info(f"BehavioralMemory initialized | apps={len(self._app_usage)}")

    # ── KEY-VALUE ─────────────────────────────────────────────────────────────

    async def set(self, key: str, value: Any):
        async with self._lock:
            self._kv[key] = value
            self._save()

    async def get(self, key: str, default: Any = None) -> Any:
        return self._kv.get(key, default)

    # ── APP USAGE ─────────────────────────────────────────────────────────────

    async def log_app_usage(self, app_name: str, duration_sec: float):
        async with self._lock:
            self._app_usage.append(AppUsageEntry(app_name=app_name, duration_sec=duration_sec))
            if len(self._app_usage) > 2000:
                self._app_usage = self._app_usage[-1000:]
            self._active_hours[datetime.now().hour] += 1
            self._save()

    def get_top_apps(self, top_n: int = 10) -> List[Dict]:
        totals: Dict[str, float] = defaultdict(float)
        for entry in self._app_usage:
            totals[entry.app_name] += entry.duration_sec
        sorted_apps = sorted(totals.items(), key=lambda x: -x[1])
        return [{"app": app, "total_sec": round(sec), "hours": round(sec/3600, 1)}
                for app, sec in sorted_apps[:top_n]]

    def get_most_used_app(self) -> str:
        apps = self.get_top_apps(1)
        return apps[0]["app"] if apps else ""

    # ── SCREEN CONTEXT ────────────────────────────────────────────────────────

    async def update_screen_context(self, screen_context: Any):
        if not screen_context:
            return
        app = getattr(screen_context, "active_app", "") or ""
        if app:
            async with self._lock:
                self._active_hours[datetime.now().hour] += 1
                self._screen_categories[app] += 1

    # ── ACTIVE HOURS ──────────────────────────────────────────────────────────

    def get_active_hours(self) -> Dict[int, int]:
        return dict(self._active_hours)

    def get_peak_hour(self) -> int:
        if not self._active_hours:
            return 9
        return max(self._active_hours, key=self._active_hours.get)

    def is_typical_work_hour(self, hour: int = None) -> bool:
        hour = hour or datetime.now().hour
        if not self._active_hours:
            return 8 <= hour <= 18
        avg    = sum(self._active_hours.values()) / len(self._active_hours)
        return self._active_hours.get(hour, 0) >= avg * 0.5

    # ── TYPING PATTERNS ───────────────────────────────────────────────────────

    async def log_typing_speed(self, chars_per_minute: float):
        async with self._lock:
            self._typing_speeds.append(chars_per_minute)
            if len(self._typing_speeds) > 500:
                self._typing_speeds = self._typing_speeds[-250:]

    def get_average_typing_speed(self) -> float:
        return sum(self._typing_speeds) / max(1, len(self._typing_speeds))

    def detect_stress_from_typing(self) -> str:
        if len(self._typing_speeds) < 5:
            return "unknown"
        recent  = self._typing_speeds[-5:]
        avg     = self.get_average_typing_speed()
        current = sum(recent) / len(recent)
        if current > avg * 1.3:
            return "high_stress"
        elif current < avg * 0.7:
            return "low_energy"
        return "normal"

    # ── DAILY PATTERNS ────────────────────────────────────────────────────────

    async def log_daily_pattern(self, event_type: str, data: Any = None):
        today = datetime.now().strftime("%Y-%m-%d")
        async with self._lock:
            self._daily_patterns[today].append({
                "type": event_type,
                "data": data,
                "time": datetime.now().strftime("%H:%M"),
            })
            if len(self._daily_patterns) > 90:   # keep 90 days
                oldest = min(self._daily_patterns.keys())
                del self._daily_patterns[oldest]
            self._save()

    def get_today_patterns(self) -> List[dict]:
        today = datetime.now().strftime("%Y-%m-%d")
        return self._daily_patterns.get(today, [])

    def predict_next_action(self) -> str:
        """Simple prediction: what does user usually do at this hour?"""
        hour = datetime.now().hour
        today_patterns = self.get_today_patterns()
        if not today_patterns:
            if 8 <= hour < 10:
                return "start_work_session"
            elif 12 <= hour < 13:
                return "lunch_break"
            elif 17 <= hour < 19:
                return "end_work_day"
        return "continue_current_task"

    # ── ROUTINE DETECTION ─────────────────────────────────────────────────────

    def get_routine_summary(self) -> str:
        top_apps  = self.get_top_apps(3)
        peak_hour = self.get_peak_hour()
        app_list  = ", ".join([a["app"] for a in top_apps]) if top_apps else "unknown"
        return (f"Peak work hour: {peak_hour}:00 | "
                f"Most used apps: {app_list} | "
                f"Typing stress: {self.detect_stress_from_typing()}")

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "kv": self._kv,
                "active_hours": dict(self._active_hours),
                "screen_categories": dict(self._screen_categories),
                "typing_speeds": self._typing_speeds[-100:],
                "daily_patterns": dict(self._daily_patterns),
            }
            with open(self._file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.debug(f"Behavioral save failed: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            self._kv                = data.get("kv", {})
            self._active_hours      = defaultdict(int, {int(k): v for k, v in data.get("active_hours", {}).items()})
            self._screen_categories = defaultdict(int, data.get("screen_categories", {}))
            self._typing_speeds     = data.get("typing_speeds", [])
            self._daily_patterns    = defaultdict(list, data.get("daily_patterns", {}))
        except Exception as e:
            logger.warning(f"Behavioral load failed: {e}")

    def get_stats(self) -> dict:
        return {
            "app_log_entries": len(self._app_usage),
            "tracked_hours": len(self._active_hours),
            "peak_hour": self.get_peak_hour(),
            "top_app": self.get_most_used_app(),
            "typing_stress": self.detect_stress_from_typing(),
        }

    def __repr__(self):
        return f"<BehavioralMemory apps={len(set(e.app_name for e in self._app_usage))}>"