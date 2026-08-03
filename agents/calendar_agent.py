"""Calendar Agent — Smart scheduling, conflict detection, reminders"""
"""JARVIS — Calendar Agent | agents/calendar_agent.py
Smart scheduling, event management, reminders, conflict detection, planning.
"""
import asyncio, logging, os
from datetime import datetime, timedelta
from typing import Any, Dict, List
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.CalendarAgent")

PLAN_PROMPT = """Create a detailed {type} plan for the user.
Goal: {goal}
Available time: {time_available}
Current date/time: {now}
User preferences: {preferences}

Include: time blocks, breaks, priorities, realistic estimates."""


class CalendarAgent(BaseAgent):
    name = "calendar"
    description = "Schedule events, set reminders, plan days, detect conflicts"
    supported_actions = ["calendar_view", "calendar_add", "calendar_remind",
                         "calendar_cancel", "plan_session", "calendar_free_slots",
                         "calendar_today", "plan_week"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._google_creds = None
        self._events: List[Dict] = []   # In-memory fallback store

    async def initialize(self):
        await super().initialize()
        await self._try_connect_google()

    async def _try_connect_google(self):
        try:
            from google.oauth2.credentials import Credentials
            from googleapiclient.discovery import build
            creds_file = os.getenv("GOOGLE_CREDENTIALS_FILE", "data/google_creds.json")
            if os.path.exists(creds_file):
                self._google_creds = Credentials.from_authorized_user_file(creds_file)
                logger.info("Google Calendar connected ✅")
        except Exception:
            logger.info("Google Calendar not connected — using local store")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "calendar_view":     self._view_events,
            "calendar_add":      self._add_event,
            "calendar_remind":   self._set_reminder,
            "calendar_cancel":   self._cancel_event,
            "plan_session":      self._plan_session,
            "calendar_free_slots": self._get_free_slots,
            "calendar_today":    self._today_summary,
            "plan_week":         self._plan_week,
        }
        handler = dispatch.get(action)
        if not handler:
            raise NotImplementedError(action)   # base_agent turns this into a clean "not supported" reply
        return await handler(payload)

    async def _view_events(self, payload: Dict) -> Dict:
        date_str = payload.get("date", "today")
        if self._google_creds:
            return await self._google_get_events(date_str)
        today = datetime.now()
        relevant = [e for e in self._events if e.get("date", "") == today.strftime("%Y-%m-%d")]
        if relevant:
            lines = [f"📅 {e['title']} at {e.get('time','TBD')}" for e in relevant]
            return self.ok(text="Today's events:\n" + "\n".join(lines), data={"events": relevant})
        return self.ok(text="No events scheduled today.", data={"events": []})

    async def _add_event(self, payload: Dict) -> Dict:
        title  = payload.get("title", payload.get("query", "New Event"))
        date   = payload.get("date", payload.get("tomorrow", datetime.now().strftime("%Y-%m-%d")))
        time_  = payload.get("time", "09:00")
        dur    = int(payload.get("duration", 60))
        notes  = payload.get("notes", "")
        event  = {"id": str(len(self._events)+1), "title": title, "date": date,
                  "time": time_, "duration_min": dur, "notes": notes}
        self._events.append(event)
        if self.memory:
            await self.memory.task_memory.add_event(event)
        conflicts = self._check_conflicts(event)
        msg = f"✅ Added: '{title}' on {date} at {time_} ({dur} min)"
        if conflicts:
            msg += f"\n⚠️ Conflict detected with: {', '.join([c['title'] for c in conflicts])}"
        return self.ok(text=msg, data={"event": event, "conflicts": conflicts})

    async def _set_reminder(self, payload: Dict) -> Dict:
        message     = payload.get("message", payload.get("query", "Reminder"))
        remind_time = payload.get("time", payload.get("relative_time", "in 15 minutes"))
        reminder    = {"id": str(len(self._events)+1), "title": f"⏰ {message}",
                       "remind_at": remind_time, "type": "reminder"}
        self._events.append(reminder)
        if self.memory:
            await self.memory.task_memory.add_event(reminder)
        return self.ok(text=f"✅ Reminder set: '{message}' at {remind_time}", data={"reminder": reminder})

    async def _cancel_event(self, payload: Dict) -> Dict:
        title = payload.get("title", payload.get("query", ""))
        before = len(self._events)
        self._events = [e for e in self._events if title.lower() not in e.get("title","").lower()]
        removed = before - len(self._events)
        if removed:
            return self.ok(text=f"✅ Cancelled {removed} event(s) matching '{title}'")
        return self.fail(f"No events found matching: {title}")

    async def _plan_session(self, payload: Dict) -> Dict:
        goal       = payload.get("query", payload.get("goal", "work session"))
        duration   = payload.get("duration", "2 hours")
        type_      = payload.get("type", "study")
        prefs      = payload.get("preferences", "include 10-min breaks every 45 minutes")
        now        = datetime.now().strftime("%A, %B %d %Y %H:%M")
        prompt     = PLAN_PROMPT.format(type=type_, goal=goal, time_available=duration,
                                        now=now, preferences=prefs)
        plan       = await self.llm_complete(prompt, max_tokens=800)
        return self.ok(text=plan, data={"goal": goal, "duration": duration})

    async def _get_free_slots(self, payload: Dict) -> Dict:
        date   = payload.get("date", "today")
        dur    = int(payload.get("duration", 60))
        hours  = range(8, 20)
        busy   = [(e.get("time",""), e.get("duration_min", 60)) for e in self._events]
        slots  = [f"{h:02d}:00" for h in hours]
        free   = [s for s in slots if s not in [b[0] for b in busy]][:5]
        formatted = "\n".join([f"🟢 {s} — {dur} min available" for s in free])
        return self.ok(text=f"Free {dur}-minute slots on {date}:\n{formatted}", data={"slots": free})

    async def _today_summary(self, payload: Dict) -> Dict:
        return await self._view_events({"date": "today"})

    async def _plan_week(self, payload: Dict) -> Dict:
        goals = payload.get("goals", payload.get("query", "work, exercise, learning"))
        prompt = f"Create a balanced weekly schedule for: {goals}. Include work blocks, exercise, learning, meals, and rest."
        plan   = await self.llm_complete(prompt, max_tokens=1000)
        return self.ok(text=plan, data={"goals": goals})

    def _check_conflicts(self, new_event: Dict) -> List[Dict]:
        conflicts = []
        for e in self._events[:-1]:
            if e.get("date") == new_event.get("date") and e.get("time") == new_event.get("time"):
                conflicts.append(e)
        return conflicts

    async def _google_get_events(self, date_str: str) -> Dict:
        try:
            from googleapiclient.discovery import build
            service = build("calendar", "v3", credentials=self._google_creds)
            now = datetime.utcnow().isoformat() + "Z"
            result = service.events().list(calendarId="primary", timeMin=now,
                maxResults=10, singleEvents=True, orderBy="startTime").execute()
            events = result.get("items", [])
            lines = [f"📅 {e['summary']} — {e['start'].get('dateTime','')}" for e in events]
            return self.ok(text="Upcoming events:\n" + "\n".join(lines), data={"events": events})
        except Exception as e:
            return self.fail(f"Google Calendar error: {e}")

    async def get_upcoming_events(self, minutes_ahead: int = 15) -> List[Dict]:
        now = datetime.now()
        target = now + timedelta(minutes=minutes_ahead)
        upcoming = []
        for e in self._events:
            try:
                event_dt = datetime.strptime(f"{e['date']} {e.get('time','00:00')}", "%Y-%m-%d %H:%M")
                if now <= event_dt <= target:
                    upcoming.append({**e, "start_time": event_dt.timestamp()})
            except Exception:
                pass
        return upcoming