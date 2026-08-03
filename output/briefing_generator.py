"""Briefing Generator — Daily/startup personalized briefings"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — BRIEFING GENERATOR                               ║
║                output/briefing_generator.py                                  ║
║                                                                              ║
║  Generates personalized daily, morning, and evening briefings combining      ║
║  calendar, weather, tasks, news, wellness, and motivational content.         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.BriefingGenerator")

MORNING_PROMPT = """Create a personalized morning briefing for JARVIS to speak aloud.
User: {user_name}
Date: {date}
Weather: {weather}
Calendar today: {calendar}
Pending tasks: {tasks}
Overdue items: {overdue}
User mood trend: {mood_trend}
User goals: {goals}

Generate a warm, motivating 3-4 sentence morning briefing. Natural speech, no bullet points.
Include: greeting, key calendar items, top priority, encouraging closing."""

EVENING_PROMPT = """Create an evening wrap-up briefing for JARVIS to speak.
User: {user_name}
Date: {date}
Completed today: {completed}
Remaining tasks: {remaining}
Tomorrow's calendar: {tomorrow_calendar}
Wellness score: {wellness}

Generate a warm 2-3 sentence evening summary. Natural speech.
Include: acknowledgment of work done, tomorrow preview, encouraging close."""

WEEKLY_PROMPT = """Generate a weekly summary briefing.
Week: {week}
Completed tasks: {completed_count}
Key achievements: {achievements}
Upcoming week highlights: {upcoming}
Learning progress: {learning}
Wellness trend: {wellness_trend}

Create an inspiring 4-5 sentence weekly recap. Celebrate wins, frame challenges positively."""

NEWS_PROMPT = """Summarize these news headlines into a 2-sentence briefing:
{headlines}
Keep it factual, neutral, concise."""


class BriefingGenerator:
    """
    Generates personalized JARVIS briefings.

    Briefing types:
    - Morning     — greeting + weather + calendar + top tasks + motivation
    - Evening     — daily summary + tomorrow preview + wellness
    - Weekly      — achievements + upcoming + learning + goal progress
    - News flash  — quick news update (2 sentences)
    - Task alert  — urgent task / deadline reminder
    - Custom      — user-requested briefing on any topic
    """

    def __init__(self, memory_manager=None, llm_router=None):
        self.memory = memory_manager
        self.llm    = llm_router
        self._last_morning  = 0.0
        self._last_evening  = 0.0
        self._last_weekly   = 0.0
        self._cached_weather: Dict[str, Any] = {}
        self._weather_cache_time = 0.0
        self._stats = {"briefings_generated": 0, "morning": 0, "evening": 0, "weekly": 0}

    # ── STARTUP BRIEFING ──────────────────────────────────────────────────────

    async def generate_startup_briefing(self) -> str:
        """Generate an appropriate briefing for JARVIS startup."""
        hour = datetime.now().hour
        if 5 <= hour < 12:
            return await self.generate_morning_briefing()
        elif 17 <= hour < 22:
            return await self.generate_evening_briefing()
        else:
            return await self.generate_quick_briefing()

    # ── MORNING BRIEFING ──────────────────────────────────────────────────────

    async def generate_morning_briefing(self) -> str:
        """Full morning briefing — weather, calendar, tasks, motivation."""
        self._stats["morning"] += 1
        self._stats["briefings_generated"] += 1
        self._last_morning = time.time()

        try:
            data = await asyncio.gather(
                self._get_user_info(),
                self._get_weather(),
                self._get_today_calendar(),
                self._get_pending_tasks(limit=3),
                self._get_overdue_tasks(),
                self._get_user_goals(),
                self._get_mood_trend(),
                return_exceptions=True,
            )

            user_info, weather, calendar, tasks, overdue, goals, mood_trend = data
            date_str  = datetime.now().strftime("%A, %B %d")
            user_name = user_info if isinstance(user_info, str) else ""

            # Build prompt
            prompt = MORNING_PROMPT.format(
                user_name=user_name or "there",
                date=date_str,
                weather=weather if isinstance(weather, str) else "weather unavailable",
                calendar=self._format_list(calendar if isinstance(calendar, list) else []),
                tasks=self._format_list(tasks if isinstance(tasks, list) else []),
                overdue=self._format_list(overdue if isinstance(overdue, list) else []),
                goals=self._format_list(goals if isinstance(goals, list) else []),
                mood_trend=mood_trend if isinstance(mood_trend, str) else "neutral",
            )

            briefing = await self._llm_generate(prompt, max_tokens=200)
            if not briefing:
                briefing = self._fallback_morning(user_name, date_str, calendar, tasks)

            logger.info("Morning briefing generated")
            return briefing

        except Exception as e:
            logger.error(f"Morning briefing error: {e}")
            return self._fallback_morning("", datetime.now().strftime("%A, %B %d"), [], [])

    # ── EVENING BRIEFING ──────────────────────────────────────────────────────

    async def generate_evening_briefing(self) -> str:
        """Evening wrap-up — what was done, what's tomorrow, wellness."""
        self._stats["evening"] += 1
        self._stats["briefings_generated"] += 1
        self._last_evening = time.time()

        try:
            user_info, completed, remaining, tomorrow, wellness = await asyncio.gather(
                self._get_user_info(),
                self._get_completed_today(),
                self._get_pending_tasks(limit=3),
                self._get_tomorrow_calendar(),
                self._get_wellness_score(),
                return_exceptions=True,
            )

            prompt = EVENING_PROMPT.format(
                user_name=user_info if isinstance(user_info, str) else "there",
                date=datetime.now().strftime("%A, %B %d"),
                completed=self._format_list(completed if isinstance(completed, list) else []),
                remaining=self._format_list(remaining if isinstance(remaining, list) else []),
                tomorrow_calendar=self._format_list(tomorrow if isinstance(tomorrow, list) else []),
                wellness=f"{wellness}/100" if isinstance(wellness, (int, float)) else "good",
            )

            briefing = await self._llm_generate(prompt, max_tokens=150)
            if not briefing:
                briefing = "You've had a productive day. Rest well and I'll have your briefing ready tomorrow morning."
            return briefing

        except Exception as e:
            logger.error(f"Evening briefing error: {e}")
            return "Great work today. Get some rest and I'll see you tomorrow."

    # ── WEEKLY BRIEFING ───────────────────────────────────────────────────────

    async def generate_weekly_briefing(self) -> str:
        """Weekly summary and upcoming week preview."""
        self._stats["weekly"] += 1
        self._stats["briefings_generated"] += 1
        self._last_weekly = time.time()

        week_str = f"Week of {datetime.now().strftime('%B %d, %Y')}"
        try:
            completed_count = await self._get_completed_count_this_week()
            achievements    = await self._get_weekly_achievements()
            upcoming        = await self._get_upcoming_week_highlights()
            wellness_trend  = await self._get_wellness_trend()
            learning        = await self._get_learning_progress()

            prompt = WEEKLY_PROMPT.format(
                week=week_str,
                completed_count=completed_count,
                achievements=self._format_list(achievements),
                upcoming=self._format_list(upcoming),
                learning=learning or "No specific learning tracked",
                wellness_trend=wellness_trend or "stable",
            )
            briefing = await self._llm_generate(prompt, max_tokens=250)
            return briefing or f"Week of {week_str} — keep building momentum!"

        except Exception as e:
            logger.error(f"Weekly briefing error: {e}")
            return "Great week! Let's keep the momentum going into next week."

    # ── QUICK & CUSTOM BRIEFINGS ──────────────────────────────────────────────

    async def generate_quick_briefing(self) -> str:
        """Short status update — time, tasks, and one motivational line."""
        hour    = datetime.now().hour
        greeting = (
            "Good morning" if 5 <= hour < 12 else
            "Good afternoon" if 12 <= hour < 17 else
            "Good evening" if 17 <= hour < 22 else
            "Working late"
        )
        tasks = await self._get_pending_tasks(limit=2)
        task_str = f"You have {len(tasks)} pending tasks." if tasks else "Your task list is clear."
        user_name = await self._get_user_info()
        name_part = f", {user_name}" if user_name else ""
        return f"{greeting}{name_part}! {task_str} What would you like to work on?"

    async def generate_news_briefing(self, topic: str = "general") -> str:
        """Quick 2-sentence news update."""
        self._stats["briefings_generated"] += 1
        headlines = await self._fetch_news_headlines(topic)
        if not headlines:
            return f"I couldn't find recent news on {topic}. Want me to try a web search?"
        prompt = NEWS_PROMPT.format(headlines="\n".join(headlines[:5]))
        return await self._llm_generate(prompt, max_tokens=100) or f"Here are the latest headlines on {topic}."

    async def generate_task_alert(self, task_title: str, due_in_min: int) -> str:
        """Generate an urgent task reminder."""
        if due_in_min <= 0:
            return f"⚠️ Your task '{task_title}' is overdue!"
        elif due_in_min < 15:
            return f"⏰ Heads up — '{task_title}' is due in {due_in_min} minutes!"
        else:
            return f"📌 Reminder: '{task_title}' is due in {due_in_min} minutes."

    async def generate_custom(self, topic: str, context: str = "") -> str:
        """Generate a briefing on any custom topic."""
        self._stats["briefings_generated"] += 1
        prompt = f"Generate a concise JARVIS briefing about: {topic}\nContext: {context}\nKeep it to 2-3 sentences, conversational."
        return await self._llm_generate(prompt, max_tokens=150) or f"Here's a summary on {topic}."

    # ── DATA FETCHERS ─────────────────────────────────────────────────────────

    async def _get_user_info(self) -> str:
        if self.memory:
            try:
                return await self.memory.get_user_name()
            except Exception:
                pass
        return ""

    async def _get_weather(self) -> str:
        """Fetch weather data or return cached."""
        if time.time() - self._weather_cache_time < 1800 and self._cached_weather:
            return self._cached_weather.get("summary", "")
        try:
            weather_key = os.getenv("OPENWEATHER_API_KEY", "")
            if not weather_key:
                return "weather data unavailable (add OPENWEATHER_API_KEY)"
            import httpx
            location = os.getenv("WEATHER_LOCATION", "auto")
            if location == "auto":
                # Use IP-based location
                async with httpx.AsyncClient(timeout=5) as client:
                    loc_r = await client.get("http://ip-api.com/json")
                    loc   = loc_r.json()
                    lat, lon = loc.get("lat", 0), loc.get("lon", 0)
            else:
                lat, lon = 0, 0

            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    "https://api.openweathermap.org/data/2.5/weather",
                    params={"lat": lat, "lon": lon, "appid": weather_key, "units": "imperial"},
                )
                data = r.json()
            temp  = int(data.get("main", {}).get("temp", 0))
            desc  = data.get("weather", [{}])[0].get("description", "")
            city  = data.get("name", "")
            summary = f"{temp}°F, {desc} in {city}"
            self._cached_weather = {"summary": summary}
            self._weather_cache_time = time.time()
            return summary
        except Exception as e:
            logger.debug(f"Weather fetch error: {e}")
            return "weather unavailable"

    async def _get_today_calendar(self) -> List[str]:
        if self.memory:
            try:
                events = await self.memory.task_memory.get_today_events()
                return [f"{e.title} at {e.time}" for e in events[:5]]
            except Exception:
                pass
        return []

    async def _get_tomorrow_calendar(self) -> List[str]:
        if self.memory:
            try:
                tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
                events   = [e for e in self.memory.task_memory._events.values() if e.date == tomorrow]
                return [f"{e.title} at {e.time}" for e in sorted(events, key=lambda x: x.time)[:5]]
            except Exception:
                pass
        return []

    async def _get_pending_tasks(self, limit: int = 5) -> List[str]:
        if self.memory:
            try:
                from memory.task_memory import TaskStatus
                tasks = self.memory.task_memory.get_all_tasks(status=TaskStatus.PENDING)
                return [t.title for t in tasks[:limit]]
            except Exception:
                pass
        return []

    async def _get_overdue_tasks(self) -> List[str]:
        if self.memory:
            try:
                overdue = self.memory.task_memory.get_overdue_tasks()
                return [t.title for t in overdue[:3]]
            except Exception:
                pass
        return []

    async def _get_completed_today(self) -> List[str]:
        if self.memory:
            try:
                today = datetime.now().strftime("%Y-%m-%d")
                from memory.task_memory import TaskStatus
                tasks = self.memory.task_memory.get_all_tasks(status=TaskStatus.DONE)
                today_done = [
                    t for t in tasks
                    if t.completed_at and datetime.fromtimestamp(t.completed_at).strftime("%Y-%m-%d") == today
                ]
                return [t.title for t in today_done[:5]]
            except Exception:
                pass
        return []

    async def _get_user_goals(self) -> List[str]:
        if self.memory:
            try:
                profile = self.memory.personality.get_profile()
                return profile.goals[:3]
            except Exception:
                pass
        return []

    async def _get_mood_trend(self) -> str:
        if self.memory:
            try:
                return self.memory.short_term.get_emotion_trend()
            except Exception:
                pass
        return "stable"

    async def _get_wellness_score(self) -> int:
        return 80   # Placeholder — real implementation reads from health agent

    async def _get_wellness_trend(self) -> str:
        return "stable"

    async def _get_learning_progress(self) -> str:
        return ""

    async def _get_completed_count_this_week(self) -> int:
        if self.memory:
            try:
                week_ago = time.time() - 7 * 86400
                from memory.task_memory import TaskStatus
                tasks    = self.memory.task_memory.get_all_tasks(status=TaskStatus.DONE)
                return sum(1 for t in tasks if (t.completed_at or 0) >= week_ago)
            except Exception:
                pass
        return 0

    async def _get_weekly_achievements(self) -> List[str]:
        return []

    async def _get_upcoming_week_highlights(self) -> List[str]:
        if self.memory:
            try:
                events = await self.memory.task_memory.get_upcoming_events(days_ahead=7)
                return [f"{e['title']} on {e['date']}" for e in events[:5]]
            except Exception:
                pass
        return []

    async def _fetch_news_headlines(self, topic: str) -> List[str]:
        try:
            import httpx
            api_key = os.getenv("NEWS_API_KEY", "")
            if not api_key:
                return []
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    "https://newsapi.org/v2/top-headlines",
                    params={"q": topic, "apiKey": api_key, "pageSize": 5, "language": "en"},
                )
                articles = r.json().get("articles", [])
                return [a.get("title", "") for a in articles if a.get("title")]
        except Exception:
            return []

    # ── LLM & HELPERS ─────────────────────────────────────────────────────────

    async def _llm_generate(self, prompt: str, max_tokens: int = 200) -> str:
        if not self.llm:
            return ""
        try:
            system = ("You are JARVIS, a warm and helpful AI companion. "
                      "Generate natural, conversational speech text — not bullet points. "
                      "Be concise, friendly, and encouraging.")
            return await self.llm.complete(prompt, system=system, max_tokens=max_tokens)
        except Exception as e:
            logger.warning(f"LLM briefing generation failed: {e}")
            return ""

    def _fallback_morning(self, name: str, date: str, calendar: List, tasks: List) -> str:
        name_part  = f"{name}! " if name else ""
        cal_part   = f"You have {len(calendar)} event(s) today." if calendar else ""
        task_part  = f"Your top task: {tasks[0]}." if tasks else "Your task list is clear."
        return f"Good morning {name_part}It's {date}. {cal_part} {task_part} Let's make it a great day!"

    def _format_list(self, items: List) -> str:
        if not items:
            return "none"
        return "; ".join(str(i) for i in items[:5])

    def get_stats(self) -> dict:
        return {**self._stats,
                "last_morning": datetime.fromtimestamp(self._last_morning).strftime("%H:%M") if self._last_morning else "never",
                "last_evening": datetime.fromtimestamp(self._last_evening).strftime("%H:%M") if self._last_evening else "never"}

    def __repr__(self):
        return f"<BriefingGenerator briefings={self._stats['briefings_generated']}>"