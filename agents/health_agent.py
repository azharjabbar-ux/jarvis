"""Health Agent — Posture, eye strain, water, break reminders"""
"""JARVIS — Health Agent | agents/health_agent.py
Monitors user wellness: breaks, posture, eye strain, water, activity, sleep.
"""
import asyncio, logging, time
from datetime import datetime
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.HealthAgent")


class HealthAgent(BaseAgent):
    name = "health"
    description = "Wellness monitoring — breaks, posture, hydration, activity"
    supported_actions = ["health_check", "take_break", "water_reminder",
                         "posture_check", "eye_break", "activity_summary", "sleep_advice"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._session_start   = time.time()
        self._last_break      = time.time()
        self._last_water      = time.time()
        self._last_stand      = time.time()
        self._water_count     = 0
        self._break_count     = 0

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "health_check":      self._check_wellness,
            "take_break":        self._log_break,
            "water_reminder":    self._water_check,
            "posture_check":     self._posture_check,
            "eye_break":         self._eye_break,
            "activity_summary":  self._activity_summary,
            "sleep_advice":      self._sleep_advice,
        }
        return await dispatch[action](payload)

    async def _check_wellness(self, payload: Dict) -> Dict:
        now          = time.time()
        session_min  = int((now - self._session_start) / 60)
        since_break  = int((now - self._last_break)    / 60)
        since_water  = int((now - self._last_water)    / 60)
        alerts = []
        score  = 100

        if since_break > 45:
            alerts.append(f"⚠️ No break in {since_break} minutes (recommended: every 45 min)")
            score -= 20
        if since_water > 60:
            alerts.append(f"💧 No water in {since_water} minutes (recommended: every hour)")
            score -= 15
        if session_min > 180:
            alerts.append(f"🕐 Working for {session_min} minutes — consider a longer break")
            score -= 10

        hour = datetime.now().hour
        if hour > 23 or hour < 6:
            alerts.append("🌙 Working very late — sleep is important for productivity")
            score -= 15

        score = max(0, score)
        status = "Excellent 💚" if score >= 85 else "Good 💛" if score >= 60 else "Needs attention 🔴"
        summary = (
            f"**Wellness Report**\n"
            f"Score: {score}/100 — {status}\n"
            f"Session time: {session_min} min | Breaks taken: {self._break_count} | Water: {self._water_count}x\n"
        )
        if alerts:
            summary += "\n**Alerts:**\n" + "\n".join(alerts)
        else:
            summary += "\n✅ All wellness metrics look good!"

        return self.ok(
            text=summary,
            data={"score": score, "alerts": alerts, "session_min": session_min},
        )

    async def _log_break(self, payload: Dict) -> Dict:
        self._last_break = time.time()
        self._break_count += 1
        duration = int(payload.get("duration", 5))
        tips = [
            "Stretch your neck and shoulders",
            "Walk around for a few minutes",
            "Look out a window at something distant",
            "Do 5 deep breaths",
            "Grab some water",
        ]
        import random
        tip = random.choice(tips)
        return self.ok(text=f"✅ Break logged! Tip: {tip}\nSetting {duration}-minute break timer.", data={"duration": duration})

    async def _water_check(self, payload: Dict) -> Dict:
        self._last_water  = time.time()
        self._water_count += 1
        daily_goal = 8
        pct = min(100, int(self._water_count / daily_goal * 100))
        return self.ok(
            text=f"💧 Water logged! ({self._water_count}/{daily_goal} glasses today — {pct}% of daily goal)",
            data={"count": self._water_count, "goal": daily_goal, "percent": pct},
        )

    async def _posture_check(self, payload: Dict) -> Dict:
        tips = [
            "Sit back in your chair with your lower back supported",
            "Keep your monitor at eye level — no neck strain",
            "Feet flat on the floor, knees at 90°",
            "Shoulders relaxed, not hunched up",
            "Keep elbows close to your body when typing",
        ]
        import random
        tip = random.choice(tips)
        return self.ok(text=f"🪑 Posture Check:\n{tip}\n\nTake a moment to adjust your position.", data={"tip": tip})

    async def _eye_break(self, payload: Dict) -> Dict:
        return self.ok(
            text="👁️ 20-20-20 Eye Break:\n"
                 "Look at something **20 feet away** for **20 seconds**.\n"
                 "Blink slowly 10 times to re-moisturize your eyes.\n"
                 "Then close your eyes for 10 seconds. Your eyes will thank you!"
        )

    async def _activity_summary(self, payload: Dict) -> Dict:
        session_min  = int((time.time() - self._session_start) / 60)
        hours        = session_min // 60
        mins         = session_min % 60
        score, msg   = (self._break_count >= 3, "on track" if self._break_count >= 3 else "need more breaks")
        return self.ok(
            text=f"📊 Activity Summary\n"
                 f"Active session: {hours}h {mins}m\n"
                 f"Breaks taken: {self._break_count} (goal: every 45 min)\n"
                 f"Water logged: {self._water_count}x\n"
                 f"Status: {msg}",
            data={"session_min": session_min, "breaks": self._break_count, "water": self._water_count},
        )

    async def _sleep_advice(self, payload: Dict) -> Dict:
        hour = datetime.now().hour
        if hour >= 22 or hour < 6:
            advice = "It's late — try to wind down. Avoid screens 30 min before bed. Aim for 7-9 hours of sleep."
        elif hour >= 19:
            advice = "Evening tip: Dim your lights, avoid caffeine, and prepare your tomorrow task list to reduce anxiety."
        else:
            advice = "Sleep Hygiene Tips:\n• Consistent sleep schedule\n• Cool, dark room (65-68°F)\n• No screens 1hr before bed\n• 7-9 hours is optimal"
        return self.ok(text=advice)

    async def check_user_wellness(self) -> Dict:
        """Called by proactive engine to check wellness status."""
        result = await self._check_wellness({})
        data   = result.get("data", {})
        score  = data.get("score", 100)
        alerts = data.get("alerts", [])
        if alerts:
            return {"alert": True, "alert_message": alerts[0], "score": score}
        return {"alert": False, "score": score}