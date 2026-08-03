"""Dashboard Renderer — Render life dashboard widgets"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — DASHBOARD RENDERER                               ║
║                output/dashboard_renderer.py                                  ║
║                                                                              ║
║  Renders the JARVIS life dashboard — productivity, health, finance,          ║
║  goals, mood, calendar widgets. Outputs HTML, terminal, or Qt widget data.  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.DashboardRenderer")


@dataclass
class WidgetData:
    """Data for a single dashboard widget."""
    widget_id: str
    title: str
    value: Any
    subtitle: str = ""
    trend: str = ""            # up | down | stable
    trend_value: str = ""
    color: str = "blue"        # blue | green | red | orange | purple | gray
    icon: str = ""
    progress: float = -1.0     # -1 = no progress bar, 0-1 = show bar
    items: List[str] = field(default_factory=list)
    chart_data: List[Dict] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DashboardState:
    """Full dashboard state."""
    widgets: Dict[str, WidgetData] = field(default_factory=dict)
    last_refresh: float = field(default_factory=time.time)
    user_name: str = ""
    greeting: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%A, %B %d %Y %H:%M"))

    def to_dict(self) -> dict:
        return {
            "widgets":      {k: vars(v) for k, v in self.widgets.items()},
            "last_refresh": self.last_refresh,
            "user_name":    self.user_name,
            "greeting":     self.greeting,
            "timestamp":    self.timestamp,
        }


class DashboardRenderer:
    """
    Builds and renders the JARVIS life dashboard.

    Widgets:
    - 📊 Productivity   — tasks done today, focus time, goal streak
    - 💓 Health         — wellness score, steps, water, breaks
    - 💰 Finance        — spending today, budget %, top expense category
    - 🎯 Goals          — active goals with progress bars
    - 😊 Mood           — emotion trend chart, current state
    - 📅 Calendar       — next 3 events
    - 🌤️ Weather        — current conditions
    - 📚 Learning       — daily goal progress, streak
    - 🖥️ System         — CPU, RAM, disk usage
    - 🔔 Notifications  — unread count

    Render targets: HTML file | Terminal (rich) | Qt widget dict
    """

    def __init__(self, memory_manager=None, refresh_interval: int = 30):
        self.memory           = memory_manager
        self.refresh_interval = refresh_interval
        self._state           = DashboardState()
        self._last_refresh    = 0.0
        self._stats = {"renders": 0, "refreshes": 0}

    # ── MAIN RENDER ───────────────────────────────────────────────────────────

    async def render(self, force_refresh: bool = False) -> DashboardState:
        """
        Build and return full dashboard state.
        Refreshes data if older than refresh_interval seconds.
        """
        now = time.time()
        if force_refresh or (now - self._last_refresh) >= self.refresh_interval:
            await self._refresh_all_widgets()
            self._last_refresh = now
            self._stats["refreshes"] += 1

        self._stats["renders"] += 1
        return self._state

    async def _refresh_all_widgets(self):
        """Refresh all widget data in parallel."""
        hour = datetime.now().hour
        self._state.greeting = (
            "Good morning" if 5 <= hour < 12 else
            "Good afternoon" if 12 <= hour < 17 else
            "Good evening"
        )
        if self.memory:
            try:
                self._state.user_name = await self.memory.get_user_name()
            except Exception:
                pass

        self._state.timestamp = datetime.now().strftime("%A, %B %d %Y %H:%M")

        # Refresh all widgets concurrently
        results = await asyncio.gather(
            self._build_productivity_widget(),
            self._build_health_widget(),
            self._build_finance_widget(),
            self._build_goals_widget(),
            self._build_mood_widget(),
            self._build_calendar_widget(),
            self._build_system_widget(),
            self._build_learning_widget(),
            return_exceptions=True,
        )

        widget_names = ["productivity", "health", "finance", "goals",
                        "mood", "calendar", "system", "learning"]
        for name, widget in zip(widget_names, results):
            if isinstance(widget, WidgetData):
                self._state.widgets[name] = widget
            elif isinstance(widget, Exception):
                logger.debug(f"Widget {name} error: {widget}")

    # ── WIDGET BUILDERS ───────────────────────────────────────────────────────

    async def _build_productivity_widget(self) -> WidgetData:
        tasks_done  = 0
        tasks_total = 0
        today_events = 0
        if self.memory:
            try:
                from memory.task_memory import TaskStatus
                all_tasks    = self.memory.task_memory.get_all_tasks()
                tasks_total  = len([t for t in all_tasks if t.status == TaskStatus.PENDING])
                today        = datetime.now().strftime("%Y-%m-%d")
                tasks_done   = sum(1 for t in all_tasks
                                   if t.completed_at and
                                   datetime.fromtimestamp(t.completed_at).strftime("%Y-%m-%d") == today)
                today_events = len(await self.memory.task_memory.get_today_events())
            except Exception:
                pass

        completion_rate = tasks_done / max(tasks_done + tasks_total, 1)
        return WidgetData(
            widget_id="productivity",
            title="Productivity",
            value=f"{tasks_done} tasks done",
            subtitle=f"{tasks_total} remaining · {today_events} meetings",
            trend="up" if tasks_done > 0 else "stable",
            trend_value=f"+{tasks_done}",
            color="green" if completion_rate >= 0.5 else "orange",
            icon="📊",
            progress=completion_rate,
            items=[f"✅ {tasks_done} completed today",
                   f"📋 {tasks_total} pending",
                   f"📅 {today_events} meetings"],
        )

    async def _build_health_widget(self) -> WidgetData:
        score     = 85
        water_cnt = 0
        breaks    = 0
        session_h = round((time.time() - __import__("time").time()) / 3600, 1) if False else 0

        try:
            import psutil
            session_h = 0   # Would come from health agent
        except Exception:
            pass

        color = "green" if score >= 80 else "orange" if score >= 60 else "red"
        return WidgetData(
            widget_id="health",
            title="Wellness",
            value=f"{score}/100",
            subtitle=f"Water: {water_cnt}/8 · Breaks: {breaks}",
            trend="stable",
            color=color,
            icon="💓",
            progress=score / 100,
            items=[f"💧 Water: {water_cnt}/8 glasses",
                   f"⏸️  Breaks: {breaks} taken",
                   f"🕐 Session: {session_h:.1f}h"],
            chart_data=[{"label": "Mon", "value": 78}, {"label": "Tue", "value": 82},
                        {"label": "Wed", "value": score}],
        )

    async def _build_finance_widget(self) -> WidgetData:
        spent_today  = 0.0
        monthly_pct  = 0.0
        top_category = "Unknown"
        currency     = "USD"
        if self.memory:
            try:
                from datetime import date
                today_str = date.today().isoformat()
                expenses  = getattr(self.memory, "_finance_expenses", [])
                spent_today = sum(e["amount"] for e in expenses if e.get("date") == today_str)
            except Exception:
                pass

        return WidgetData(
            widget_id="finance",
            title="Finance",
            value=f"${spent_today:.2f} today",
            subtitle=f"Budget: {monthly_pct:.0f}% used",
            color="green" if monthly_pct < 70 else "orange" if monthly_pct < 90 else "red",
            icon="💰",
            progress=monthly_pct / 100,
            items=[f"💵 Today: ${spent_today:.2f}",
                   f"📊 Monthly: {monthly_pct:.0f}% of budget",
                   f"🏷️  Top: {top_category}"],
        )

    async def _build_goals_widget(self) -> WidgetData:
        goals     = []
        goal_items = []
        if self.memory:
            try:
                profile  = self.memory.personality.get_profile()
                goals    = profile.goals[:4]
                goal_items = [f"🎯 {g}" for g in goals]
            except Exception:
                pass

        return WidgetData(
            widget_id="goals",
            title="Active Goals",
            value=f"{len(goals)} goals",
            subtitle="Keep pushing forward",
            color="purple",
            icon="🎯",
            items=goal_items or ["No goals set — add some in your profile!"],
        )

    async def _build_mood_widget(self) -> WidgetData:
        current_emotion = "neutral"
        trend           = "stable"
        if self.memory:
            try:
                current_emotion = self.memory.short_term.get_dominant_emotion()
                trend           = self.memory.short_term.get_emotion_trend()
            except Exception:
                pass

        emotion_colors = {
            "happy": "green", "excited": "green", "motivated": "green",
            "neutral": "blue", "curious": "blue",
            "sad": "red", "frustrated": "red", "angry": "red",
            "stressed": "orange", "tired": "orange", "anxious": "orange",
        }
        color = emotion_colors.get(current_emotion, "blue")
        emoji_map = {
            "happy": "😊", "excited": "🤩", "sad": "😔",
            "frustrated": "😤", "stressed": "😰", "tired": "😴",
            "neutral": "😐", "motivated": "💪", "curious": "🤔",
        }
        return WidgetData(
            widget_id="mood",
            title="Mood Tracker",
            value=f"{emoji_map.get(current_emotion, '😐')} {current_emotion.capitalize()}",
            subtitle=f"Trend: {trend}",
            trend={"improving": "up", "worsening": "down", "stable": "stable"}.get(trend, "stable"),
            color=color,
            icon="😊",
        )

    async def _build_calendar_widget(self) -> WidgetData:
        events = []
        event_items = []
        if self.memory:
            try:
                upcoming = await self.memory.task_memory.get_upcoming_events(minutes_ahead=480)
                for e in upcoming[:4]:
                    in_min = e.get("in_minutes", 0)
                    label  = f"in {in_min}m" if in_min < 60 else f"in {in_min//60}h"
                    event_items.append(f"📅 {e['title']} ({label})")
                events = upcoming
            except Exception:
                pass

        return WidgetData(
            widget_id="calendar",
            title="Upcoming",
            value=f"{len(events)} events",
            subtitle="Next 8 hours",
            color="blue",
            icon="📅",
            items=event_items or ["🗓️ No upcoming events"],
        )

    async def _build_system_widget(self) -> WidgetData:
        cpu_pct  = 0.0
        ram_pct  = 0.0
        disk_pct = 0.0
        try:
            import psutil
            cpu_pct  = psutil.cpu_percent(interval=0.1)
            ram_pct  = psutil.virtual_memory().percent
            disk_pct = psutil.disk_usage("/").percent
        except ImportError:
            pass

        color = "red" if cpu_pct > 90 or ram_pct > 90 else "green"
        return WidgetData(
            widget_id="system",
            title="System Health",
            value=f"CPU {cpu_pct:.0f}%",
            subtitle=f"RAM {ram_pct:.0f}% · Disk {disk_pct:.0f}%",
            color=color,
            icon="🖥️",
            progress=max(cpu_pct, ram_pct) / 100,
            items=[f"🔲 CPU: {cpu_pct:.1f}%",
                   f"🧠 RAM: {ram_pct:.1f}%",
                   f"💾 Disk: {disk_pct:.1f}%"],
        )

    async def _build_learning_widget(self) -> WidgetData:
        daily_goal_min = 30
        done_today     = 0
        streak         = 0
        progress       = done_today / daily_goal_min if daily_goal_min > 0 else 0.0

        return WidgetData(
            widget_id="learning",
            title="Learning",
            value=f"{done_today}/{daily_goal_min} min",
            subtitle=f"🔥 {streak} day streak",
            color="green" if progress >= 1.0 else "orange",
            icon="📚",
            progress=min(progress, 1.0),
            items=[f"⏱️ Today: {done_today} min",
                   f"🎯 Goal: {daily_goal_min} min",
                   f"🔥 Streak: {streak} days"],
        )

    # ── RENDER TO FORMATS ─────────────────────────────────────────────────────

    async def render_to_html(self, output_path: str = "data/outputs/dashboard.html") -> str:
        """Render dashboard as a static HTML file."""
        state   = await self.render()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        html    = self._build_html(state)
        with open(output_path, "w") as f:
            f.write(html)
        return output_path

    def _build_html(self, state: DashboardState) -> str:
        widgets_html = ""
        for wid, widget in state.widgets.items():
            items_html = ""
            for item in (widget.items or []):
                items_html += f"<li>{item}</li>"
            progress_html = ""
            if 0 <= widget.progress <= 1:
                pct = int(widget.progress * 100)
                progress_html = f'<div class="progress"><div class="bar" style="width:{pct}%"></div></div>'
            widgets_html += f"""
            <div class="widget {widget.color}">
                <div class="widget-header">
                    <span class="icon">{widget.icon}</span>
                    <span class="title">{widget.title}</span>
                </div>
                <div class="value">{widget.value}</div>
                <div class="subtitle">{widget.subtitle}</div>
                {progress_html}
                <ul class="items">{items_html}</ul>
            </div>"""

        return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>JARVIS Dashboard</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background:#0d1117; color:#c9d1d9; margin:0; padding:20px; }}
  h1   {{ color:#58a6ff; margin-bottom:5px; }}
  .timestamp {{ color:#8b949e; font-size:0.9em; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:16px; }}
  .widget {{ background:#161b22; border-radius:12px; padding:18px; border:1px solid #30363d; }}
  .widget.green  {{ border-left:4px solid #3fb950; }}
  .widget.blue   {{ border-left:4px solid #58a6ff; }}
  .widget.red    {{ border-left:4px solid #f85149; }}
  .widget.orange {{ border-left:4px solid #d29922; }}
  .widget.purple {{ border-left:4px solid #bc8cff; }}
  .widget-header {{ display:flex; align-items:center; gap:8px; margin-bottom:10px; }}
  .title {{ font-weight:600; font-size:0.9em; color:#8b949e; text-transform:uppercase; }}
  .value {{ font-size:1.6em; font-weight:700; margin-bottom:4px; }}
  .subtitle {{ color:#8b949e; font-size:0.85em; margin-bottom:10px; }}
  .progress {{ background:#21262d; border-radius:4px; height:6px; margin:8px 0; }}
  .bar {{ height:6px; border-radius:4px; background:#58a6ff; transition:width 0.3s; }}
  ul.items {{ list-style:none; margin:8px 0 0; padding:0; font-size:0.88em; }}
  ul.items li {{ padding:3px 0; color:#c9d1d9; }}
</style></head>
<body>
<h1>⚡ JARVIS Life Dashboard</h1>
<div class="timestamp">{state.greeting}, {state.user_name} · {state.timestamp}</div>
<div class="grid">{widgets_html}</div>
</body></html>"""

    async def render_to_terminal(self) -> str:
        """Render a compact terminal-friendly summary."""
        state = await self.render()
        lines = [f"\n{'='*55}", f"  ⚡ JARVIS Dashboard — {state.timestamp}", f"{'='*55}"]
        for wid, widget in state.widgets.items():
            lines.append(f"\n{widget.icon} {widget.title}: {widget.value}")
            if widget.subtitle:
                lines.append(f"   {widget.subtitle}")
        lines.append(f"\n{'='*55}")
        return "\n".join(lines)

    def get_stats(self) -> dict:
        return {**self._stats, "widgets": len(self._state.widgets),
                "last_refresh_ago": int(time.time() - self._last_refresh)}

    def __repr__(self):
        return f"<DashboardRenderer widgets={len(self._state.widgets)} renders={self._stats['renders']}>"