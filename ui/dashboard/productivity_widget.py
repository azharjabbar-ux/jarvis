"""Productivity Widget — Focus score, task progress"""
"""JARVIS — Productivity Widget | ui/dashboard/productivity_widget.py
Standalone widget for JARVIS life dashboard.
"""
import asyncio, logging, time
from typing import Any, Dict, Optional
logger = logging.getLogger("JARVIS.ProductivityWidget")


class ProductivityWidgetWidget:
    """Widget rendering data for JARVIS dashboard."""

    def __init__(self, memory_manager=None, refresh_sec: int = 30):
        self.memory      = memory_manager
        self.refresh_sec = refresh_sec
        self._data: Dict[str, Any] = {}
        self._last_refresh = 0.0

    async def get_data(self, force: bool = False) -> Dict[str, Any]:
        now = time.time()
        if force or (now - self._last_refresh) >= self.refresh_sec:
            self._data = await self._fetch()
            self._last_refresh = now
        return self._data

    async def _fetch(self) -> Dict[str, Any]:
        """Override in subclass or use DashboardRenderer."""
        return {"status": "ok", "timestamp": time.time()}

    def render_html(self, data: Dict = None) -> str:
        data = data or self._data
        title = "Productivity Widget"
        return f"<div class='widget'><h3>{title}</h3><pre>{data}</pre></div>"

    def __repr__(self):
        return f"<ProductivityWidgetWidget>"