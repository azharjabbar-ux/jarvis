"""Multi Monitor — Multi-screen awareness and control"""
"""JARVIS — Multi Monitor | automation/multi_monitor.py
Multi-screen detection, window placement, layout management.
"""
import asyncio, logging, os, platform
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.MultiMonitor")
SYSTEM = platform.system()


@dataclass
class MonitorInfo:
    monitor_id: int
    x: int; y: int; width: int; height: int
    is_primary: bool = False
    name: str = ""
    dpi: float = 96.0
    refresh_rate: int = 60

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def right_edge(self) -> int:
        return self.x + self.width

    @property
    def bottom_edge(self) -> int:
        return self.y + self.height

    def contains(self, x: int, y: int) -> bool:
        return self.x <= x < self.right_edge and self.y <= y < self.bottom_edge

    def to_dict(self) -> dict:
        return {"id": self.monitor_id, "x": self.x, "y": self.y,
                "width": self.width, "height": self.height,
                "is_primary": self.is_primary, "name": self.name,
                "center": self.center, "dpi": self.dpi}


class MultiMonitorManager:
    """
    Multi-monitor detection and window placement manager.

    Features:
    - Detect all connected monitors with resolution/position
    - Move windows between monitors
    - Snap windows to quadrants/halves/corners
    - Get monitor containing mouse cursor
    - Virtual desktop switching (Windows/Linux)
    - DPI-aware coordinate conversion
    - Monitor layout diagram
    """

    def __init__(self):
        self._monitors: List[MonitorInfo] = []
        self._stats = {"moves": 0, "snaps": 0}

    async def initialize(self):
        await self.refresh_monitors()
        logger.info(f"MultiMonitor ready | {len(self._monitors)} monitor(s) detected")

    async def refresh_monitors(self):
        """Detect all connected monitors."""
        loop = asyncio.get_event_loop()
        self._monitors = await loop.run_in_executor(None, self._detect_monitors)

    def _detect_monitors(self) -> List[MonitorInfo]:
        monitors = []
        try:
            import screeninfo
            for i, m in enumerate(screeninfo.get_monitors()):
                monitors.append(MonitorInfo(
                    monitor_id=i, x=m.x, y=m.y,
                    width=m.width, height=m.height,
                    is_primary=getattr(m, "is_primary", i == 0),
                    name=m.name or f"Monitor {i+1}",
                ))
            return monitors
        except ImportError:
            pass
        # Fallback: PyAutoGUI
        try:
            import pyautogui
            w, h = pyautogui.size()
            return [MonitorInfo(0, 0, 0, w, h, is_primary=True, name="Primary")]
        except Exception:
            return [MonitorInfo(0, 0, 0, 1920, 1080, is_primary=True, name="Primary")]

    # ── MONITOR QUERIES ───────────────────────────────────────────────────────

    def get_all_monitors(self) -> List[MonitorInfo]:
        return self._monitors

    def get_primary(self) -> Optional[MonitorInfo]:
        return next((m for m in self._monitors if m.is_primary), None) or (self._monitors[0] if self._monitors else None)

    def get_monitor_at(self, x: int, y: int) -> Optional[MonitorInfo]:
        for m in self._monitors:
            if m.contains(x, y):
                return m
        return None

    async def get_cursor_monitor(self) -> Optional[MonitorInfo]:
        try:
            import pyautogui
            x, y = pyautogui.position()
            return self.get_monitor_at(x, y)
        except Exception:
            return self.get_primary()

    def get_monitor_by_id(self, monitor_id: int) -> Optional[MonitorInfo]:
        return next((m for m in self._monitors if m.monitor_id == monitor_id), None)

    # ── WINDOW PLACEMENT ──────────────────────────────────────────────────────

    async def move_window_to_monitor(self, window_title: str, target_monitor_id: int) -> bool:
        """Move a window to a specific monitor."""
        target = self.get_monitor_by_id(target_monitor_id)
        if not target:
            return False
        self._stats["moves"] += 1
        try:
            if SYSTEM == "Windows":
                return await self._win32_move_window(window_title, target)
            elif SYSTEM == "Darwin":
                return await self._mac_move_window(window_title, target)
            else:
                return await self._linux_move_window(window_title, target)
        except Exception as e:
            logger.error(f"Window move error: {e}")
            return False

    async def _win32_move_window(self, title: str, monitor: MonitorInfo) -> bool:
        try:
            import win32gui, win32con
            hwnd = win32gui.FindWindow(None, title)
            if not hwnd:
                # Partial match
                def find_partial(hw, ctx):
                    if title.lower() in win32gui.GetWindowText(hw).lower():
                        ctx.append(hw)
                found = []
                win32gui.EnumWindows(find_partial, found)
                hwnd = found[0] if found else None
            if not hwnd:
                return False
            rect = win32gui.GetWindowRect(hwnd)
            w    = rect[2] - rect[0]
            h    = rect[3] - rect[1]
            win32gui.MoveWindow(hwnd, monitor.x, monitor.y, w, h, True)
            return True
        except ImportError:
            return False

    async def _mac_move_window(self, title: str, monitor: MonitorInfo) -> bool:
        import subprocess
        script = f'''tell application "{title}"
            set bounds of front window to {{{monitor.x}, {monitor.y}, {monitor.x + monitor.width}, {monitor.y + monitor.height}}}
        end tell'''
        r = subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)
        return r.returncode == 0

    async def _linux_move_window(self, title: str, monitor: MonitorInfo) -> bool:
        import subprocess
        r = subprocess.run(["wmctrl", "-r", title, "-e", f"0,{monitor.x},{monitor.y},-1,-1"],
                           capture_output=True, timeout=5)
        return r.returncode == 0

    # ── WINDOW SNAPPING ───────────────────────────────────────────────────────

    async def snap_window(self, position: str, monitor_id: int = None) -> bool:
        """
        Snap active window to a position.
        position: left_half | right_half | top_half | bottom_half |
                  top_left | top_right | bottom_left | bottom_right | maximize | center
        """
        self._stats["snaps"] += 1
        monitor = self.get_monitor_by_id(monitor_id) if monitor_id else self.get_primary()
        if not monitor:
            return False

        try:
            if SYSTEM == "Windows":
                snap_keys = {
                    "left_half":    ("win", "left"),
                    "right_half":   ("win", "right"),
                    "top_half":     ("win", "up"),
                    "bottom_half":  ("win", "down"),
                    "maximize":     ("win", "up"),
                }
                keys = snap_keys.get(position)
                if keys:
                    import pyautogui
                    pyautogui.hotkey(*keys)
                    return True
            # Generic: calculate coords and move
            coords = self._calculate_snap_coords(position, monitor)
            if coords:
                x, y, w, h = coords
                return await self._move_active_window(x, y, w, h)
        except Exception as e:
            logger.error(f"Snap error: {e}")
        return False

    def _calculate_snap_coords(self, position: str, m: MonitorInfo) -> Optional[Tuple]:
        half_w, half_h = m.width // 2, m.height // 2
        positions = {
            "left_half":    (m.x, m.y, half_w, m.height),
            "right_half":   (m.x + half_w, m.y, half_w, m.height),
            "top_half":     (m.x, m.y, m.width, half_h),
            "bottom_half":  (m.x, m.y + half_h, m.width, half_h),
            "top_left":     (m.x, m.y, half_w, half_h),
            "top_right":    (m.x + half_w, m.y, half_w, half_h),
            "bottom_left":  (m.x, m.y + half_h, half_w, half_h),
            "bottom_right": (m.x + half_w, m.y + half_h, half_w, half_h),
            "maximize":     (m.x, m.y, m.width, m.height),
            "center":       (m.x + m.width//4, m.y + m.height//4, half_w, half_h),
        }
        return positions.get(position)

    async def _move_active_window(self, x: int, y: int, w: int, h: int) -> bool:
        try:
            if SYSTEM == "Windows":
                import win32gui, win32con
                hwnd = win32gui.GetForegroundWindow()
                win32gui.MoveWindow(hwnd, x, y, w, h, True)
                return True
            elif SYSTEM == "Darwin":
                import subprocess
                script = f'tell application "System Events" to set bounds of front window of (first application process whose frontmost is true) to {{{x}, {y}, {x+w}, {y+h}}}'
                subprocess.run(["osascript", "-e", script], capture_output=True, timeout=3)
                return True
            else:
                import subprocess
                subprocess.run(["wmctrl", "-r", ":ACTIVE:", "-e", f"0,{x},{y},{w},{h}"],
                               capture_output=True, timeout=3)
                return True
        except Exception:
            return False

    # ── VIRTUAL DESKTOPS ──────────────────────────────────────────────────────

    async def switch_virtual_desktop(self, desktop_index: int) -> bool:
        """Switch to a virtual desktop (Windows/Linux)."""
        try:
            if SYSTEM == "Windows":
                import pyautogui, time as t
                pyautogui.hotkey("win", "ctrl", str(desktop_index))
                return True
            else:
                import subprocess
                subprocess.run(["wmctrl", "-s", str(desktop_index)], capture_output=True)
                return True
        except Exception:
            return False

    async def create_virtual_desktop(self) -> bool:
        """Create a new virtual desktop (Windows)."""
        if SYSTEM == "Windows":
            try:
                import pyautogui
                pyautogui.hotkey("win", "ctrl", "d")
                return True
            except Exception:
                pass
        return False

    # ── LAYOUT DIAGRAM ────────────────────────────────────────────────────────

    def get_layout_text(self) -> str:
        """ASCII art of monitor layout."""
        if not self._monitors:
            return "No monitors detected"
        lines = ["Monitor Layout:"]
        for m in self._monitors:
            primary = " [PRIMARY]" if m.is_primary else ""
            lines.append(f"  Monitor {m.monitor_id}: {m.width}x{m.height} at ({m.x},{m.y}){primary}")
        return "\n".join(lines)

    def get_stats(self) -> dict:
        return {**self._stats, "monitors": len(self._monitors),
                "primary": self.get_primary().name if self.get_primary() else "none"}

    def __repr__(self):
        return f"<MultiMonitorManager monitors={len(self._monitors)}>"