"""PC Controller — PyAutoGUI mouse/keyboard/window control"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — PC CONTROLLER                                    ║
║                automation/pc_controller.py                                   ║
║                                                                              ║
║  Core PyAutoGUI wrapper — mouse, keyboard, window control, hotkeys.          ║
║  Foundation layer used by all other automation modules.                      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.PCController")
SYSTEM = platform.system()


class PCController:
    """
    Low-level PC input controller.

    Wraps PyAutoGUI with async execution, safety checks, and
    coordinate validation. Used by all higher-level automation modules.

    Features:
    - Mouse: move, click, drag, scroll, multi-button
    - Keyboard: type, press, hotkey, hold
    - Window: focus, resize, minimize, maximize, close
    - Screen: resolution, active window, pixel color
    - Safety: failsafe corner, coordinate bounds checking
    - Delay injection: human-like timing
    """

    def __init__(
        self,
        action_delay: float = 0.1,
        type_interval: float = 0.03,
        failsafe: bool = True,
        human_like: bool = True,
    ):
        self.action_delay  = action_delay
        self.type_interval = type_interval
        self.failsafe      = failsafe
        self.human_like    = human_like
        self._paused       = False
        self._stats = {"mouse_clicks": 0, "key_presses": 0, "hotkeys": 0, "types": 0}
        self._initialized  = False

    async def initialize(self):
        """Initialize PyAutoGUI with safety settings."""
        try:
            import pyautogui
            pyautogui.FAILSAFE   = self.failsafe
            pyautogui.PAUSE      = self.action_delay
            self._pyautogui      = pyautogui
            self._screen_width, self._screen_height = pyautogui.size()
            self._initialized    = True
            logger.info(f"PCController ready | screen={self._screen_width}x{self._screen_height} failsafe={self.failsafe}")
        except ImportError:
            logger.warning("pyautogui not installed — PC control limited")
            self._pyautogui = None
            self._screen_width, self._screen_height = 1920, 1080

    # ── MOUSE ─────────────────────────────────────────────────────────────────

    async def move(self, x: int, y: int, duration: float = 0.2):
        """Move mouse to coordinates."""
        await self._run(lambda: self._pyautogui.moveTo(
            x, y, duration=duration if self.human_like else 0
        ))

    async def click(
        self,
        x: int = None,
        y: int = None,
        button: str = "left",
        clicks: int = 1,
        interval: float = 0.1,
    ):
        """Click at position (or current position if None)."""
        self._stats["mouse_clicks"] += 1
        if x is not None and y is not None:
            if not self._in_bounds(x, y):
                logger.warning(f"Click coordinates out of bounds: ({x}, {y})")
                return
            await self._run(lambda: self._pyautogui.click(
                x, y, button=button, clicks=clicks, interval=interval
            ))
        else:
            await self._run(lambda: self._pyautogui.click(
                button=button, clicks=clicks, interval=interval
            ))

    async def double_click(self, x: int = None, y: int = None):
        await self.click(x, y, clicks=2, interval=0.1)

    async def right_click(self, x: int = None, y: int = None):
        await self.click(x, y, button="right")

    async def drag(
        self,
        start_x: int, start_y: int,
        end_x: int, end_y: int,
        duration: float = 0.5,
        button: str = "left",
    ):
        """Drag from start to end position."""
        await self._run(lambda: self._pyautogui.drag(
            end_x - start_x, end_y - start_y,
            startX=start_x, startY=start_y,
            duration=duration, button=button,
        ))

    async def scroll(self, clicks: int, x: int = None, y: int = None):
        """Scroll up (positive) or down (negative)."""
        if x and y:
            await self._run(lambda: self._pyautogui.scroll(clicks, x, y))
        else:
            await self._run(lambda: self._pyautogui.scroll(clicks))

    async def get_position(self) -> Tuple[int, int]:
        """Get current mouse position."""
        if self._pyautogui:
            return self._pyautogui.position()
        return (0, 0)

    # ── KEYBOARD ──────────────────────────────────────────────────────────────

    async def type_text(self, text: str, interval: float = None):
        """Type text character by character."""
        self._stats["types"] += 1
        interval = interval or (self.type_interval if self.human_like else 0.01)
        await self._run(lambda: self._pyautogui.typewrite(text, interval=interval))

    async def press(self, key: str):
        """Press a single key."""
        self._stats["key_presses"] += 1
        await self._run(lambda: self._pyautogui.press(key))

    async def press_keys(self, keys: List[str], interval: float = 0.05):
        """Press multiple keys in sequence."""
        for key in keys:
            await self.press(key)
            await asyncio.sleep(interval)

    async def hotkey(self, *keys: str):
        """Press a keyboard shortcut (e.g., 'ctrl', 'c')."""
        self._stats["hotkeys"] += 1
        await self._run(lambda: self._pyautogui.hotkey(*keys))

    async def hold_key(self, key: str, duration: float = 1.0):
        """Hold a key for a duration."""
        if self._pyautogui:
            from pynput.keyboard import Key, Controller
            kb = Controller()
            kb.press(key)
            await asyncio.sleep(duration)
            kb.release(key)

    async def key_down(self, key: str):
        await self._run(lambda: self._pyautogui.keyDown(key))

    async def key_up(self, key: str):
        await self._run(lambda: self._pyautogui.keyUp(key))

    # ── WINDOW MANAGEMENT ─────────────────────────────────────────────────────

    async def get_active_window(self) -> Optional[str]:
        """Get title of the currently active window."""
        try:
            if SYSTEM == "Windows":
                import win32gui
                return win32gui.GetWindowText(win32gui.GetForegroundWindow())
            elif SYSTEM == "Darwin":
                import subprocess
                r = subprocess.run(
                    ["osascript", "-e", 'tell application "System Events" to get name of front window of (first application process whose frontmost is true)'],
                    capture_output=True, text=True, timeout=2,
                )
                return r.stdout.strip()
            else:
                import subprocess
                r = subprocess.run(["xdotool", "getactivewindow", "getwindowname"],
                                   capture_output=True, text=True, timeout=2)
                return r.stdout.strip()
        except Exception:
            return None

    async def focus_window(self, title: str) -> bool:
        """Bring a window to focus by title."""
        try:
            if SYSTEM == "Windows":
                import win32gui
                def find_and_focus(hwnd, ctx):
                    if title.lower() in win32gui.GetWindowText(hwnd).lower():
                        win32gui.SetForegroundWindow(hwnd)
                        ctx.append(hwnd)
                found = []
                win32gui.EnumWindows(find_and_focus, found)
                return len(found) > 0
            elif SYSTEM == "Darwin":
                import subprocess
                subprocess.run(
                    ["osascript", "-e", f'tell application "{title}" to activate'],
                    capture_output=True, timeout=3,
                )
                return True
            else:
                import subprocess
                subprocess.run(["wmctrl", "-a", title], capture_output=True, timeout=3)
                return True
        except Exception as e:
            logger.debug(f"Focus window failed: {e}")
            return False

    async def minimize_window(self):
        await self.hotkey("win", "down") if SYSTEM == "Windows" else await self.hotkey("super", "down")

    async def maximize_window(self):
        await self.hotkey("win", "up") if SYSTEM == "Windows" else await self.hotkey("super", "up")

    async def close_window(self):
        await self.hotkey("alt", "f4") if SYSTEM == "Windows" else await self.hotkey("cmd", "w") if SYSTEM == "Darwin" else await self.hotkey("alt", "f4")

    async def switch_window(self):
        await self.hotkey("alt", "tab")

    # ── SCREEN ────────────────────────────────────────────────────────────────

    async def get_screen_size(self) -> Tuple[int, int]:
        return (self._screen_width, self._screen_height)

    async def get_pixel_color(self, x: int, y: int) -> Tuple[int, int, int]:
        """Get RGB color of pixel at coordinates."""
        if self._pyautogui:
            px = self._pyautogui.pixel(x, y)
            return px
        return (0, 0, 0)

    async def locate_on_screen(self, image_path: str, confidence: float = 0.9) -> Optional[Tuple]:
        """Find image on screen. Returns center coordinates or None."""
        try:
            if self._pyautogui:
                loc = self._pyautogui.locateOnScreen(image_path, confidence=confidence)
                if loc:
                    return self._pyautogui.center(loc)
        except Exception as e:
            logger.debug(f"Locate on screen error: {e}")
        return None

    # ── FLOW CONTROL ──────────────────────────────────────────────────────────

    def pause(self):
        self._paused = True
        if self._pyautogui:
            self._pyautogui.PAUSE = 99999
        logger.info("PCController paused")

    def resume(self):
        self._paused = False
        if self._pyautogui:
            self._pyautogui.PAUSE = self.action_delay
        logger.info("PCController resumed")

    async def wait(self, seconds: float):
        await asyncio.sleep(seconds)

    async def wait_for_image(self, image_path: str, timeout: float = 10.0, interval: float = 0.5) -> bool:
        """Wait until an image appears on screen."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            loc = await self.locate_on_screen(image_path)
            if loc:
                return True
            await asyncio.sleep(interval)
        return False

    # ── INTERNAL ──────────────────────────────────────────────────────────────

    async def _run(self, fn):
        """Run a pyautogui call in thread executor to avoid blocking."""
        if self._paused:
            logger.debug("PCController is paused — skipping action")
            return
        if not self._pyautogui:
            logger.warning("PyAutoGUI not available")
            return
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, fn)

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x <= self._screen_width and 0 <= y <= self._screen_height

    def get_stats(self) -> dict:
        return {**self._stats, "screen": f"{self._screen_width}x{self._screen_height}",
                "failsafe": self.failsafe, "paused": self._paused}

    def __repr__(self):
        return f"<PCController screen={self._screen_width}x{self._screen_height} clicks={self._stats['mouse_clicks']}>"