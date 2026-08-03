"""Screen Reader — OCR, UI element detection, screen context"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — SCREEN READER                                    ║
║                perception/screen_reader.py                                   ║
║                                                                              ║
║  Full screen understanding — captures, reads OCR, detects UI elements,      ║
║  identifies active apps, extracts visible text and interactive elements.    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.ScreenReader")

SYSTEM = platform.system()


@dataclass
class ScreenContext:
    active_app: str = ""
    window_title: str = ""
    visible_text: str = ""
    detected_elements: List[str] = field(default_factory=list)
    url: str = ""
    screenshot_path: str = ""
    timestamp: float = field(default_factory=time.time)
    resolution: Tuple[int, int] = (1920, 1080)

    def to_summary(self) -> str:
        parts = []
        if self.active_app:
            parts.append(f"App: {self.active_app}")
        if self.window_title:
            parts.append(f"Window: {self.window_title[:60]}")
        if self.url:
            parts.append(f"URL: {self.url[:80]}")
        if self.detected_elements:
            parts.append(f"Elements: {', '.join(self.detected_elements[:4])}")
        return " | ".join(parts) if parts else "Screen unknown"

    def is_browser(self) -> bool:
        return self.active_app.lower() in ("chrome", "firefox", "edge", "safari", "brave", "opera")

    def is_ide(self) -> bool:
        return self.active_app.lower() in ("code", "pycharm", "intellij", "sublime", "atom", "vim", "nvim")


class ScreenReader:
    """
    Reads and understands the current screen state.

    Capabilities:
    - Get active application and window title
    - Capture screenshot and run OCR (Tesseract/EasyOCR)
    - Detect UI elements (buttons, text fields, links)
    - Extract URLs from browser windows
    - Cache results to avoid redundant captures
    - Run asynchronously via thread executor
    """

    def __init__(
        self,
        ocr_engine: str = "auto",
        capture_interval: float = 5.0,
        save_screenshots: bool = False,
        screenshot_dir: str = "data/temp",
    ):
        self.ocr_engine       = ocr_engine
        self.capture_interval = capture_interval
        self.save_screenshots = save_screenshots
        self.screenshot_dir   = screenshot_dir
        self._ocr_backend     = None
        self._last_capture    = 0.0
        self._last_context: Optional[ScreenContext] = None
        self._stats = {"captures": 0, "ocr_runs": 0, "cache_hits": 0}
        os.makedirs(screenshot_dir, exist_ok=True)

    async def initialize(self):
        self._ocr_backend = await self._select_ocr_backend()
        logger.info(f"ScreenReader ready | ocr={self._ocr_backend}")

    async def _select_ocr_backend(self) -> str:
        if self.ocr_engine != "auto":
            return self.ocr_engine
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            return "tesseract"
        except Exception:
            pass
        try:
            import easyocr
            return "easyocr"
        except ImportError:
            pass
        return "none"

    # ── MAIN CONTEXT METHOD ───────────────────────────────────────────────────

    async def get_active_context(self) -> ScreenContext:
        """
        Return current screen context.
        Uses cached result if within capture_interval.
        """
        now = time.time()
        if self._last_context and (now - self._last_capture) < self.capture_interval:
            self._stats["cache_hits"] += 1
            return self._last_context

        self._last_capture = now
        self._stats["captures"] += 1
        loop = asyncio.get_event_loop()
        ctx  = await loop.run_in_executor(None, self._build_context_sync)
        self._last_context = ctx
        return ctx

    def _build_context_sync(self) -> ScreenContext:
        ctx = ScreenContext()
        ctx.active_app   = self._get_active_app()
        ctx.window_title = self._get_window_title()
        ctx.url          = self._get_browser_url(ctx.active_app)
        screenshot       = self._capture_screenshot()
        if screenshot is not None:
            ctx.visible_text       = self._run_ocr(screenshot)
            ctx.detected_elements  = self._detect_ui_elements(screenshot)
            ctx.resolution         = self._get_resolution(screenshot)
            if self.save_screenshots:
                path = os.path.join(self.screenshot_dir, f"screen_{int(time.time())}.png")
                try:
                    import PIL.Image
                    PIL.Image.fromarray(screenshot).save(path)
                    ctx.screenshot_path = path
                except Exception:
                    pass
        return ctx

    # ── ACTIVE APP & WINDOW ───────────────────────────────────────────────────

    def _get_active_app(self) -> str:
        try:
            if SYSTEM == "Windows":
                import win32gui, win32process, psutil
                hwnd = win32gui.GetForegroundWindow()
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                proc = psutil.Process(pid)
                return proc.name().replace(".exe", "")
            elif SYSTEM == "Darwin":
                import subprocess
                result = subprocess.run(
                    ["osascript", "-e", 'tell application "System Events" to get name of first application process whose frontmost is true'],
                    capture_output=True, text=True, timeout=2
                )
                return result.stdout.strip()
            else:  # Linux
                import subprocess
                result = subprocess.run(
                    ["xdotool", "getactivewindow", "getwindowname"],
                    capture_output=True, text=True, timeout=2
                )
                return result.stdout.strip().split(" - ")[-1]
        except Exception:
            return "unknown"

    def _get_window_title(self) -> str:
        try:
            if SYSTEM == "Windows":
                import win32gui
                return win32gui.GetWindowText(win32gui.GetForegroundWindow())
            elif SYSTEM == "Darwin":
                import subprocess
                result = subprocess.run(
                    ["osascript", "-e", 'tell application "System Events" to get title of front window of (first application process whose frontmost is true)'],
                    capture_output=True, text=True, timeout=2
                )
                return result.stdout.strip()
            else:
                import subprocess
                result = subprocess.run(
                    ["xdotool", "getactivewindow", "getwindowname"],
                    capture_output=True, text=True, timeout=2
                )
                return result.stdout.strip()
        except Exception:
            return ""

    def _get_browser_url(self, app: str) -> str:
        """Extract URL from browser's address bar via accessibility APIs."""
        if not any(b in app.lower() for b in ["chrome", "firefox", "edge", "safari"]):
            return ""
        try:
            if SYSTEM == "Darwin" and "chrome" in app.lower():
                import subprocess
                r = subprocess.run(
                    ["osascript", "-e", 'tell application "Google Chrome" to get URL of active tab of front window'],
                    capture_output=True, text=True, timeout=2
                )
                return r.stdout.strip()
            elif SYSTEM == "Windows":
                try:
                    import pygetwindow as gw, pyperclip, pyautogui, time as t
                    pyautogui.hotkey("ctrl", "l")
                    t.sleep(0.1)
                    pyautogui.hotkey("ctrl", "c")
                    t.sleep(0.1)
                    url = pyperclip.paste()
                    pyautogui.press("escape")
                    return url if url.startswith("http") else ""
                except Exception:
                    pass
        except Exception:
            pass
        return ""

    # ── SCREENSHOT ────────────────────────────────────────────────────────────

    def _capture_screenshot(self):
        """Return screenshot as numpy array."""
        try:
            import mss, numpy as np
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                sct_img = sct.grab(monitor)
                return np.array(sct_img)
        except ImportError:
            pass
        try:
            import pyautogui, numpy as np
            img = pyautogui.screenshot()
            return np.array(img)
        except Exception as e:
            logger.debug(f"Screenshot failed: {e}")
            return None

    def _get_resolution(self, screenshot) -> Tuple[int, int]:
        try:
            h, w = screenshot.shape[:2]
            return (w, h)
        except Exception:
            return (1920, 1080)

    # ── OCR ───────────────────────────────────────────────────────────────────

    def _run_ocr(self, screenshot) -> str:
        if self._ocr_backend == "none":
            return ""
        self._stats["ocr_runs"] += 1
        try:
            if self._ocr_backend == "tesseract":
                return self._tesseract_ocr(screenshot)
            elif self._ocr_backend == "easyocr":
                return self._easyocr_ocr(screenshot)
        except Exception as e:
            logger.debug(f"OCR error: {e}")
        return ""

    def _tesseract_ocr(self, screenshot) -> str:
        import pytesseract, PIL.Image, numpy as np
        img  = PIL.Image.fromarray(screenshot)
        text = pytesseract.image_to_string(img, config="--psm 3")
        return text[:3000].strip()

    def _easyocr_ocr(self, screenshot) -> str:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        result = reader.readtext(screenshot)
        return " ".join([r[1] for r in result])[:3000]

    # ── UI ELEMENT DETECTION ──────────────────────────────────────────────────

    def _detect_ui_elements(self, screenshot) -> List[str]:
        """Detect common UI elements using template matching heuristics."""
        elements = []
        try:
            import cv2, numpy as np
            gray    = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            edges   = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            button_count = 0
            field_count  = 0
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect = w / h if h > 0 else 0
                if 2 < aspect < 8 and 20 < h < 50 and 60 < w < 300:
                    button_count += 1
                elif 5 < aspect and 15 < h < 35 and w > 100:
                    field_count += 1
            if button_count > 0:
                elements.append(f"{button_count} button(s)")
            if field_count > 0:
                elements.append(f"{field_count} text field(s)")
        except Exception:
            pass
        return elements

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    async def capture_region(self, x: int, y: int, w: int, h: int) -> Optional[str]:
        """Capture and OCR a specific screen region."""
        loop = asyncio.get_event_loop()
        def _capture():
            try:
                import mss, numpy as np
                with mss.mss() as sct:
                    region = {"left": x, "top": y, "width": w, "height": h}
                    img = np.array(sct.grab(region))
                    return self._run_ocr(img)
            except Exception:
                return ""
        return await loop.run_in_executor(None, _capture)

    async def find_text_on_screen(self, text: str) -> bool:
        """Check if specific text is visible on screen."""
        ctx = await self.get_active_context()
        return text.lower() in ctx.visible_text.lower()

    async def read_clipboard(self) -> str:
        try:
            import pyperclip
            return pyperclip.paste()
        except Exception:
            return ""

    def invalidate_cache(self):
        self._last_capture = 0

    def get_stats(self) -> dict:
        return {**self._stats, "ocr_backend": self._ocr_backend}

    def __repr__(self):
        return f"<ScreenReader ocr={self._ocr_backend} captures={self._stats['captures']}>"