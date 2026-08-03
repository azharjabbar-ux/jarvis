"""Vision Clicker — OpenCV button detection and clicking"""
"""JARVIS — Vision Clicker | automation/vision_clicker.py
OpenCV-based visual element detection and auto-clicking.
"""
import asyncio, logging, os, time
from typing import Any, Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.VisionClicker")


class VisionClicker:
    """Detect and click UI elements on screen using OpenCV template matching and OCR."""

    def __init__(self, confidence: float = 0.85):
        self.confidence = confidence
        self._stats = {"finds": 0, "clicks": 0, "failures": 0}

    async def find_and_click(self, target: str, method: str = "auto") -> Dict:
        """
        Find a UI element and click it.
        target: image path OR text string
        method: auto | template | text | color
        """
        if method == "auto":
            method = "template" if os.path.exists(target) else "text"

        if method == "template":
            return await self._template_click(target)
        elif method == "text":
            return await self._text_click(target)
        return {"success": False, "text": f"Unknown method: {method}"}

    async def _template_click(self, image_path: str) -> Dict:
        """Find image template on screen and click it."""
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: self._find_template(image_path))
        if result:
            cx, cy = result
            await self._click_at(cx, cy)
            self._stats["clicks"] += 1
            return {"success": True, "text": f"✅ Clicked template at ({cx}, {cy})", "x": cx, "y": cy}
        self._stats["failures"] += 1
        return {"success": False, "text": f"Template not found: {image_path}"}

    def _find_template(self, image_path: str) -> Optional[Tuple[int, int]]:
        try:
            import cv2, numpy as np
            import mss
            # Capture screen
            with mss.mss() as sct:
                screenshot = np.array(sct.grab(sct.monitors[1]))
            screen_gray   = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            template      = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if template is None:
                return None
            result = cv2.matchTemplate(screen_gray, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            if max_val >= self.confidence:
                th, tw = template.shape[:2]
                cx = max_loc[0] + tw // 2
                cy = max_loc[1] + th // 2
                self._stats["finds"] += 1
                return (cx, cy)
        except Exception as e:
            logger.debug(f"Template match error: {e}")
        return None

    async def _text_click(self, text: str) -> Dict:
        """Find text on screen using OCR and click it."""
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: self._find_text_location(text))
        if result:
            cx, cy = result
            await self._click_at(cx, cy)
            self._stats["clicks"] += 1
            return {"success": True, "text": f"✅ Clicked '{text}' at ({cx},{cy})", "x": cx, "y": cy}
        self._stats["failures"] += 1
        return {"success": False, "text": f"Text not found on screen: '{text}'"}

    def _find_text_location(self, search_text: str) -> Optional[Tuple[int, int]]:
        try:
            import cv2, pytesseract, numpy as np, mss
            from PIL import Image
            with mss.mss() as sct:
                screenshot = np.array(sct.grab(sct.monitors[1]))
            img   = Image.fromarray(cv2.cvtColor(screenshot, cv2.COLOR_BGR2RGB))
            data  = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            for i, word in enumerate(data["text"]):
                if search_text.lower() in word.lower() and data["conf"][i] > 50:
                    x = data["left"][i] + data["width"][i] // 2
                    y = data["top"][i] + data["height"][i] // 2
                    self._stats["finds"] += 1
                    return (x, y)
        except Exception as e:
            logger.debug(f"OCR text find error: {e}")
        return None

    async def _click_at(self, x: int, y: int):
        try:
            import pyautogui
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: pyautogui.click(x, y))
        except Exception as e:
            logger.error(f"Click at ({x},{y}) failed: {e}")

    async def find_all(self, image_path: str) -> List[Tuple[int, int]]:
        """Find all occurrences of a template on screen."""
        loop = asyncio.get_event_loop()
        def _find_all():
            try:
                import cv2, numpy as np, mss
                with mss.mss() as sct:
                    screen = np.array(sct.grab(sct.monitors[1]))
                gray     = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
                template = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                result   = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
                locations = np.where(result >= self.confidence)
                th, tw   = template.shape[:2]
                centers  = [(int(x) + tw//2, int(y) + th//2)
                            for x, y in zip(*locations[::-1])]
                return centers
            except Exception:
                return []
        return await loop.run_in_executor(None, _find_all)

    async def wait_for_element(self, target: str, timeout: float = 10.0) -> Optional[Tuple]:
        """Wait for a UI element to appear on screen."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            loop   = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, lambda: self._find_template(target) if os.path.exists(target) else self._find_text_location(target)
            )
            if result:
                return result
            await asyncio.sleep(0.5)
        return None

    async def take_region_screenshot(self, x: int, y: int, w: int, h: int, path: str = None) -> str:
        """Capture a specific screen region."""
        path = path or f"data/temp/region_{int(time.time())}.png"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            import mss, mss.tools
            with mss.mss() as sct:
                region = {"left": x, "top": y, "width": w, "height": h}
                img    = sct.grab(region)
                mss.tools.to_png(img.rgb, img.size, output=path)
        except Exception as e:
            logger.error(f"Screenshot error: {e}")
        return path

    def get_stats(self) -> dict:
        return {**self._stats, "confidence": self.confidence}

    def __repr__(self):
        return f"<VisionClicker confidence={self.confidence} clicks={self._stats['clicks']}>"