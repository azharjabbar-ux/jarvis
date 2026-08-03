"""Chrome Controller — Tab, bookmark, history management"""
"""JARVIS — Chrome Controller | automation/app_specific/chrome_controller.py
Chrome tab management, bookmarks, history, and DevTools via CDP.
"""
import asyncio, logging, os, subprocess, platform
from typing import Any, Dict, List
logger = logging.getLogger("JARVIS.ChromeController")


class ChromeController:
    """Controls Google Chrome via keyboard shortcuts and CDP protocol."""

    async def open_url(self, url: str) -> Dict:
        if not url.startswith("http"):
            url = "https://" + url
        try:
            import webbrowser
            webbrowser.open(url)
            return {"success": True, "text": f"✅ Opened: {url}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def new_tab(self, url: str = "") -> Dict:
        try:
            import pyautogui, time
            pyautogui.hotkey("ctrl", "t")
            time.sleep(0.3)
            if url:
                pyautogui.typewrite(url, interval=0.03)
                pyautogui.press("enter")
            return {"success": True, "text": f"✅ New tab opened{': ' + url if url else ''}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def close_tab(self) -> Dict:
        try:
            import pyautogui
            pyautogui.hotkey("ctrl", "w")
            return {"success": True, "text": "✅ Tab closed"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def next_tab(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("ctrl", "tab")
        return {"success": True, "text": "✅ Next tab"}

    async def prev_tab(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("ctrl", "shift", "tab")
        return {"success": True, "text": "✅ Previous tab"}

    async def go_back(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("alt", "left")
        return {"success": True, "text": "✅ Back"}

    async def go_forward(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("alt", "right")
        return {"success": True, "text": "✅ Forward"}

    async def refresh(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("f5")
        return {"success": True, "text": "✅ Refreshed"}

    async def bookmark_page(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("ctrl", "d")
        return {"success": True, "text": "✅ Bookmarked"}

    async def open_incognito(self, url: str = "") -> Dict:
        try:
            chrome_paths = {
                "Windows": "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
                "Darwin":  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "Linux":   "/usr/bin/google-chrome",
            }
            chrome = chrome_paths.get(platform.system(), "google-chrome")
            args   = [chrome, "--incognito"]
            if url:
                args.append(url)
            subprocess.Popen(args)
            return {"success": True, "text": "✅ Incognito window opened"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def open_devtools(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("f12")
        return {"success": True, "text": "✅ DevTools opened"}

    async def zoom(self, level: str = "in") -> Dict:
        import pyautogui
        if level == "in":
            pyautogui.hotkey("ctrl", "+")
        elif level == "out":
            pyautogui.hotkey("ctrl", "-")
        else:
            pyautogui.hotkey("ctrl", "0")   # reset
        return {"success": True, "text": f"✅ Zoom {level}"}

    async def find_in_page(self, text: str) -> Dict:
        import pyautogui, time
        pyautogui.hotkey("ctrl", "f")
        time.sleep(0.2)
        pyautogui.typewrite(text, interval=0.05)
        return {"success": True, "text": f"✅ Searching for: {text}"}

    async def save_page(self) -> Dict:
        import pyautogui
        pyautogui.hotkey("ctrl", "s")
        return {"success": True, "text": "✅ Save page dialog opened"}