"""Automation Agent — Full PC control, macro recording, RPA workflows"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — AUTOMATION AGENT                                 ║
║                agents/automation_agent.py                                    ║
║                                                                              ║
║  Full PC control — apps, files, system settings, macros, clipboard,         ║
║  multi-monitor, screenshots, volume, brightness, Wi-Fi, and more.           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio, logging, os, platform, shutil, subprocess, time
from pathlib import Path
from typing import Any, Dict, List
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.AutomationAgent")
SYSTEM = platform.system()   # Windows | Darwin | Linux


class AutomationAgent(BaseAgent):
    name = "automation"
    description = "Full PC control — apps, files, system, macros, screenshots"
    supported_actions = [
        "pc_open_app", "pc_close_app", "pc_screenshot", "pc_volume",
        "pc_brightness", "file_create", "file_delete", "file_move",
        "file_search", "file_copy", "file_rename", "system_shutdown",
        "system_restart", "clipboard_paste", "clipboard_copy",
        "macro_record", "terminal_run", "pc_switch_app",
        "system_wifi", "system_bluetooth",
    ]

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        handlers = {
            "pc_open_app":     self._open_app,
            "pc_close_app":    self._close_app,
            "pc_screenshot":   self._screenshot,
            "pc_volume":       self._set_volume,
            "pc_brightness":   self._set_brightness,
            "file_create":     self._create_file,
            "file_delete":     self._delete_file,
            "file_move":       self._move_file,
            "file_copy":       self._copy_file,
            "file_rename":     self._rename_file,
            "file_search":     self._search_files,
            "system_shutdown": self._shutdown,
            "system_restart":  self._restart,
            "clipboard_copy":  self._clipboard_copy,
            "clipboard_paste": self._clipboard_paste,
            "terminal_run":    self._run_terminal,
            "pc_switch_app":   self._switch_app,
            "system_wifi":     self._toggle_wifi,
        }
        handler = handlers.get(action)
        if not handler:
            raise NotImplementedError(f"Action {action} not supported")
        return await handler(payload)

    # ── APP CONTROL ───────────────────────────────────────────────────────────

    async def _open_app(self, payload: Dict) -> Dict:
        app = payload.get("app_name", payload.get("query", ""))
        if not app:
            return self.fail("No app name provided")
        try:
            if SYSTEM == "Windows":
                os.startfile(app)
            elif SYSTEM == "Darwin":
                subprocess.Popen(["open", "-a", app])
            else:
                subprocess.Popen([app.lower()])
            return self.ok(text=f"✅ Opened {app}")
        except Exception as e:
            # Try pyautogui search
            try:
                import pyautogui, time as t
                pyautogui.hotkey("win") if SYSTEM == "Windows" else pyautogui.hotkey("super")
                t.sleep(0.5)
                pyautogui.typewrite(app, interval=0.05)
                t.sleep(0.5)
                pyautogui.press("enter")
                return self.ok(text=f"✅ Launched {app} via search")
            except Exception as e2:
                return self.fail(f"Could not open {app}: {e}")

    async def _close_app(self, payload: Dict) -> Dict:
        app = payload.get("app_name", payload.get("query", ""))
        if not app:
            return self.fail("No app name provided")
        try:
            import psutil
            closed = 0
            for proc in psutil.process_iter(["name", "pid"]):
                if app.lower() in proc.info["name"].lower():
                    proc.kill()
                    closed += 1
            if closed:
                return self.ok(text=f"✅ Closed {closed} instance(s) of {app}")
            return self.fail(f"No running process found for: {app}")
        except ImportError:
            return self.fail("psutil not installed")

    async def _switch_app(self, payload: Dict) -> Dict:
        try:
            import pyautogui, time as t
            pyautogui.hotkey("alt", "tab")
            t.sleep(0.3)
            return self.ok(text="✅ Switched active window")
        except Exception as e:
            return self.fail(str(e))

    # ── SCREENSHOT ────────────────────────────────────────────────────────────

    async def _screenshot(self, payload: Dict) -> Dict:
        save_dir  = Path(payload.get("save_dir", os.path.expanduser("~/Desktop")))
        filename  = payload.get("filename", f"jarvis_screenshot_{int(time.time())}.png")
        region    = payload.get("region", None)   # (x, y, w, h) or None for full screen
        save_path = save_dir / filename
        save_dir.mkdir(parents=True, exist_ok=True)

        try:
            import mss, mss.tools
            with mss.mss() as sct:
                if region:
                    x, y, w, h = region
                    monitor = {"left": x, "top": y, "width": w, "height": h}
                else:
                    monitor = sct.monitors[1]
                screenshot = sct.grab(monitor)
                mss.tools.to_png(screenshot.rgb, screenshot.size, output=str(save_path))
            return self.ok(
                text=f"✅ Screenshot saved to: {save_path}",
                data={"path": str(save_path)},
            )
        except ImportError:
            try:
                import pyautogui
                img = pyautogui.screenshot(region=region)
                img.save(str(save_path))
                return self.ok(text=f"✅ Screenshot saved: {save_path}", data={"path": str(save_path)})
            except Exception as e:
                return self.fail(f"Screenshot failed: {e}")

    # ── VOLUME ────────────────────────────────────────────────────────────────

    async def _set_volume(self, payload: Dict) -> Dict:
        level = int(payload.get("amount", payload.get("level", 50)))
        level = max(0, min(100, level))
        try:
            if SYSTEM == "Windows":
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                volume = cast(interface, POINTER(IAudioEndpointVolume))
                volume.SetMasterVolumeLevelScalar(level / 100.0, None)
            elif SYSTEM == "Darwin":
                subprocess.run(["osascript", "-e", f"set volume output volume {level}"])
            else:
                subprocess.run(["amixer", "-q", "set", "Master", f"{level}%"])
            return self.ok(text=f"✅ Volume set to {level}%")
        except Exception as e:
            try:
                import pyautogui
                # Approximate using key presses
                pyautogui.press("volumemute")
                return self.ok(text=f"Attempted to set volume to {level}%")
            except Exception:
                return self.fail(f"Volume control failed: {e}")

    # ── BRIGHTNESS ────────────────────────────────────────────────────────────

    async def _set_brightness(self, payload: Dict) -> Dict:
        level = int(payload.get("amount", 70))
        level = max(0, min(100, level))
        try:
            import screen_brightness_control as sbc
            sbc.set_brightness(level)
            return self.ok(text=f"✅ Brightness set to {level}%")
        except ImportError:
            return self.fail("screen_brightness_control not installed. Run: pip install screen-brightness-control")
        except Exception as e:
            return self.fail(f"Brightness control failed: {e}")

    # ── FILE OPERATIONS ───────────────────────────────────────────────────────

    async def _create_file(self, payload: Dict) -> Dict:
        path    = payload.get("file_path", payload.get("path", ""))
        content = payload.get("content", "")
        if not path:
            return self.fail("No file path provided")
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return self.ok(text=f"✅ Created file: {path}", data={"path": path})
        except Exception as e:
            return self.fail(f"File creation failed: {e}")

    async def _delete_file(self, payload: Dict) -> Dict:
        path = payload.get("file_path", payload.get("path", ""))
        if not path:
            return self.fail("No file path provided")
        if not await self.check_permission("file_delete", "high"):
            return self.fail("Permission denied for file deletion")
        try:
            import send2trash
            send2trash.send2trash(path)
            return self.ok(text=f"✅ Moved to trash: {path}")
        except ImportError:
            p = Path(path)
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(path)
            return self.ok(text=f"✅ Deleted: {path}")
        except Exception as e:
            return self.fail(f"Delete failed: {e}")

    async def _move_file(self, payload: Dict) -> Dict:
        src  = payload.get("source", payload.get("file_path", ""))
        dest = payload.get("destination", "")
        if not src or not dest:
            return self.fail("Source and destination required")
        try:
            shutil.move(src, dest)
            return self.ok(text=f"✅ Moved: {src} → {dest}")
        except Exception as e:
            return self.fail(f"Move failed: {e}")

    async def _copy_file(self, payload: Dict) -> Dict:
        src  = payload.get("source", "")
        dest = payload.get("destination", "")
        if not src or not dest:
            return self.fail("Source and destination required")
        try:
            if Path(src).is_dir():
                shutil.copytree(src, dest)
            else:
                shutil.copy2(src, dest)
            return self.ok(text=f"✅ Copied: {src} → {dest}")
        except Exception as e:
            return self.fail(f"Copy failed: {e}")

    async def _rename_file(self, payload: Dict) -> Dict:
        path    = payload.get("file_path", "")
        newname = payload.get("new_name", "")
        if not path or not newname:
            return self.fail("Path and new name required")
        try:
            p = Path(path)
            p.rename(p.parent / newname)
            return self.ok(text=f"✅ Renamed to: {newname}")
        except Exception as e:
            return self.fail(f"Rename failed: {e}")

    async def _search_files(self, payload: Dict) -> Dict:
        query    = payload.get("query", "")
        base_dir = payload.get("directory", os.path.expanduser("~"))
        ext      = payload.get("extension", "")
        limit    = int(payload.get("limit", 20))

        found = []
        try:
            base = Path(base_dir)
            pattern = f"*{query}*{ext}" if ext else f"*{query}*"
            for p in base.rglob(pattern):
                found.append(str(p))
                if len(found) >= limit:
                    break
            if found:
                result_text = f"Found {len(found)} file(s):\n" + "\n".join(found[:limit])
                return self.ok(text=result_text, data={"files": found})
            return self.ok(text=f"No files found matching '{query}'")
        except Exception as e:
            return self.fail(f"File search failed: {e}")

    # ── SYSTEM CONTROL ────────────────────────────────────────────────────────

    async def _shutdown(self, payload: Dict) -> Dict:
        if not await self.check_permission("system_shutdown", "high"):
            return self.fail("Permission denied for shutdown")
        delay = int(payload.get("delay", 0))
        try:
            if SYSTEM == "Windows":
                os.system(f"shutdown /s /t {delay}")
            else:
                os.system(f"sudo shutdown -h +{delay//60 or 'now'}")
            return self.ok(text=f"✅ Shutdown scheduled in {delay} seconds")
        except Exception as e:
            return self.fail(str(e))

    async def _restart(self, payload: Dict) -> Dict:
        if not await self.check_permission("system_restart", "high"):
            return self.fail("Permission denied for restart")
        try:
            if SYSTEM == "Windows":
                os.system("shutdown /r /t 0")
            else:
                os.system("sudo reboot")
            return self.ok(text="✅ Restarting...")
        except Exception as e:
            return self.fail(str(e))

    async def _toggle_wifi(self, payload: Dict) -> Dict:
        state = payload.get("state", "toggle")
        try:
            if SYSTEM == "Windows":
                cmd = f"netsh interface set interface Wi-Fi {'enabled' if state == 'on' else 'disabled'}"
                subprocess.run(cmd, shell=True)
            elif SYSTEM == "Darwin":
                subprocess.run(["networksetup", "-setairportpower", "en0", state])
            else:
                subprocess.run(["nmcli", "radio", "wifi", state])
            return self.ok(text=f"✅ Wi-Fi {state}")
        except Exception as e:
            return self.fail(str(e))

    # ── CLIPBOARD ─────────────────────────────────────────────────────────────

    async def _clipboard_copy(self, payload: Dict) -> Dict:
        text = payload.get("text", payload.get("content", ""))
        if not text:
            return self.fail("No text to copy")
        try:
            import pyperclip
            pyperclip.copy(text)
            return self.ok(text=f"✅ Copied to clipboard ({len(text)} chars)")
        except ImportError:
            return self.fail("pyperclip not installed")

    async def _clipboard_paste(self, payload: Dict) -> Dict:
        try:
            import pyperclip, pyautogui, time as t
            content = pyperclip.paste()
            pyautogui.hotkey("ctrl", "v")
            t.sleep(0.1)
            return self.ok(text=f"✅ Pasted clipboard content", data={"content": content[:200]})
        except Exception as e:
            return self.fail(str(e))

    # ── TERMINAL ──────────────────────────────────────────────────────────────

    async def _run_terminal(self, payload: Dict) -> Dict:
        command = payload.get("command", payload.get("query", ""))
        if not command:
            return self.fail("No command provided")
        if not await self.check_permission("terminal_run", "high"):
            return self.fail("Permission denied for terminal execution")

        # Block dangerous commands
        blocked = ["rm -rf /", "format c:", "del /f /s /q c:\\", "mkfs", ":(){:|:&};:"]
        for b in blocked:
            if b.lower() in command.lower():
                return self.fail(f"Blocked dangerous command: {b}")

        timeout = int(payload.get("timeout", 30))
        try:
            result = subprocess.run(
                command, shell=True, capture_output=True, text=True, timeout=timeout
            )
            output = result.stdout or result.stderr or "(no output)"
            success = result.returncode == 0
            return self.ok(
                text=f"{'✅' if success else '❌'} Exit {result.returncode}:\n```\n{output[:2000]}\n```",
                data={"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode},
            )
        except subprocess.TimeoutExpired:
            return self.fail(f"Command timed out after {timeout}s")
        except Exception as e:
            return self.fail(str(e))