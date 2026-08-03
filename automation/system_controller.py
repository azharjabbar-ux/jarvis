"""System Controller — Volume, brightness, WiFi, shutdown"""
"""JARVIS — System Controller | automation/system_controller.py
Volume, brightness, WiFi, Bluetooth, power management, system settings.
"""
import asyncio, logging, os, platform, subprocess
from typing import Any, Dict
logger = logging.getLogger("JARVIS.SystemController")
SYSTEM = platform.system()


class SystemController:
    """Controls OS-level system settings and power management."""

    def __init__(self):
        self._stats = {"volume_changes": 0, "brightness_changes": 0, "system_cmds": 0}

    async def set_volume(self, level: int) -> Dict:
        level = max(0, min(100, level))
        self._stats["volume_changes"] += 1
        try:
            if SYSTEM == "Windows":
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                devices   = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                volume    = cast(interface, POINTER(IAudioEndpointVolume))
                volume.SetMasterVolumeLevelScalar(level / 100.0, None)
            elif SYSTEM == "Darwin":
                subprocess.run(["osascript", "-e", f"set volume output volume {level}"])
            else:
                subprocess.run(["amixer", "-q", "set", "Master", f"{level}%"])
            return {"success": True, "text": f"✅ Volume set to {level}%", "level": level}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def get_volume(self) -> int:
        try:
            if SYSTEM == "Darwin":
                r = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                                   capture_output=True, text=True)
                return int(r.stdout.strip())
            elif SYSTEM == "Linux":
                r = subprocess.run(["amixer", "get", "Master"], capture_output=True, text=True)
                import re
                m = re.search(r"\[(\d+)%\]", r.stdout)
                return int(m.group(1)) if m else 50
        except Exception:
            pass
        return 50

    async def mute(self, mute: bool = True) -> Dict:
        try:
            if SYSTEM == "Windows":
                import pyautogui; pyautogui.press("volumemute")
            elif SYSTEM == "Darwin":
                subprocess.run(["osascript", "-e", f"set volume {'with' if mute else 'without'} output muted"])
            else:
                subprocess.run(["amixer", "-q", "set", "Master", "toggle"])
            return {"success": True, "text": f"✅ {'Muted' if mute else 'Unmuted'}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def set_brightness(self, level: int) -> Dict:
        level = max(0, min(100, level))
        self._stats["brightness_changes"] += 1
        try:
            import screen_brightness_control as sbc
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: sbc.set_brightness(level))
            return {"success": True, "text": f"✅ Brightness set to {level}%"}
        except ImportError:
            try:
                if SYSTEM == "Darwin":
                    normalized = level / 100
                    subprocess.run(["osascript", "-e", f"tell application \"System Preferences\" to set brightness to {normalized}"])
                return {"success": True, "text": f"Brightness adjusted to ~{level}%"}
            except Exception as e:
                return {"success": False, "text": f"Brightness control requires screen-brightness-control: pip install screen-brightness-control"}

    async def toggle_wifi(self, state: str = "toggle") -> Dict:
        self._stats["system_cmds"] += 1
        try:
            if SYSTEM == "Windows":
                cmd = f"netsh interface set interface Wi-Fi {'enabled' if state == 'on' else 'disabled' if state == 'off' else 'disabled'}"
                subprocess.run(cmd, shell=True)
            elif SYSTEM == "Darwin":
                on_off = "on" if state == "on" else "off"
                subprocess.run(["networksetup", "-setairportpower", "en0", on_off])
            else:
                subprocess.run(["nmcli", "radio", "wifi", state])
            return {"success": True, "text": f"✅ WiFi {state}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def toggle_bluetooth(self, state: str = "on") -> Dict:
        try:
            if SYSTEM == "Darwin":
                on_off = "on" if state == "on" else "off"
                subprocess.run(["blueutil", f"--{on_off}"])
            elif SYSTEM == "Windows":
                subprocess.run(["powershell", f"Set-BluetoothAdapter -CentralModeEnabled ${state=='on'}"])
            return {"success": True, "text": f"✅ Bluetooth {state}"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def sleep(self) -> Dict:
        self._stats["system_cmds"] += 1
        if SYSTEM == "Windows":
            subprocess.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"])
        elif SYSTEM == "Darwin":
            subprocess.run(["pmset", "sleepnow"])
        else:
            subprocess.run(["systemctl", "suspend"])
        return {"success": True, "text": "💤 System sleeping"}

    async def lock_screen(self) -> Dict:
        if SYSTEM == "Windows":
            subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"])
        elif SYSTEM == "Darwin":
            subprocess.run(["/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession", "-suspend"])
        else:
            subprocess.run(["xdg-screensaver", "lock"])
        return {"success": True, "text": "🔒 Screen locked"}

    async def get_battery(self) -> Dict:
        try:
            import psutil
            battery = psutil.sensors_battery()
            if battery:
                return {"success": True, "text": f"🔋 {battery.percent:.0f}% {'(charging)' if battery.power_plugged else '(on battery)'}",
                        "percent": battery.percent, "charging": battery.power_plugged}
        except Exception:
            pass
        return {"success": False, "text": "Battery info unavailable"}

    async def open_settings(self, panel: str = "") -> Dict:
        try:
            if SYSTEM == "Windows":
                subprocess.Popen(f"start ms-settings:{panel}", shell=True)
            elif SYSTEM == "Darwin":
                subprocess.Popen(["open", "-b", "com.apple.systempreferences"])
            else:
                subprocess.Popen(["gnome-control-center"])
            return {"success": True, "text": f"✅ Opened system settings"}
        except Exception as e:
            return {"success": False, "text": str(e)}

    async def get_system_info(self) -> Dict:
        try:
            import psutil, platform as pf
            cpu  = psutil.cpu_percent(interval=0.1)
            ram  = psutil.virtual_memory()
            disk = psutil.disk_usage("/")
            info = {
                "os": f"{pf.system()} {pf.release()}",
                "cpu_percent": cpu, "cpu_cores": psutil.cpu_count(),
                "ram_total_gb": round(ram.total / 1e9, 1),
                "ram_used_pct": ram.percent,
                "disk_total_gb": round(disk.total / 1e9, 1),
                "disk_used_pct": disk.percent,
            }
            summary = (f"OS: {info['os']} | CPU: {cpu:.0f}% | "
                       f"RAM: {ram.percent:.0f}% | Disk: {disk.percent:.0f}%")
            return {"success": True, "text": summary, "data": info}
        except Exception as e:
            return {"success": False, "text": str(e)}

    def get_stats(self) -> dict:
        return self._stats

    def __repr__(self):
        return f"<SystemController os={SYSTEM}>"