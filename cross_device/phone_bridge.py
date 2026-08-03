"""Phone Bridge — PC↔Phone communication server"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — PHONE BRIDGE                                     ║
║                cross_device/phone_bridge.py                                  ║
║                                                                              ║
║  Bidirectional PC↔Phone communication bridge. Send/receive messages,        ║
║  mirror notifications, file transfer, clipboard sync, and remote commands.  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("JARVIS.PhoneBridge")


@dataclass
class PhoneMessage:
    """A message exchanged over the phone bridge."""
    msg_type: str           # notification | sms | call | clipboard | file | command | status
    content: str
    sender: str = "jarvis"  # "jarvis" | "phone"
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"type": self.msg_type, "content": self.content,
                "sender": self.sender, "ts": self.timestamp,
                "metadata": self.metadata}


class PhoneBridge:
    """
    Bidirectional PC ↔ Phone bridge.

    Backends (in priority order):
    1. KDE Connect   — best for Android, free, LAN-based
    2. Pushbullet    — cross-platform, file transfer, clipboard sync
    3. Pushover      — iOS + Android, push notifications
    4. ADB Bridge    — Android Debug Bridge (USB or WiFi)
    5. HTTP Server   — custom JARVIS app over local network

    Features:
    - Send notifications from PC to phone
    - Mirror phone notifications to PC
    - Bi-directional clipboard sync
    - File push/pull
    - SMS from PC
    - Phone battery and status monitoring
    - Remote command execution on phone
    - Screen mirroring initiation
    """

    def __init__(self, event_bus=None):
        self.event_bus      = event_bus
        self._backend       = None
        self._connected     = False
        self._message_queue: asyncio.Queue = asyncio.Queue()
        self._callbacks: Dict[str, List[Callable]] = {}
        self._device_info: Dict[str, Any] = {}
        self._stats = {"sent": 0, "received": 0, "errors": 0}
        self._polling_task: Optional[asyncio.Task] = None

        # Backend credentials
        self._pb_key         = os.getenv("PUSHBULLET_API_KEY", "")
        self._pushover_token = os.getenv("PUSHOVER_API_TOKEN", "")
        self._pushover_user  = os.getenv("PUSHOVER_USER_KEY", "")
        self._adb_device     = os.getenv("ADB_DEVICE_ID", "")

    async def initialize(self):
        """Detect and initialize best available backend."""
        self._backend = await self._select_backend()
        if self._backend != "none":
            await self._connect()
        logger.info(f"PhoneBridge ready | backend={self._backend} connected={self._connected}")

    async def _select_backend(self) -> str:
        # KDE Connect (Linux/Windows)
        try:
            import subprocess
            result = subprocess.run(["kdeconnect-cli", "--list-devices"],
                                    capture_output=True, timeout=3)
            if result.returncode == 0 and "reachable" in result.stdout.decode():
                return "kde_connect"
        except Exception:
            pass

        # Pushbullet
        if self._pb_key:
            return "pushbullet"

        # Pushover
        if self._pushover_token and self._pushover_user:
            return "pushover"

        # ADB
        try:
            import subprocess
            result = subprocess.run(["adb", "devices"], capture_output=True, timeout=5)
            if result.returncode == 0 and "device" in result.stdout.decode():
                return "adb"
        except Exception:
            pass

        return "none"

    async def _connect(self):
        """Establish connection to phone backend."""
        try:
            if self._backend == "pushbullet":
                await self._connect_pushbullet()
            elif self._backend == "kde_connect":
                await self._connect_kde()
            elif self._backend == "adb":
                await self._connect_adb()
            elif self._backend == "pushover":
                self._connected = True   # Pushover is stateless

        except Exception as e:
            logger.warning(f"Phone bridge connect error: {e}")

    async def _connect_pushbullet(self):
        import httpx
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                "https://api.pushbullet.com/v2/users/me",
                headers={"Access-Token": self._pb_key},
            )
            if r.status_code == 200:
                data = r.json()
                self._device_info = {
                    "name": data.get("name", "Pushbullet User"),
                    "email": data.get("email", ""),
                }
                self._connected = True
                logger.info(f"Pushbullet connected: {self._device_info['name']}")
                # Start polling for new pushes
                self._polling_task = asyncio.create_task(self._poll_pushbullet())

    async def _connect_kde(self):
        import subprocess
        result = subprocess.run(["kdeconnect-cli", "--list-devices", "--id-only"],
                                capture_output=True, text=True, timeout=3)
        device_ids = [d.strip() for d in result.stdout.strip().split("\n") if d.strip()]
        if device_ids:
            self._adb_device = device_ids[0]
            self._connected  = True
            logger.info(f"KDE Connect device: {device_ids[0]}")

    async def _connect_adb(self):
        import subprocess
        result = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=5)
        lines = result.stdout.strip().split("\n")
        for line in lines[1:]:
            if "device" in line and not line.startswith("*"):
                device_id = line.split("\t")[0].strip()
                self._adb_device = device_id
                self._connected  = True
                logger.info(f"ADB connected: {device_id}")
                break

    # ── SEND TO PHONE ─────────────────────────────────────────────────────────

    async def send_notification(self, title: str, message: str,
                                 url: str = "", priority: int = 0) -> bool:
        """Send a push notification to the phone."""
        self._stats["sent"] += 1
        msg = PhoneMessage("notification", message, metadata={"title": title, "url": url})

        if self._backend == "pushbullet":
            return await self._pb_push(title, message, url)
        elif self._backend == "pushover":
            return await self._pushover_push(title, message, priority)
        elif self._backend == "kde_connect":
            return await self._kde_send(title + ": " + message)
        logger.warning("No phone backend for notification")
        return False

    async def _pb_push(self, title: str, body: str, url: str = "") -> bool:
        try:
            import httpx
            data = {"type": "link" if url else "note", "title": title, "body": body}
            if url:
                data["url"] = url
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.post(
                    "https://api.pushbullet.com/v2/pushes",
                    headers={"Access-Token": self._pb_key},
                    json=data,
                )
                return r.status_code == 200
        except Exception as e:
            self._stats["errors"] += 1
            logger.error(f"Pushbullet error: {e}")
            return False

    async def _pushover_push(self, title: str, message: str, priority: int = 0) -> bool:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.post(
                    "https://api.pushover.net/1/messages.json",
                    data={"token": self._pushover_token, "user": self._pushover_user,
                          "title": title, "message": message, "priority": priority},
                )
                return r.json().get("status") == 1
        except Exception as e:
            self._stats["errors"] += 1
            return False

    async def _kde_send(self, message: str) -> bool:
        try:
            import subprocess
            r = subprocess.run(
                ["kdeconnect-cli", f"--device={self._adb_device}", "--ping-msg", message],
                capture_output=True, timeout=5,
            )
            return r.returncode == 0
        except Exception:
            return False

    async def send_sms(self, phone_number: str, message: str) -> bool:
        """Send SMS from PC (requires KDE Connect or Pushbullet SMS feature)."""
        if self._backend == "kde_connect":
            try:
                import subprocess
                r = subprocess.run(
                    ["kdeconnect-cli", f"--device={self._adb_device}",
                     "--send-sms", message, f"--destination={phone_number}"],
                    capture_output=True, timeout=10,
                )
                return r.returncode == 0
            except Exception:
                return False
        return False

    async def push_file(self, file_path: str) -> bool:
        """Push a file from PC to phone."""
        if not os.path.exists(file_path):
            return False
        if self._backend == "pushbullet":
            try:
                import httpx
                with open(file_path, "rb") as f:
                    fname = os.path.basename(file_path)
                    async with httpx.AsyncClient(timeout=60) as client:
                        # Get upload URL first
                        r = await client.post(
                            "https://api.pushbullet.com/v2/upload-request",
                            headers={"Access-Token": self._pb_key},
                            json={"file_name": fname},
                        )
                        upload_url = r.json().get("upload_url", "")
                        if upload_url:
                            await client.post(upload_url, files={"file": f})
                            return True
            except Exception as e:
                logger.error(f"File push error: {e}")
        elif self._backend == "adb":
            try:
                import subprocess
                r = subprocess.run(
                    ["adb", "push", file_path, "/sdcard/Download/"],
                    capture_output=True, timeout=30,
                )
                return r.returncode == 0
            except Exception:
                return False
        return False

    async def sync_clipboard(self, content: str) -> bool:
        """Sync PC clipboard to phone (Pushbullet or KDE Connect)."""
        if self._backend == "pushbullet":
            return await self._pb_push("Clipboard", content)
        elif self._backend == "kde_connect":
            try:
                import subprocess
                r = subprocess.run(
                    ["kdeconnect-cli", f"--device={self._adb_device}",
                     "--share-text", content],
                    capture_output=True, timeout=5,
                )
                return r.returncode == 0
            except Exception:
                return False
        return False

    # ── RECEIVE FROM PHONE ────────────────────────────────────────────────────

    async def _poll_pushbullet(self):
        """Long-poll Pushbullet for incoming pushes."""
        last_mod = time.time()
        while True:
            try:
                import httpx
                async with httpx.AsyncClient(timeout=30) as client:
                    r = await client.get(
                        "https://api.pushbullet.com/v2/pushes",
                        headers={"Access-Token": self._pb_key},
                        params={"modified_after": last_mod, "limit": 10},
                    )
                    if r.status_code == 200:
                        pushes = r.json().get("pushes", [])
                        for push in reversed(pushes):
                            if push.get("direction") == "incoming":
                                msg = PhoneMessage(
                                    msg_type="notification",
                                    content=push.get("body", ""),
                                    sender="phone",
                                    metadata={"title": push.get("title", ""), "from": push.get("source_device_iden", "")},
                                )
                                await self._dispatch_message(msg)
                                last_mod = max(last_mod, push.get("modified", 0))
            except Exception as e:
                logger.debug(f"Polling error: {e}")
            await asyncio.sleep(5)

    async def _dispatch_message(self, msg: PhoneMessage):
        """Dispatch incoming phone message to registered callbacks."""
        self._stats["received"] += 1
        await self._message_queue.put(msg)
        if self.event_bus:
            await self.event_bus.publish(f"phone.{msg.msg_type}", msg.to_dict(), source="PhoneBridge")
        for cb in self._callbacks.get(msg.msg_type, []) + self._callbacks.get("*", []):
            try:
                if asyncio.iscoroutinefunction(cb):
                    await cb(msg)
                else:
                    cb(msg)
            except Exception as e:
                logger.debug(f"Callback error: {e}")

    # ── STATUS ────────────────────────────────────────────────────────────────

    async def get_phone_status(self) -> Dict:
        """Get phone battery, connectivity, and device info."""
        if self._backend == "kde_connect":
            try:
                import subprocess
                r = subprocess.run(
                    ["kdeconnect-cli", f"--device={self._adb_device}", "--battery-status"],
                    capture_output=True, text=True, timeout=5,
                )
                battery = r.stdout.strip()
                return {"battery": battery, "connected": True, "device": self._adb_device}
            except Exception:
                pass
        elif self._backend == "adb":
            try:
                import subprocess
                r = subprocess.run(
                    ["adb", "shell", "dumpsys battery"],
                    capture_output=True, text=True, timeout=5,
                )
                level_match = __import__("re").search(r"level:\s*(\d+)", r.stdout)
                battery = f"{level_match.group(1)}%" if level_match else "unknown"
                return {"battery": battery, "connected": True}
            except Exception:
                pass
        return {"connected": self._connected, "backend": self._backend}

    def on(self, event_type: str, callback: Callable):
        """Register callback for phone events."""
        self._callbacks.setdefault(event_type, []).append(callback)

    def is_connected(self) -> bool:
        return self._connected

    async def shutdown(self):
        if self._polling_task:
            self._polling_task.cancel()

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend, "connected": self._connected}

    def __repr__(self):
        return f"<PhoneBridge backend={self._backend} connected={self._connected}>"