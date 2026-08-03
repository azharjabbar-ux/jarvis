"""Phone Sync — Android/iOS notification mirroring"""
"""JARVIS — Phone Sync Plugin | plugins/phone_sync.py
Android/iOS notification mirroring, SMS from PC, call alerts, and remote control.
"""
import asyncio, json, logging, os, time
from typing import Any, Dict, List, Optional
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.PhoneSync")


class PhoneSyncPlugin(BasePlugin):
    name        = "phone_sync"
    version     = "2.0.0"
    description = "PC-Phone bridge — notification mirror, SMS from PC, call alerts via Pushover/KDE Connect"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    BACKENDS = ["pushover", "kde_connect", "join_api", "pushbullet"]

    def __init__(self):
        super().__init__()
        self._pushover_token = os.getenv("PUSHOVER_API_TOKEN", "")
        self._pushover_user  = os.getenv("PUSHOVER_USER_KEY", "")
        self._join_api_key   = os.getenv("JOIN_API_KEY", "")
        self._pushbullet_key = os.getenv("PUSHBULLET_API_KEY", "")
        self._backend        = None
        self._notifications: List[Dict] = []

    async def initialize(self) -> bool:
        if self._pushover_token and self._pushover_user:
            self._backend = "pushover"
            logger.info("PhoneSync via Pushover ✅")
            return True
        if self._join_api_key:
            self._backend = "join_api"
            logger.info("PhoneSync via Join API ✅")
            return True
        if self._pushbullet_key:
            self._backend = "pushbullet"
            logger.info("PhoneSync via Pushbullet ✅")
            return True
        # Check for KDE Connect (Linux)
        try:
            import subprocess
            result = subprocess.run(["kdeconnect-cli", "--list-devices"],
                                    capture_output=True, timeout=3)
            if result.returncode == 0:
                self._backend = "kde_connect"
                logger.info("PhoneSync via KDE Connect ✅")
                return True
        except Exception:
            pass
        logger.info("PhoneSync: no backend configured")
        return False

    def get_commands(self) -> List[str]:
        return ["send to phone", "notify phone", "phone notification",
                "send sms", "text message", "call", "mirror notifications",
                "phone status", "find my phone", "phone battery"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "notify":          self._send_notification,
            "send_sms":        self._send_sms,
            "find_phone":      self._find_phone,
            "get_battery":     self._get_battery,
            "open_url":        self._send_url,
            "handle_command":  self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if "find" in text:
            return await self._find_phone(payload)
        if "battery" in text:
            return await self._get_battery(payload)
        if "sms" in text or "text" in text:
            return await self._send_sms(payload)
        return await self._send_notification(payload)

    async def _send_notification(self, payload: Dict) -> Dict:
        title   = payload.get("title", "JARVIS")
        message = payload.get("message", payload.get("text", payload.get("query", "")))
        url     = payload.get("url", "")
        priority = int(payload.get("priority", 0))   # -2 to 2

        if self._backend == "pushover":
            return await self._pushover_notify(title, message, url, priority)
        elif self._backend == "join_api":
            return await self._join_notify(title, message)
        elif self._backend == "pushbullet":
            return await self._pushbullet_notify(title, message, url)
        elif self._backend == "kde_connect":
            return await self._kde_notify(title, message)
        return self.fail("No phone sync backend configured. See README for setup instructions.")

    async def _pushover_notify(self, title: str, message: str, url: str = "", priority: int = 0) -> Dict:
        import httpx
        data = {"token": self._pushover_token, "user": self._pushover_user,
                "title": title, "message": message, "priority": priority}
        if url:
            data["url"] = url
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post("https://api.pushover.net/1/messages.json", data=data)
            resp = r.json()
        if resp.get("status") == 1:
            return self.ok(f"📱 Notification sent: {title}")
        return self.fail(f"Pushover error: {resp.get('errors', [])}")

    async def _join_notify(self, title: str, message: str) -> Dict:
        import httpx
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                "https://joinjoaomgcd.appspot.com/_ah/api/messaging/v1/sendPush",
                params={"apikey": self._join_api_key, "title": title, "text": message},
            )
        return self.ok(f"📱 Sent via Join: {title}") if r.status_code == 200 else self.fail("Join API error")

    async def _pushbullet_notify(self, title: str, message: str, url: str = "") -> Dict:
        import httpx
        data = {"type": "link" if url else "note", "title": title, "body": message}
        if url:
            data["url"] = url
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(
                "https://api.pushbullet.com/v2/pushes",
                headers={"Access-Token": self._pushbullet_key}, json=data,
            )
        return self.ok("📱 Sent via Pushbullet") if r.status_code == 200 else self.fail("Pushbullet error")

    async def _kde_notify(self, title: str, message: str) -> Dict:
        import subprocess
        r = subprocess.run(["kdeconnect-cli", "--ring"], capture_output=True, timeout=5)
        return self.ok(f"📱 KDE Connect notification sent") if r.returncode == 0 else self.fail("KDE Connect error")

    async def _send_sms(self, payload: Dict) -> Dict:
        phone   = payload.get("phone", os.getenv("WHATSAPP_DEFAULT_PHONE", ""))
        message = payload.get("message", payload.get("text", ""))
        if not phone:
            return self.fail("No phone number. Set WHATSAPP_DEFAULT_PHONE in .env")
        # SMS via Pushbullet
        if self._backend == "pushbullet":
            try:
                import httpx
                async with httpx.AsyncClient(timeout=10) as client:
                    r = await client.post(
                        "https://api.pushbullet.com/v2/texts",
                        headers={"Access-Token": self._pushbullet_key},
                        json={"data": {"addresses": [phone], "message": message}},
                    )
                return self.ok(f"✅ SMS sent to {phone}") if r.status_code == 200 else self.fail("SMS failed")
            except Exception as e:
                return self.fail(str(e))
        # Try Twilio SMS as fallback
        twilio_sid   = os.getenv("TWILIO_ACCOUNT_SID", "")
        twilio_token = os.getenv("TWILIO_AUTH_TOKEN", "")
        twilio_from  = os.getenv("TWILIO_PHONE_NUMBER", "")
        if twilio_sid and twilio_token and twilio_from:
            try:
                from twilio.rest import Client
                loop   = asyncio.get_event_loop()
                def _sms():
                    client = Client(twilio_sid, twilio_token)
                    return client.messages.create(body=message, from_=twilio_from, to=phone)
                msg = await loop.run_in_executor(None, _sms)
                return self.ok(f"✅ SMS sent to {phone}")
            except Exception as e:
                return self.fail(str(e))
        return self.fail("SMS requires Twilio or Pushbullet — configure credentials in .env")

    async def _find_phone(self, payload: Dict) -> Dict:
        if self._backend == "pushover":
            return await self._pushover_notify(
                "JARVIS: Find My Phone", "Your phone is being located by JARVIS!",
                priority=2
            )
        if self._backend == "kde_connect":
            import subprocess
            subprocess.run(["kdeconnect-cli", "--ring"])
            return self.ok("📱 Phone ring command sent via KDE Connect")
        return self.fail("Find phone requires Pushover (priority) or KDE Connect")

    async def _get_battery(self, payload: Dict) -> Dict:
        if self._backend == "kde_connect":
            try:
                import subprocess
                r = subprocess.run(["kdeconnect-cli", "--battery-status"],
                                    capture_output=True, text=True, timeout=5)
                return self.ok(f"🔋 Phone battery: {r.stdout.strip()}")
            except Exception as e:
                return self.fail(str(e))
        return self.ok("🔋 Battery info requires KDE Connect. Install from your distro's package manager.")

    async def _send_url(self, payload: Dict) -> Dict:
        url   = payload.get("url", "")
        title = payload.get("title", "JARVIS sent a link")
        return await self._send_notification({"title": title, "message": url, "url": url})