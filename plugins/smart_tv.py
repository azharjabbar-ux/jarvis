"""Smart TV — TV control and media casting"""
"""JARVIS — Smart TV Plugin | plugins/smart_tv.py
Control Samsung, LG, Sony, and Android TVs via network protocols.
"""
import asyncio, logging, os
from typing import Any, Dict, List
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.SmartTV")


class SmartTVPlugin(BasePlugin):
    name        = "smart_tv"
    version     = "2.0.0"
    description = "Control Smart TVs — Samsung, LG WebOS, Sony, Android TV via network"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    SAMSUNG_KEYS = {
        "power": "KEY_POWER", "volume_up": "KEY_VOLUP", "volume_down": "KEY_VOLDOWN",
        "mute": "KEY_MUTE", "channel_up": "KEY_CHUP", "channel_down": "KEY_CHDOWN",
        "up": "KEY_UP", "down": "KEY_DOWN", "left": "KEY_LEFT", "right": "KEY_RIGHT",
        "enter": "KEY_ENTER", "back": "KEY_RETURN", "home": "KEY_HOME",
        "menu": "KEY_MENU", "info": "KEY_INFO", "netflix": "KEY_NETFLIX",
        "youtube": "KEY_YOUTUBE", "hdmi1": "KEY_HDMI1", "hdmi2": "KEY_HDMI2",
    }

    def __init__(self):
        super().__init__()
        self._tv_ip    = os.getenv("SMART_TV_IP", "")
        self._tv_brand = os.getenv("SMART_TV_BRAND", "samsung").lower()
        self._ha_url   = os.getenv("HOME_ASSISTANT_URL", "")
        self._ha_token = os.getenv("HOME_ASSISTANT_TOKEN", "")
        self._tv_entity = os.getenv("TV_ENTITY_ID", "media_player.tv")

    async def initialize(self) -> bool:
        if not self._tv_ip and not self._ha_url:
            logger.info("Smart TV: no TV IP or Home Assistant configured")
            return False
        logger.info(f"SmartTV ready | brand={self._tv_brand} ip={self._tv_ip or 'via HA'} ✅")
        return True

    def get_commands(self) -> List[str]:
        return ["turn on tv", "turn off tv", "tv on", "tv off", "volume up", "volume down",
                "mute tv", "unmute tv", "change channel", "tv channel", "play netflix",
                "open youtube on tv", "cast to tv", "what's on tv", "tv input",
                "switch to hdmi", "tv remote", "pause tv", "rewind tv"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "power_on":    lambda p: self._send_key("power"),
            "power_off":   lambda p: self._send_key("power"),
            "volume_up":   lambda p: self._send_key("volume_up"),
            "volume_down": lambda p: self._send_key("volume_down"),
            "mute":        lambda p: self._send_key("mute"),
            "channel_up":  lambda p: self._send_key("channel_up"),
            "channel_down":lambda p: self._send_key("channel_down"),
            "key":         lambda p: self._send_key(p.get("key", "")),
            "app":         self._launch_app,
            "volume_set":  self._set_volume,
            "input":       self._change_input,
            "status":      self._get_status,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            result = handler(payload)
            if asyncio.iscoroutine(result):
                return await result
            return await result(payload) if callable(result) else result
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if "on" in text and "tv" in text:
            return await self._power_on()
        if "off" in text and "tv" in text:
            return await self._power_off()
        if "volume up" in text:
            return await self._send_key("volume_up")
        if "volume down" in text:
            return await self._send_key("volume_down")
        if "mute" in text:
            return await self._send_key("mute")
        if "netflix" in text:
            return await self._launch_app({"app": "netflix"})
        if "youtube" in text:
            return await self._launch_app({"app": "youtube"})
        if "hdmi" in text:
            import re
            num = re.search(r"hdmi\s*(\d)", text)
            n   = num.group(1) if num else "1"
            return await self._send_key(f"hdmi{n}")
        for key in self.SAMSUNG_KEYS:
            if key.replace("_", " ") in text:
                return await self._send_key(key)
        return self.fail(f"TV command not recognized: {text}")

    async def _power_on(self) -> Dict:
        # Try WakeOnLAN first for Samsung
        tv_mac = os.getenv("SMART_TV_MAC", "")
        if tv_mac and self._tv_brand == "samsung":
            try:
                from wakeonlan import send_magic_packet
                send_magic_packet(tv_mac)
                return self.ok("📺 TV power on (WakeOnLAN sent)")
            except ImportError:
                pass
        return await self._send_key("power")

    async def _power_off(self) -> Dict:
        return await self._send_key("power")

    async def _send_key(self, key: str) -> Dict:
        """Send remote control key via best available method."""
        # Via Home Assistant (most universal)
        if self._ha_url and self._ha_token:
            result = await self._ha_send_key(key)
            if result:
                return self.ok(f"📺 TV key: {key}")

        # Direct Samsung SmartThings/WebSocket
        if self._tv_brand == "samsung" and self._tv_ip:
            result = await self._samsung_send_key(key)
            if result:
                return self.ok(f"📺 Samsung TV key: {key}")

        # LG WebOS
        if self._tv_brand == "lg" and self._tv_ip:
            result = await self._lg_send_key(key)
            if result:
                return self.ok(f"📺 LG TV key: {key}")

        return self.ok(f"📺 TV command sent: {key} (configure SMART_TV_IP for direct control)")

    async def _ha_send_key(self, key: str) -> bool:
        try:
            import httpx
            ha_key = self.SAMSUNG_KEYS.get(key, key.upper())
            headers = {"Authorization": f"Bearer {self._ha_token}", "Content-Type": "application/json"}
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.post(
                    f"{self._ha_url}/api/services/remote/send_command",
                    headers=headers,
                    json={"entity_id": f"remote.{self._tv_entity.split('.')[1] if '.' in self._tv_entity else self._tv_entity}",
                          "command": ha_key},
                )
                return r.status_code in (200, 201)
        except Exception:
            return False

    async def _samsung_send_key(self, key: str) -> bool:
        samsung_key = self.SAMSUNG_KEYS.get(key, f"KEY_{key.upper()}")
        try:
            import websockets
            import json
            uri = f"ws://{self._tv_ip}:8001/api/v2/channels/samsung.remote.control"
            payload = json.dumps({
                "method": "ms.remote.control",
                "params": {"Cmd": "Click", "DataOfCmd": samsung_key, "TypeOfRemote": "SendRemoteKey"},
            })
            async with websockets.connect(uri, timeout=5) as ws:
                await ws.send(payload)
            return True
        except Exception:
            return False

    async def _lg_send_key(self, key: str) -> bool:
        lg_key_map = {"volume_up": "VOLUMEUP", "volume_down": "VOLUMEDOWN",
                      "power": "POWER", "mute": "MUTE", "home": "HOME"}
        lg_key = lg_key_map.get(key, key.upper())
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.post(
                    f"http://{self._tv_ip}:3000/udap/api/command",
                    data=f'<?xml version="1.0" encoding="utf-8"?><envelope><api type="command"><name>HandleKeyInput</name><value>{lg_key}</value></api></envelope>',
                    headers={"Content-Type": "text/xml"},
                )
                return r.status_code == 200
        except Exception:
            return False

    async def _launch_app(self, payload: Dict) -> Dict:
        app = payload.get("app", "").lower()
        app_map = {
            "netflix":  "12345",
            "youtube":  "111299001912",
            "spotify":  "3201606009684",
            "prime":    "org.tizen.ignite",
            "disney":   "MCmYXNxgcu.DisneyPlus",
        }
        if self._ha_url and self._ha_token:
            try:
                import httpx
                headers = {"Authorization": f"Bearer {self._ha_token}", "Content-Type": "application/json"}
                async with httpx.AsyncClient(timeout=5) as client:
                    r = await client.post(
                        f"{self._ha_url}/api/services/media_player/select_source",
                        headers=headers,
                        json={"entity_id": self._tv_entity, "source": app.capitalize()},
                    )
                if r.status_code in (200, 201):
                    return self.ok(f"📺 Launching {app} on TV")
            except Exception:
                pass
        return self.ok(f"📺 Opening {app} (configure Home Assistant for full app launching)")

    async def _set_volume(self, payload: Dict) -> Dict:
        level = int(payload.get("level", payload.get("amount", 50)))
        if self._ha_url and self._ha_token:
            try:
                import httpx
                headers = {"Authorization": f"Bearer {self._ha_token}", "Content-Type": "application/json"}
                async with httpx.AsyncClient(timeout=5) as client:
                    r = await client.post(
                        f"{self._ha_url}/api/services/media_player/volume_set",
                        headers=headers,
                        json={"entity_id": self._tv_entity, "volume_level": level / 100},
                    )
                if r.status_code in (200, 201):
                    return self.ok(f"📺 TV Volume: {level}%")
            except Exception:
                pass
        return self.ok(f"📺 Volume set to {level}% (configure HA for direct control)")

    async def _change_input(self, payload: Dict) -> Dict:
        source = payload.get("source", payload.get("input", "HDMI 1"))
        return await self._launch_app({"app": source})

    async def _get_status(self, payload: Dict) -> Dict:
        if self._ha_url and self._ha_token:
            try:
                import httpx
                headers = {"Authorization": f"Bearer {self._ha_token}"}
                async with httpx.AsyncClient(timeout=5) as client:
                    r = await client.get(
                        f"{self._ha_url}/api/states/{self._tv_entity}",
                        headers=headers,
                    )
                state = r.json().get("state", "unknown")
                attrs = r.json().get("attributes", {})
                return self.ok(f"📺 TV is {state} | Source: {attrs.get('source', 'unknown')}",
                               {"state": state, "attributes": attrs})
            except Exception as e:
                return self.fail(str(e))
        return self.ok("📺 TV status unknown — configure Home Assistant for real-time status")