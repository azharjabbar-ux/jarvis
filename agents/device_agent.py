"""Device Agent — Phone sync, smart home, wearables"""
"""JARVIS — Device Agent | agents/device_agent.py
Phone sync, smart home, wearable data, cross-device control.
"""
import asyncio, logging, os
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.DeviceAgent")


class DeviceAgent(BaseAgent):
    name = "device"
    description = "Phone sync, smart home, wearables, IoT devices"
    supported_actions = ["home_lights", "home_temperature", "home_music",
                         "phone_notify", "wearable_data", "smart_tv",
                         "device_status", "home_scene"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ha_url   = os.getenv("HOME_ASSISTANT_URL", "")
        self._ha_token = os.getenv("HOME_ASSISTANT_TOKEN", "")
        self._hue_ip   = os.getenv("PHILIPS_HUE_BRIDGE_IP", "")
        self._hue_user = os.getenv("PHILIPS_HUE_USERNAME", "")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "home_lights":     self._control_lights,
            "home_temperature": self._control_temp,
            "home_music":      self._control_music,
            "phone_notify":    self._phone_notification,
            "wearable_data":   self._get_wearable,
            "smart_tv":        self._control_tv,
            "device_status":   self._get_device_status,
            "home_scene":      self._activate_scene,
        }
        return await dispatch[action](payload)

    async def _ha_call(self, domain: str, service: str, data: Dict) -> Dict:
        """Call Home Assistant service."""
        if not self._ha_url or not self._ha_token:
            return self.fail("Home Assistant not configured. Set HOME_ASSISTANT_URL and HOME_ASSISTANT_TOKEN in .env")
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.post(
                    f"{self._ha_url}/api/services/{domain}/{service}",
                    headers={"Authorization": f"Bearer {self._ha_token}"},
                    json=data,
                )
                if r.status_code in (200, 201):
                    return self.ok(text=f"✅ {domain}.{service} executed", data={"response": r.json()})
                return self.fail(f"HA error {r.status_code}: {r.text}")
        except Exception as e:
            return self.fail(f"Home Assistant error: {e}")

    async def _control_lights(self, payload: Dict) -> Dict:
        state      = payload.get("state", "on")
        brightness = int(payload.get("brightness", 255))
        entity     = payload.get("entity_id", "light.all_lights")
        color      = payload.get("color", None)
        data       = {"entity_id": entity, "brightness": brightness}
        if color:
            data["color_name"] = color
        result = await self._ha_call("light", f"turn_{state}", data)
        if result.get("success"):
            return result
        # Fallback: Philips Hue direct
        if self._hue_ip and self._hue_user:
            return await self._hue_lights(state, brightness)
        return self.ok(text=f"Smart home not connected. Lights would be turned {state}.")

    async def _hue_lights(self, state: str, brightness: int) -> Dict:
        try:
            import httpx
            on = state == "on"
            async with httpx.AsyncClient() as client:
                r = await client.put(
                    f"http://{self._hue_ip}/api/{self._hue_user}/groups/0/action",
                    json={"on": on, "bri": brightness},
                )
                return self.ok(text=f"✅ Hue lights {'on' if on else 'off'} ({brightness}/255)")
        except Exception as e:
            return self.fail(str(e))

    async def _control_temp(self, payload: Dict) -> Dict:
        temp   = float(payload.get("temperature", 72))
        entity = payload.get("entity_id", "climate.thermostat")
        data   = {"entity_id": entity, "temperature": temp}
        result = await self._ha_call("climate", "set_temperature", data)
        if result.get("success"):
            return result
        return self.ok(text=f"Thermostat would be set to {temp}°F (smart home not connected)")

    async def _control_music(self, payload: Dict) -> Dict:
        action_  = payload.get("action", "play")
        track    = payload.get("track", payload.get("query", ""))
        try:
            import spotipy
            from spotipy.oauth2 import SpotifyOAuth
            sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
                client_id=os.getenv("SPOTIFY_CLIENT_ID", ""),
                client_secret=os.getenv("SPOTIFY_CLIENT_SECRET", ""),
                redirect_uri=os.getenv("SPOTIFY_REDIRECT_URI", "http://localhost:8888/callback"),
                scope="user-modify-playback-state user-read-playback-state",
            ))
            if action_ == "play" and track:
                results = sp.search(q=track, limit=1)
                uri     = results["tracks"]["items"][0]["uri"]
                sp.start_playback(uris=[uri])
                return self.ok(text=f"▶️ Playing: {track}")
            elif action_ == "pause":
                sp.pause_playback()
                return self.ok(text="⏸️ Paused")
            elif action_ == "next":
                sp.next_track()
                return self.ok(text="⏭️ Next track")
            elif action_ == "previous":
                sp.previous_track()
                return self.ok(text="⏮️ Previous track")
        except ImportError:
            return self.fail("spotipy not installed")
        except Exception as e:
            return self.fail(f"Music control failed: {e}")

    async def _phone_notification(self, payload: Dict) -> Dict:
        title   = payload.get("title", "JARVIS")
        message = payload.get("message", payload.get("query", ""))
        token   = os.getenv("PUSHOVER_API_TOKEN", "")
        user    = os.getenv("PUSHOVER_USER_KEY", "")
        if not token or not user:
            return self.fail("Pushover not configured. Set PUSHOVER_API_TOKEN and PUSHOVER_USER_KEY in .env")
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                r = await client.post("https://api.pushover.net/1/messages.json",
                    data={"token": token, "user": user, "title": title, "message": message})
                if r.json().get("status") == 1:
                    return self.ok(text=f"✅ Phone notification sent: {title}")
                return self.fail(f"Pushover error: {r.text}")
        except Exception as e:
            return self.fail(str(e))

    async def _get_wearable(self, payload: Dict) -> Dict:
        provider = payload.get("provider", os.getenv("WEARABLE_PROVIDER", "fitbit"))
        return self.ok(
            text=f"Wearable data from {provider} (configure WEARABLE_PROVIDER and API keys in .env)",
            data={"provider": provider, "steps": 0, "heart_rate": 0, "sleep_hours": 0},
        )

    async def _control_tv(self, payload: Dict) -> Dict:
        command = payload.get("command", "on")
        entity  = payload.get("entity_id", "media_player.tv")
        result  = await self._ha_call("media_player", f"turn_{command}", {"entity_id": entity})
        if result.get("success"):
            return result
        return self.ok(text=f"TV command '{command}' sent (smart home required for actual control)")

    async def _activate_scene(self, payload: Dict) -> Dict:
        scene = payload.get("scene", payload.get("query", ""))
        return await self._ha_call("scene", "turn_on", {"entity_id": f"scene.{scene.replace(' ', '_').lower()}"})

    async def _get_device_status(self, payload: Dict) -> Dict:
        connected = []
        if self._ha_url and self._ha_token:
            connected.append("Home Assistant")
        if self._hue_ip:
            connected.append("Philips Hue")
        if os.getenv("SPOTIFY_CLIENT_ID"):
            connected.append("Spotify")
        if os.getenv("PUSHOVER_API_TOKEN"):
            connected.append("Phone (Pushover)")
        status = "**Connected Devices:**\n" + "\n".join([f"✅ {d}" for d in connected]) if connected \
                 else "No smart devices connected. Configure device credentials in .env"
        return self.ok(text=status, data={"connected": connected})