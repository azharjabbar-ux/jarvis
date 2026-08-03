"""Smart Home — Home Assistant, Hue, Wemo integration"""
"""JARVIS — Smart Home Plugin | plugins/smart_home.py
Home Assistant, Philips Hue, scenes, automations, device control.
"""
import asyncio, logging, os
from typing import Any, Dict, List
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.SmartHomePlugin")


class SmartHomePlugin(BasePlugin):
    name        = "smart_home"
    version     = "2.0.0"
    description = "Control smart home via Home Assistant — lights, thermostat, scenes, devices"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    def __init__(self):
        super().__init__()
        self._ha_url   = os.getenv("HOME_ASSISTANT_URL", "")
        self._ha_token = os.getenv("HOME_ASSISTANT_TOKEN", "")
        self._hue_ip   = os.getenv("PHILIPS_HUE_BRIDGE_IP", "")
        self._hue_user = os.getenv("PHILIPS_HUE_USERNAME", "")
        self._headers  = {}

    async def initialize(self) -> bool:
        if not self._ha_url or not self._ha_token:
            if not self._hue_ip:
                logger.info("Smart Home: no credentials configured")
                return False
        if self._ha_token:
            self._headers = {"Authorization": f"Bearer {self._ha_token}",
                             "Content-Type": "application/json"}
        try:
            if self._ha_url:
                import httpx
                async with httpx.AsyncClient(timeout=5) as client:
                    r = await client.get(f"{self._ha_url}/api/", headers=self._headers)
                    if r.status_code == 200:
                        logger.info("Home Assistant connected ✅")
                        return True
        except Exception as e:
            logger.warning(f"Smart home init: {e}")
        return bool(self._hue_ip)

    def get_commands(self) -> List[str]:
        return ["lights on", "lights off", "dim the lights", "turn off lights",
                "set temperature", "thermostat", "activate scene", "good morning scene",
                "good night scene", "movie mode", "lock the door", "is the door locked",
                "smart home status", "turn on", "turn off"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "light_on":    self._lights_on,
            "light_off":   self._lights_off,
            "light_dim":   self._lights_dim,
            "temperature": self._set_temperature,
            "scene":       self._activate_scene,
            "device_on":   self._turn_on_device,
            "device_off":  self._turn_off_device,
            "status":      self._get_status,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if "off" in text and ("light" in text or "lamp" in text):
            return await self._lights_off(payload)
        if ("on" in text or "bright" in text) and ("light" in text or "lamp" in text):
            return await self._lights_on(payload)
        if "dim" in text:
            return await self._lights_dim({"brightness": 30})
        if "temperature" in text or "thermostat" in text:
            return await self._set_temperature(payload)
        if "scene" in text:
            scene = self._extract_scene_name(text)
            return await self._activate_scene({"scene": scene})
        if "status" in text:
            return await self._get_status(payload)
        # Generic turn on/off
        entity = self._extract_entity(text)
        if "off" in text:
            return await self._turn_off_device({"entity_id": entity})
        return await self._turn_on_device({"entity_id": entity})

    async def _lights_on(self, payload: Dict) -> Dict:
        brightness = int(payload.get("brightness", 255))
        color      = payload.get("color", "")
        entity     = payload.get("entity_id", "light.all_lights")
        data       = {"entity_id": entity, "brightness": brightness}
        if color:
            data["color_name"] = color
        result = await self._ha_service("light", "turn_on", data)
        if result:
            return self.ok(f"💡 Lights on (brightness: {int(brightness/255*100)}%)")
        return await self._hue_lights("on", brightness)

    async def _lights_off(self, payload: Dict) -> Dict:
        entity = payload.get("entity_id", "light.all_lights")
        result = await self._ha_service("light", "turn_off", {"entity_id": entity})
        if result:
            return self.ok("💡 Lights off")
        return await self._hue_lights("off")

    async def _lights_dim(self, payload: Dict) -> Dict:
        level      = int(payload.get("level", payload.get("brightness", 30)))
        brightness = int(level / 100 * 255)
        return await self._lights_on({"brightness": brightness})

    async def _set_temperature(self, payload: Dict) -> Dict:
        temp   = float(payload.get("temperature", payload.get("amount", 72)))
        entity = payload.get("entity_id", "climate.thermostat")
        result = await self._ha_service("climate", "set_temperature",
                                         {"entity_id": entity, "temperature": temp})
        if result:
            return self.ok(f"🌡️ Thermostat set to {temp}°")
        return self.fail("Thermostat control requires Home Assistant")

    async def _activate_scene(self, payload: Dict) -> Dict:
        scene = payload.get("scene", "").replace(" ", "_").lower()
        entity = f"scene.{scene}" if not scene.startswith("scene.") else scene
        result = await self._ha_service("scene", "turn_on", {"entity_id": entity})
        if result:
            return self.ok(f"🎬 Scene activated: {scene}")
        return self.fail(f"Scene not found: {scene}")

    async def _turn_on_device(self, payload: Dict) -> Dict:
        entity = payload.get("entity_id", "")
        domain = entity.split(".")[0] if "." in entity else "switch"
        result = await self._ha_service(domain, "turn_on", {"entity_id": entity})
        return self.ok(f"✅ Turned on: {entity}") if result else self.fail(f"Could not turn on: {entity}")

    async def _turn_off_device(self, payload: Dict) -> Dict:
        entity = payload.get("entity_id", "")
        domain = entity.split(".")[0] if "." in entity else "switch"
        result = await self._ha_service(domain, "turn_off", {"entity_id": entity})
        return self.ok(f"✅ Turned off: {entity}") if result else self.fail(f"Could not turn off: {entity}")

    async def _get_status(self, payload: Dict) -> Dict:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self._ha_url}/api/states", headers=self._headers)
                states = r.json()
            lights_on = sum(1 for s in states if s["entity_id"].startswith("light.") and s["state"] == "on")
            total_lights = sum(1 for s in states if s["entity_id"].startswith("light."))
            return self.ok(f"🏠 Smart Home: {lights_on}/{total_lights} lights on | {len(states)} entities",
                           {"entities": len(states), "lights_on": lights_on})
        except Exception as e:
            return self.fail(f"HA status error: {e}")

    async def _ha_service(self, domain: str, service: str, data: Dict) -> bool:
        if not self._ha_url:
            return False
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.post(
                    f"{self._ha_url}/api/services/{domain}/{service}",
                    headers=self._headers, json=data,
                )
                return r.status_code in (200, 201)
        except Exception:
            return False

    async def _hue_lights(self, state: str, brightness: int = 255) -> Dict:
        if not self._hue_ip or not self._hue_user:
            return self.fail("Smart home not configured. Set HOME_ASSISTANT_URL or PHILIPS_HUE_BRIDGE_IP in .env")
        try:
            import httpx
            on = state == "on"
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.put(
                    f"http://{self._hue_ip}/api/{self._hue_user}/groups/0/action",
                    json={"on": on, "bri": brightness},
                )
            return self.ok(f"💡 Hue lights {'on' if on else 'off'}")
        except Exception as e:
            return self.fail(str(e))

    def _extract_scene_name(self, text: str) -> str:
        for keyword in ["activate", "scene", "mode", "set"]:
            text = text.replace(keyword, "").strip()
        return text.strip().replace(" ", "_")

    def _extract_entity(self, text: str) -> str:
        # Map common words to HA entity IDs
        entity_map = {
            "tv": "media_player.tv", "fan": "fan.main_fan",
            "ac": "climate.air_conditioner", "door": "lock.front_door",
            "garage": "cover.garage", "dishwasher": "switch.dishwasher",
        }
        for word, entity in entity_map.items():
            if word in text.lower():
                return entity
        return "switch.main"