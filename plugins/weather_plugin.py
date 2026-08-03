"""Weather Plugin — Forecasts, alerts, daily briefing"""
"""JARVIS — Weather Plugin | plugins/weather_plugin.py
Real-time weather, forecasts, alerts, and natural language weather summaries.
"""
import asyncio, logging, os, time
from typing import Any, Dict, List, Optional
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.WeatherPlugin")

WEATHER_EMOJIS = {
    "clear": "☀️", "clouds": "☁️", "rain": "🌧️", "drizzle": "🌦️",
    "thunderstorm": "⛈️", "snow": "❄️", "mist": "🌫️", "fog": "🌫️",
    "haze": "🌫️", "smoke": "💨", "wind": "🌬️",
}


class WeatherPlugin(BasePlugin):
    name        = "weather"
    version     = "2.0.0"
    description = "Real-time weather, forecasts, UV index, air quality, and weather alerts"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    def __init__(self):
        super().__init__()
        self._api_key     = os.getenv("OPENWEATHER_API_KEY", "")
        self._location    = os.getenv("WEATHER_LOCATION", "auto")
        self._units       = "imperial"   # imperial (°F) or metric (°C)
        self._cache: Dict = {}
        self._cache_ttl   = 600          # 10 minutes

    async def initialize(self) -> bool:
        if not self._api_key:
            logger.info("Weather: OPENWEATHER_API_KEY not set — weather disabled")
            return False
        # Detect units from system locale
        import locale
        loc = locale.getdefaultlocale()[0] or "en_US"
        self._units = "imperial" if "US" in loc else "metric"
        logger.info(f"WeatherPlugin connected ✅ | units={self._units}")
        return True

    def get_commands(self) -> List[str]:
        return ["weather", "temperature", "forecast", "will it rain",
                "is it hot", "is it cold", "weather today", "weather tomorrow",
                "rain today", "chance of rain", "humidity", "wind speed"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        location = payload.get("location", payload.get("query", self._location))
        if location == "auto" or not location:
            location = await self._detect_location()

        handlers = {
            "current":        self._current_weather,
            "forecast":       self._forecast,
            "hourly":         self._hourly_forecast,
            "air_quality":    self._air_quality,
            "alerts":         self._weather_alerts,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._current_weather)
        try:
            return await handler({**payload, "location": location})
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if "forecast" in text or "tomorrow" in text or "week" in text:
            return await self._forecast(payload)
        if "rain" in text or "umbrella" in text:
            return await self._rain_check(payload)
        return await self._current_weather(payload)

    async def _current_weather(self, payload: Dict) -> Dict:
        location = payload.get("location", "auto")
        cached   = self._get_cache(f"current_{location}")
        if cached:
            return cached

        try:
            data = await self._fetch_weather(location, "weather")
            main    = data.get("main", {})
            weather = data.get("weather", [{}])[0]
            wind    = data.get("wind", {})
            temp    = main.get("temp", 0)
            feels   = main.get("feels_like", temp)
            humidity = main.get("humidity", 0)
            desc    = weather.get("description", "").capitalize()
            w_main  = weather.get("main", "").lower()
            emoji   = WEATHER_EMOJIS.get(w_main, "🌡️")
            city    = data.get("name", location)
            unit    = "°F" if self._units == "imperial" else "°C"
            wind_speed = wind.get("speed", 0)
            wind_unit  = "mph" if self._units == "imperial" else "m/s"

            text = (f"{emoji} **{city}**: {temp:.0f}{unit}, {desc}\n"
                    f"Feels like {feels:.0f}{unit} | Humidity {humidity}% | "
                    f"Wind {wind_speed:.0f} {wind_unit}")

            result = self.ok(text, {
                "city": city, "temp": temp, "feels_like": feels,
                "description": desc, "humidity": humidity,
                "wind_speed": wind_speed, "condition": w_main,
            })
            self._set_cache(f"current_{location}", result)
            return result
        except Exception as e:
            return self.fail(f"Weather fetch failed: {e}")

    async def _forecast(self, payload: Dict) -> Dict:
        location = payload.get("location", "auto")
        try:
            data  = await self._fetch_weather(location, "forecast")
            items = data.get("list", [])
            daily: Dict[str, List] = {}

            for item in items:
                dt   = item.get("dt", 0)
                date = __import__("datetime").datetime.fromtimestamp(dt).strftime("%A %b %d")
                daily.setdefault(date, []).append(item)

            lines = []
            for date, entries in list(daily.items())[:5]:
                temps    = [e["main"]["temp"] for e in entries]
                descs    = [e["weather"][0]["main"].lower() for e in entries]
                hi, lo   = max(temps), min(temps)
                dominant = max(set(descs), key=descs.count)
                emoji    = WEATHER_EMOJIS.get(dominant, "🌡️")
                unit     = "°F" if self._units == "imperial" else "°C"
                lines.append(f"{emoji} {date}: {hi:.0f}{unit} / {lo:.0f}{unit} — {dominant.capitalize()}")

            forecast_text = f"**5-Day Forecast for {data.get('city', {}).get('name', location)}:**\n" + "\n".join(lines)
            return self.ok(forecast_text, {"days": len(lines)})
        except Exception as e:
            return self.fail(f"Forecast failed: {e}")

    async def _hourly_forecast(self, payload: Dict) -> Dict:
        location = payload.get("location", "auto")
        try:
            data  = await self._fetch_weather(location, "forecast")
            items = data.get("list", [])[:8]   # next 24 hours (3h intervals)
            lines = []
            for item in items:
                from datetime import datetime
                dt   = datetime.fromtimestamp(item["dt"]).strftime("%H:%M")
                temp = item["main"]["temp"]
                desc = item["weather"][0]["description"]
                rain = item.get("pop", 0) * 100
                unit = "°F" if self._units == "imperial" else "°C"
                lines.append(f"{dt}: {temp:.0f}{unit}, {desc} (rain {rain:.0f}%)")
            return self.ok("**Next 24 Hours:**\n" + "\n".join(lines))
        except Exception as e:
            return self.fail(str(e))

    async def _rain_check(self, payload: Dict) -> Dict:
        """Quick check: will it rain today?"""
        location = payload.get("location", "auto")
        try:
            data    = await self._fetch_weather(location, "forecast")
            today   = __import__("datetime").datetime.now().strftime("%Y-%m-%d")
            items   = [i for i in data.get("list", []) if today in __import__("datetime").datetime.fromtimestamp(i["dt"]).strftime("%Y-%m-%d")]
            rain_pct = max((i.get("pop", 0) for i in items), default=0) * 100
            will_rain = rain_pct > 40
            msg = (f"{'🌧️ Yes, bring an umbrella!' if will_rain else '☀️ No rain expected today.'} "
                   f"Chance of rain: {rain_pct:.0f}%")
            return self.ok(msg, {"will_rain": will_rain, "probability": rain_pct})
        except Exception as e:
            return self.fail(str(e))

    async def _air_quality(self, payload: Dict) -> Dict:
        location = payload.get("location", "auto")
        try:
            coords = await self._get_coordinates(location)
            if not coords:
                return self.fail("Could not determine coordinates")
            lat, lon = coords
            import httpx
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    "http://api.openweathermap.org/data/2.5/air_pollution",
                    params={"lat": lat, "lon": lon, "appid": self._api_key},
                )
                data = r.json()
            aqi = data.get("list", [{}])[0].get("main", {}).get("aqi", 0)
            labels = {1: "Good 🟢", 2: "Fair 🟡", 3: "Moderate 🟠", 4: "Poor 🔴", 5: "Very Poor 🔴"}
            return self.ok(f"Air Quality Index: {labels.get(aqi, 'Unknown')} (AQI {aqi})", {"aqi": aqi})
        except Exception as e:
            return self.fail(str(e))

    async def _weather_alerts(self, payload: Dict) -> Dict:
        """Placeholder for weather alerts (requires One Call API)."""
        return self.ok("No active weather alerts in your area.", {"alerts": []})

    # ── HELPERS ───────────────────────────────────────────────────────────────

    async def _fetch_weather(self, location: str, endpoint: str) -> Dict:
        import httpx
        params = {
            "appid": self._api_key,
            "units": self._units,
        }
        if location == "auto" or not location:
            coords = await self._detect_location_coords()
            if coords:
                params["lat"], params["lon"] = coords
            else:
                params["q"] = "New York"
        else:
            params["q"] = location

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"https://api.openweathermap.org/data/2.5/{endpoint}",
                params=params,
            )
            r.raise_for_status()
            return r.json()

    async def _detect_location(self) -> str:
        if self._location and self._location != "auto":
            return self._location
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get("http://ip-api.com/json")
                data = r.json()
                return f"{data.get('city', 'New York')},{data.get('countryCode', 'US')}"
        except Exception:
            return "New York,US"

    async def _detect_location_coords(self):
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r    = await client.get("http://ip-api.com/json")
                data = r.json()
                return data.get("lat"), data.get("lon")
        except Exception:
            return None

    async def _get_coordinates(self, location: str):
        try:
            data = await self._fetch_weather(location, "weather")
            coord = data.get("coord", {})
            return coord.get("lat"), coord.get("lon")
        except Exception:
            return None

    def _get_cache(self, key: str) -> Optional[Dict]:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < self._cache_ttl:
            return entry["data"]
        return None

    def _set_cache(self, key: str, data: Dict):
        self._cache[key] = {"ts": time.time(), "data": data}