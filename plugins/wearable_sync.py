"""Wearable Sync — Fitbit/Garmin/Apple Watch data"""
"""JARVIS — Wearable Sync Plugin | plugins/wearable_sync.py
Sync health data from Fitbit, Garmin, Apple Watch, and other wearables.
"""
import asyncio, json, logging, os, time
from typing import Any, Dict, List, Optional
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.WearableSync")


class WearableSyncPlugin(BasePlugin):
    name        = "wearable"
    version     = "2.0.0"
    description = "Sync health data from Fitbit, Garmin, Apple Watch — steps, heart rate, sleep"
    author      = "JARVIS Core"
    requires    = ["httpx"]

    def __init__(self):
        super().__init__()
        self._provider       = os.getenv("WEARABLE_PROVIDER", "fitbit").lower()
        self._fitbit_token   = os.getenv("FITBIT_ACCESS_TOKEN", "")
        self._fitbit_client  = os.getenv("FITBIT_CLIENT_ID", "")
        self._fitbit_secret  = os.getenv("FITBIT_CLIENT_SECRET", "")
        self._garmin_email   = os.getenv("GARMIN_EMAIL", "")
        self._garmin_pass    = os.getenv("GARMIN_PASSWORD", "")
        self._health_data: Dict = {}
        self._last_sync      = 0.0
        self._sync_interval  = 300   # 5 minutes

    async def initialize(self) -> bool:
        if not self._fitbit_token and not self._garmin_email:
            logger.info("Wearable: no credentials configured")
            return False
        logger.info(f"WearableSync ready | provider={self._provider} ✅")
        return True

    def get_commands(self) -> List[str]:
        return ["steps today", "heart rate", "sleep data", "calories burned",
                "active minutes", "my health data", "fitness summary",
                "how did i sleep", "heart rate zones", "weekly steps"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        handlers = {
            "steps":        self._get_steps,
            "heart_rate":   self._get_heart_rate,
            "sleep":        self._get_sleep,
            "calories":     self._get_calories,
            "summary":      self._get_daily_summary,
            "weekly":       self._get_weekly_summary,
            "sync":         self._sync_all,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if "step" in text:      return await self._get_steps(payload)
        if "heart" in text:     return await self._get_heart_rate(payload)
        if "sleep" in text:     return await self._get_sleep(payload)
        if "calorie" in text:   return await self._get_calories(payload)
        if "week" in text:      return await self._get_weekly_summary(payload)
        return await self._get_daily_summary(payload)

    async def _sync_all(self, payload: Dict = None) -> Dict:
        """Sync all data from wearable."""
        if self._provider == "fitbit":
            await self._sync_fitbit()
        elif self._provider == "garmin":
            await self._sync_garmin()
        self._last_sync = time.time()
        return self.ok(f"✅ Wearable data synced from {self._provider}")

    async def _sync_fitbit(self):
        if not self._fitbit_token:
            return
        try:
            import httpx
            headers = {"Authorization": f"Bearer {self._fitbit_token}"}
            async with httpx.AsyncClient(timeout=15) as client:
                # Activity summary
                r = await client.get(
                    "https://api.fitbit.com/1/user/-/activities/date/today.json",
                    headers=headers
                )
                if r.status_code == 200:
                    data = r.json()
                    summary = data.get("summary", {})
                    self._health_data["steps"]          = summary.get("steps", 0)
                    self._health_data["calories"]        = summary.get("caloriesOut", 0)
                    self._health_data["active_minutes"]  = summary.get("fairlyActiveMinutes", 0) + summary.get("veryActiveMinutes", 0)
                    self._health_data["distance_km"]     = summary.get("distances", [{}])[0].get("distance", 0)

                # Heart rate
                r = await client.get(
                    "https://api.fitbit.com/1/user/-/activities/heart/date/today/1d.json",
                    headers=headers
                )
                if r.status_code == 200:
                    data = r.json()
                    hr_data = data.get("activities-heart", [{}])[0].get("value", {})
                    self._health_data["resting_hr"]  = hr_data.get("restingHeartRate", 0)
                    self._health_data["hr_zones"]    = hr_data.get("heartRateZones", [])

                # Sleep
                r = await client.get(
                    "https://api.fitbit.com/1.2/user/-/sleep/date/today.json",
                    headers=headers
                )
                if r.status_code == 200:
                    data = r.json()
                    summary = data.get("summary", {})
                    self._health_data["sleep_minutes"] = summary.get("totalMinutesAsleep", 0)
                    self._health_data["sleep_efficiency"] = summary.get("efficiency", 0)

        except Exception as e:
            logger.warning(f"Fitbit sync error: {e}")

    async def _sync_garmin(self):
        """Sync via garminconnect library."""
        try:
            import garminconnect
            garmin = garminconnect.Garmin(self._garmin_email, self._garmin_pass)
            loop   = asyncio.get_event_loop()
            await loop.run_in_executor(None, garmin.login)
            stats  = await loop.run_in_executor(None, lambda: garmin.get_stats_and_body(
                __import__("datetime").date.today().isoformat()
            ))
            self._health_data["steps"]     = stats.get("totalSteps", 0)
            self._health_data["calories"]  = stats.get("totalKilocalories", 0)
            self._health_data["resting_hr"] = stats.get("restingHeartRate", 0)
        except ImportError:
            logger.debug("garminconnect not installed")
        except Exception as e:
            logger.warning(f"Garmin sync error: {e}")

    async def _ensure_synced(self):
        if (time.time() - self._last_sync) > self._sync_interval:
            await self._sync_all()

    async def _get_steps(self, payload: Dict) -> Dict:
        await self._ensure_synced()
        steps = self._health_data.get("steps", 0)
        goal  = int(os.getenv("STEPS_GOAL", "10000"))
        pct   = int(steps / goal * 100)
        emoji = "🏆" if pct >= 100 else "🚶" if pct >= 50 else "🐢"
        return self.ok(
            f"{emoji} **Steps Today: {steps:,}** / {goal:,} ({pct}%)\n"
            f"{'Goal reached! 🎉' if pct >= 100 else f'{goal - steps:,} steps remaining'}",
            {"steps": steps, "goal": goal, "percent": pct},
        )

    async def _get_heart_rate(self, payload: Dict) -> Dict:
        await self._ensure_synced()
        rhr   = self._health_data.get("resting_hr", 0)
        zones = self._health_data.get("hr_zones", [])
        if not rhr:
            return self.ok("No heart rate data available. Check wearable sync.")
        status = "Excellent ❤️" if rhr < 60 else "Good 💚" if rhr < 70 else "Average 💛" if rhr < 80 else "High 🔴"
        text   = f"❤️ **Resting Heart Rate: {rhr} BPM** — {status}"
        if zones:
            for zone in zones[:3]:
                text += f"\n{zone.get('name','')}: {zone.get('minutes', 0)} min"
        return self.ok(text, {"resting_hr": rhr, "zones": zones})

    async def _get_sleep(self, payload: Dict) -> Dict:
        await self._ensure_synced()
        sleep_min  = self._health_data.get("sleep_minutes", 0)
        efficiency = self._health_data.get("sleep_efficiency", 0)
        hours      = sleep_min // 60
        minutes    = sleep_min % 60
        quality    = "Excellent 😴" if hours >= 8 else "Good 😊" if hours >= 7 else "Fair 😐" if hours >= 6 else "Poor 😵"
        return self.ok(
            f"😴 **Last Night's Sleep: {hours}h {minutes}m** — {quality}\n"
            f"Efficiency: {efficiency}% | {'Well rested!' if hours >= 7 else 'Try to get more sleep tonight.'}",
            {"sleep_hours": hours + minutes/60, "efficiency": efficiency},
        )

    async def _get_calories(self, payload: Dict) -> Dict:
        await self._ensure_synced()
        calories = self._health_data.get("calories", 0)
        active   = self._health_data.get("active_minutes", 0)
        return self.ok(
            f"🔥 **Calories Burned: {calories:,}** | Active: {active} minutes",
            {"calories": calories, "active_minutes": active},
        )

    async def _get_daily_summary(self, payload: Dict) -> Dict:
        await self._ensure_synced()
        if not self._health_data:
            return self.ok("No wearable data available. Configure your device credentials in .env")
        lines = [
            "**📊 Daily Health Summary:**",
            f"🚶 Steps: {self._health_data.get('steps', 0):,}",
            f"❤️  Heart Rate: {self._health_data.get('resting_hr', 0)} BPM resting",
            f"😴 Sleep: {self._health_data.get('sleep_minutes', 0) // 60}h {self._health_data.get('sleep_minutes', 0) % 60}m",
            f"🔥 Calories: {self._health_data.get('calories', 0):,}",
            f"⚡ Active: {self._health_data.get('active_minutes', 0)} minutes",
        ]
        return self.ok("\n".join(lines), self._health_data.copy())

    async def _get_weekly_summary(self, payload: Dict) -> Dict:
        return self.ok("Weekly wearable summary requires extended API access. Check your Fitbit/Garmin app.",
                       {"provider": self._provider})

    async def get_status(self) -> Dict:
        status = await super().get_status()
        status["provider"]  = self._provider
        status["last_sync"] = time.strftime("%H:%M:%S", time.localtime(self._last_sync)) if self._last_sync else "never"
        status["data_keys"] = list(self._health_data.keys())
        return status