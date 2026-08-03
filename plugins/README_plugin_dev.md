# JARVIS Plugin Development Guide

Create a class inheriting BasePlugin and place in this folder.
# JARVIS Plugin Development Guide

## Quick Start

Create a new Python file in `plugins/` and inherit from `BasePlugin`:

```python
from plugins.plugin_loader import BasePlugin
from typing import Any, Dict, List

class MyPlugin(BasePlugin):
    name        = "my_plugin"        # unique identifier
    version     = "1.0.0"
    description = "What this plugin does"
    author      = "Your Name"
    requires    = ["requests"]       # pip packages needed

    async def initialize(self) -> bool:
        # Setup: connect to API, load config, etc.
        # Return True = success, False = disabled
        return True

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if action == "do_something":
            return self.ok("Done!", {"data": "value"})
        return self.fail(f"Unknown action: {action}")

    def get_commands(self) -> List[str]:
        # Voice/text phrases that route to this plugin
        return ["do something", "trigger my plugin"]
```

## Plugin Lifecycle

```
PluginLoader.load_all()
    → MyPlugin()
    → plugin.setup(master_brain, event_bus, memory, config)
    → plugin.initialize()           ← connect, auth, setup
         ↓
User: "do something"
    → PluginLoader.route_command()
    → plugin.execute("handle_command", {"text": "do something"})
         ↓
JARVIS shutdown
    → plugin.shutdown()             ← clean up resources
```

## Available JARVIS APIs in Plugins

```python
# Access JARVIS core from within your plugin:

# 1. LLM completion
response = await self.llm_complete("Summarize: {text}", max_tokens=200)

# 2. Memory
await self._memory.remember("user_preference", "dark mode")
results = await self._memory.recall("user preferences", limit=3)

# 3. Publish events
await self._event_bus.publish("plugin.my_plugin.alert",
    {"message": "Something happened!"}, source="my_plugin")

# 4. Config from config.yaml
api_key = self._config.get("api_key", "")
```

## Response Format

Always return a dict from `execute()`:

```python
# Success
return self.ok("Human-readable message", {"key": "data"})

# Failure
return self.fail("What went wrong")

# Custom
return {
    "success": True,
    "text": "Displayed to user",
    "speak": "Spoken by TTS (optional, shorter)",
    "data": {"any": "structured data"},
    "actions": [{"type": "open_url", "url": "https://..."}],
    "plugin": self.name,
}
```

## Event Subscription

```python
async def on_event(self, event_type: str, data: dict):
    if event_type == "user.emotion":
        emotion = data.get("emotion")
        if emotion == "happy":
            await self.execute("play_happy_playlist", {})
    elif event_type == "ambient.phone_ring":
        # Phone ring detected by ambient listener
        await self._notify_user("Your phone is ringing!")
```

## Configuration

Add plugin settings to `config.yaml`:
```yaml
plugins:
  my_plugin:
    api_key: "from_env"
    timeout: 30
    feature_flag: true
```

Access in plugin:
```python
self._config.get("timeout", 30)
```

Sensitive data in `.env`:
```
MY_PLUGIN_API_KEY=your_secret_key
```

## Best Practices

1. **Always handle exceptions** — wrap external API calls in try/except
2. **Cache API responses** — store with TTL to avoid rate limits
3. **Check credentials** — return `False` from `initialize()` if not configured
4. **Use `requires`** — list all pip dependencies for auto-detection
5. **Keep `get_commands()` specific** — avoid overly generic phrases
6. **Log appropriately** — use `self.logger.info/warning/error`
7. **Async everything** — use `asyncio.get_event_loop().run_in_executor()` for blocking calls

## File Location

Place your plugin file in: `plugins/my_plugin.py`

JARVIS will auto-discover it on startup. No registration needed.

## Example: Weather Lookup Plugin (Minimal)

```python
import os
from plugins.plugin_loader import BasePlugin

class WeatherLite(BasePlugin):
    name    = "weather_lite"
    requires = ["httpx"]

    async def initialize(self) -> bool:
        self._key = os.getenv("OPENWEATHER_API_KEY", "")
        return bool(self._key)

    async def execute(self, action, payload):
        city = payload.get("query", "London")
        try:
            import httpx
            async with httpx.AsyncClient() as c:
                r = await c.get(
                    "https://api.openweathermap.org/data/2.5/weather",
                    params={"q": city, "appid": self._key, "units": "imperial"}
                )
                d = r.json()
            temp = d["main"]["temp"]
            return self.ok(f"{city}: {temp}°F")
        except Exception as e:
            return self.fail(str(e))

    def get_commands(self):
        return ["weather in", "temperature in"]
```

---
*JARVIS Plugin SDK v2.0 | For questions, see the JARVIS GitHub repository.*