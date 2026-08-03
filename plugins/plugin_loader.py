"""Plugin Loader — Dynamic plugin discovery and loading"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — PLUGIN LOADER                                    ║
║                plugins/plugin_loader.py                                      ║
║                                                                              ║
║  Dynamic plugin discovery, loading, lifecycle management, and hot-reload.   ║
║  All JARVIS plugins inherit from BasePlugin and register here.              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import importlib
import importlib.util
import inspect
import logging
import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("JARVIS.PluginLoader")


# ══════════════════════════════════════════════════════════════════════════════
#  BASE PLUGIN
# ══════════════════════════════════════════════════════════════════════════════

class BasePlugin(ABC):
    """
    Abstract base class for all JARVIS plugins.

    Every plugin must:
    - Define: name, version, description, author
    - Implement: initialize(), execute(), shutdown()
    - Optionally: get_commands(), on_event(), get_status()

    Plugin lifecycle:
    1. Discovered by PluginLoader (file scan or explicit registration)
    2. initialize() called on JARVIS startup
    3. execute() called when user command matches plugin's commands
    4. on_event() called for subscribed events
    5. shutdown() called on JARVIS exit
    """

    # Plugin metadata (override in subclass)
    name: str        = "unnamed"
    version: str     = "1.0.0"
    description: str = "A JARVIS plugin"
    author: str      = "Unknown"
    requires: List[str] = []         # pip package dependencies
    enabled: bool    = True

    def __init__(self):
        self._master_brain  = None
        self._event_bus     = None
        self._memory        = None
        self._config: Dict  = {}
        self._initialized   = False
        self._stats = {"calls": 0, "errors": 0}
        self.logger = logging.getLogger(f"JARVIS.Plugin.{self.__class__.__name__}")

    def setup(self, master_brain=None, event_bus=None, memory=None, config: Dict = None):
        """Called by PluginLoader to inject JARVIS dependencies."""
        self._master_brain = master_brain
        self._event_bus    = event_bus
        self._memory       = memory
        self._config       = config or {}

    @abstractmethod
    async def initialize(self) -> bool:
        """Initialize the plugin. Return True on success."""
        pass

    @abstractmethod
    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a plugin action. Return result dict."""
        pass

    async def shutdown(self):
        """Clean up plugin resources."""
        self.logger.debug(f"Plugin [{self.name}] shutting down")

    def get_commands(self) -> List[str]:
        """Return list of voice/text commands this plugin handles."""
        return []

    async def on_event(self, event_type: str, data: Dict[str, Any]):
        """Handle JARVIS system events. Override to subscribe."""
        pass

    async def get_status(self) -> Dict[str, Any]:
        """Return plugin health status."""
        return {"plugin": self.name, "version": self.version,
                "initialized": self._initialized, "stats": self._stats}

    def ok(self, text: str = "", data: Dict = None) -> Dict:
        return {"success": True, "text": text, "data": data or {}, "plugin": self.name}

    def fail(self, error: str) -> Dict:
        self._stats["errors"] += 1
        return {"success": False, "error": error, "plugin": self.name}

    def __repr__(self):
        return f"<Plugin:{self.name} v{self.version} init={self._initialized}>"


# ══════════════════════════════════════════════════════════════════════════════
#  PLUGIN REGISTRY ENTRY
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PluginEntry:
    name: str
    plugin: BasePlugin
    module_path: str = ""
    loaded_at: float = field(default_factory=time.time)
    enabled: bool = True
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.plugin.version,
            "description": self.plugin.description,
            "author": self.plugin.author,
            "enabled": self.enabled,
            "initialized": self.plugin._initialized,
            "commands": self.plugin.get_commands(),
            "error": self.error,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  PLUGIN LOADER
# ══════════════════════════════════════════════════════════════════════════════

class PluginLoader:
    """
    Dynamic JARVIS plugin system.

    Features:
    - Auto-discover plugins in plugins/ directory
    - Load/unload/reload plugins at runtime (hot-reload)
    - Dependency checking (pip packages)
    - Event routing to subscribed plugins
    - Command matching from user input
    - Plugin health monitoring
    - Configuration injection from config.yaml
    """

    def __init__(
        self,
        master_brain=None,
        event_bus=None,
        memory=None,
        plugins_dir: str = "plugins",
        auto_load: bool = True,
        enabled_plugins: List[str] = None,
        disabled_plugins: List[str] = None,
    ):
        self.master_brain    = master_brain
        self.event_bus       = event_bus
        self.memory          = memory
        self.plugins_dir     = plugins_dir
        self.auto_load       = auto_load
        self.enabled_plugins = set(enabled_plugins or [])
        self.disabled_plugins = set(disabled_plugins or [])
        self._registry: Dict[str, PluginEntry] = {}
        self._command_map: Dict[str, str] = {}   # command phrase → plugin name
        self._event_subscribers: Dict[str, List[str]] = {}  # event → [plugin_names]
        self._stats = {"loaded": 0, "failed": 0, "executed": 0}
        logger.info(f"PluginLoader initialized | dir={plugins_dir}")

    # ── LOADING ───────────────────────────────────────────────────────────────

    async def load_all(self):
        """Discover and load all plugins."""
        # Built-in plugins (always available)
        builtin_plugins = [
            "spotify_plugin", "smart_home", "weather_plugin",
            "smart_tv", "stock_tracker", "whatsapp_plugin",
            "telegram_plugin", "phone_sync", "wearable_sync",
        ]

        loaded = []
        for plugin_module in builtin_plugins:
            if plugin_module in self.disabled_plugins:
                logger.info(f"Plugin disabled: {plugin_module}")
                continue
            result = await self.load_plugin_by_module(plugin_module)
            if result:
                loaded.append(plugin_module)

        # Auto-discover external plugins
        if self.auto_load:
            await self._discover_external_plugins()

        logger.info(f"Plugins loaded: {len(loaded)}/{len(builtin_plugins)} | total={len(self._registry)}")
        return self._registry

    async def load_plugin_by_module(self, module_name: str, config: Dict = None) -> bool:
        """Load a specific plugin by module name."""
        try:
            module = importlib.import_module(f"plugins.{module_name}")
            # Find the plugin class (subclass of BasePlugin)
            plugin_class = None
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (issubclass(obj, BasePlugin) and obj is not BasePlugin
                        and not inspect.isabstract(obj)):
                    plugin_class = obj
                    break

            if not plugin_class:
                logger.debug(f"No plugin class found in {module_name}")
                return False

            plugin = plugin_class()
            plugin.setup(
                master_brain=self.master_brain,
                event_bus=self.event_bus,
                memory=self.memory,
                config=config or {},
            )

            # Check dependencies
            missing = await self._check_dependencies(plugin)
            if missing:
                logger.warning(f"Plugin [{plugin.name}] missing deps: {missing}")
                # Continue loading but mark as limited

            # Initialize
            success = await plugin.initialize()
            plugin._initialized = success

            entry = PluginEntry(
                name=plugin.name,
                plugin=plugin,
                module_path=module_name,
                enabled=success,
            )
            self._registry[plugin.name] = entry

            if success:
                # Register commands
                for cmd in plugin.get_commands():
                    self._command_map[cmd.lower()] = plugin.name

                # Subscribe to events via event_bus
                if self.event_bus:
                    self.event_bus.subscribe(
                        f"plugin.{plugin.name}.*",
                        lambda e, p=plugin: asyncio.create_task(
                            p.on_event(e.topic, e.data)
                        ),
                        subscriber_name=f"Plugin:{plugin.name}",
                    )

                self._stats["loaded"] += 1
                logger.info(f"✅ Plugin loaded: [{plugin.name}] v{plugin.version}")
            else:
                self._stats["failed"] += 1
                logger.warning(f"⚠️  Plugin failed to initialize: [{plugin.name}]")

            return success

        except ImportError as e:
            logger.debug(f"Plugin module not found: {module_name} ({e})")
            return False
        except Exception as e:
            self._stats["failed"] += 1
            logger.error(f"Plugin load error [{module_name}]: {e}")
            return False

    async def _discover_external_plugins(self):
        """Scan plugins/ directory for additional plugin files."""
        if not os.path.exists(self.plugins_dir):
            return
        for fname in os.listdir(self.plugins_dir):
            if not fname.endswith(".py") or fname.startswith("_"):
                continue
            module_name = fname[:-3]
            if module_name in self._registry:
                continue
            if module_name in ("plugin_loader", "base_plugin"):
                continue
            await self.load_plugin_by_module(module_name)

    async def _check_dependencies(self, plugin: BasePlugin) -> List[str]:
        """Check if plugin's required packages are installed."""
        missing = []
        for req in plugin.requires:
            try:
                importlib.import_module(req.replace("-", "_"))
            except ImportError:
                missing.append(req)
        return missing

    # ── EXECUTION ─────────────────────────────────────────────────────────────

    async def execute(self, plugin_name: str, action: str, payload: Dict = None) -> Dict:
        """Execute a plugin action by name."""
        entry = self._registry.get(plugin_name)
        if not entry or not entry.enabled:
            return {"success": False, "error": f"Plugin not found or disabled: {plugin_name}"}

        self._stats["executed"] += 1
        try:
            return await entry.plugin.execute(action, payload or {})
        except Exception as e:
            logger.error(f"Plugin execution error [{plugin_name}.{action}]: {e}")
            return {"success": False, "error": str(e)}

    async def route_command(self, text: str) -> Optional[Dict]:
        """Route user text to matching plugin command."""
        text_lower = text.lower()
        for phrase, plugin_name in self._command_map.items():
            if phrase in text_lower:
                entry = self._registry.get(plugin_name)
                if entry and entry.enabled:
                    self._stats["executed"] += 1
                    return await entry.plugin.execute("handle_command", {"text": text})
        return None

    # ── MANAGEMENT ────────────────────────────────────────────────────────────

    async def reload_plugin(self, plugin_name: str) -> bool:
        """Hot-reload a plugin."""
        entry = self._registry.get(plugin_name)
        if not entry:
            return False
        await entry.plugin.shutdown()
        module_name = entry.module_path
        # Remove from sys.modules to force re-import
        for key in list(sys.modules.keys()):
            if module_name in key:
                del sys.modules[key]
        del self._registry[plugin_name]
        return await self.load_plugin_by_module(module_name)

    async def unload_plugin(self, plugin_name: str) -> bool:
        """Unload and shut down a plugin."""
        entry = self._registry.get(plugin_name)
        if not entry:
            return False
        await entry.plugin.shutdown()
        # Remove command registrations
        self._command_map = {k: v for k, v in self._command_map.items() if v != plugin_name}
        del self._registry[plugin_name]
        logger.info(f"Plugin unloaded: {plugin_name}")
        return True

    async def enable_plugin(self, plugin_name: str) -> bool:
        entry = self._registry.get(plugin_name)
        if entry:
            entry.enabled = True
            logger.info(f"Plugin enabled: {plugin_name}")
            return True
        return False

    async def disable_plugin(self, plugin_name: str) -> bool:
        entry = self._registry.get(plugin_name)
        if entry:
            entry.enabled = False
            logger.info(f"Plugin disabled: {plugin_name}")
            return True
        return False

    async def shutdown_all(self):
        """Shutdown all plugins gracefully."""
        for entry in self._registry.values():
            try:
                await entry.plugin.shutdown()
            except Exception as e:
                logger.debug(f"Shutdown error [{entry.name}]: {e}")
        logger.info("All plugins shut down")

    # ── STATUS ────────────────────────────────────────────────────────────────

    def list_plugins(self) -> List[Dict]:
        return [entry.to_dict() for entry in self._registry.values()]

    def get_plugin(self, name: str) -> Optional[BasePlugin]:
        entry = self._registry.get(name)
        return entry.plugin if entry else None

    def is_loaded(self, name: str) -> bool:
        entry = self._registry.get(name)
        return bool(entry and entry.enabled and entry.plugin._initialized)

    async def health_check_all(self) -> Dict[str, Dict]:
        results = {}
        for name, entry in self._registry.items():
            try:
                status = await entry.plugin.get_status()
                results[name] = status
            except Exception as e:
                results[name] = {"error": str(e)}
        return results

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "total_plugins": len(self._registry),
            "enabled_plugins": sum(1 for e in self._registry.values() if e.enabled),
            "registered_commands": len(self._command_map),
        }

    def __repr__(self):
        return f"<PluginLoader plugins={len(self._registry)} loaded={self._stats['loaded']}>"