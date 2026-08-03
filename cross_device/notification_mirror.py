"""Notification Mirror — Mirror phone notifications to PC"""
"""JARVIS — Notification Mirror | cross_device/notification_mirror.py
Mirror phone notifications to PC and PC notifications to phone bidirectionally.
"""
import asyncio, json, logging, os, time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
logger = logging.getLogger("JARVIS.NotificationMirror")


@dataclass
class MirroredNotification:
    source: str          # "phone" | "pc"
    app: str
    title: str
    body: str
    icon: str = ""
    action_url: str = ""
    is_dismissible: bool = True
    timestamp: float = field(default_factory=time.time)
    mirrored: bool = False
    dismissed: bool = False

    def to_dict(self) -> dict:
        return {"source": self.source, "app": self.app, "title": self.title,
                "body": self.body, "mirrored": self.mirrored, "ts": self.timestamp}


class NotificationMirror:
    """
    Bidirectional notification mirroring between PC and phone.

    PC → Phone: JARVIS alerts, reminders, system notifications
    Phone → PC: WhatsApp, calls, SMS, app alerts

    Features:
    - Smart filtering (silence unwanted app notifications)
    - Priority-based routing (urgent → immediate, low → batched)
    - Do Not Disturb respect
    - Notification history
    - Auto-respond to simple messages
    - Call alert integration
    """

    def __init__(self, phone_bridge=None, notification_manager=None, event_bus=None):
        self.phone_bridge       = phone_bridge
        self.notif_manager      = notification_manager
        self.event_bus          = event_bus
        self._history: List[MirroredNotification] = []
        self._filter_rules: Dict[str, bool] = {}   # app_name → mirror_enabled
        self._dnd_active        = False
        self._active_call       = None
        self._stats = {"mirrored_to_phone": 0, "mirrored_to_pc": 0, "filtered": 0}

        # Default filter rules (what to mirror to PC)
        self._pc_mirror_apps = {
            "WhatsApp": True, "Messages": True, "Phone": True,
            "Signal": True, "Telegram": True, "Gmail": True,
            "Calendar": True, "Slack": True, "Discord": True,
        }
        # Never mirror these (too noisy)
        self._blocked_apps = {"Battery", "Location", "System", "Android System",
                              "Google Play", "Package installer"}

    async def initialize(self):
        """Set up listeners for incoming phone notifications."""
        if self.phone_bridge:
            self.phone_bridge.on("notification", self._handle_phone_notification)
            self.phone_bridge.on("call",         self._handle_incoming_call)
        if self.event_bus:
            self.event_bus.subscribe("jarvis.*",  self._handle_jarvis_event, "NotifMirror")
        logger.info("NotificationMirror ready")

    # ── PC → PHONE ────────────────────────────────────────────────────────────

    async def mirror_to_phone(self, title: str, body: str, app: str = "JARVIS",
                               priority: int = 0, url: str = "") -> bool:
        """Mirror a PC notification to phone."""
        if self._dnd_active and priority < 2:
            return False
        if not self.phone_bridge or not self.phone_bridge.is_connected():
            return False

        notif   = MirroredNotification("pc", app, title, body, action_url=url)
        success = await self.phone_bridge.send_notification(title, body, url=url, priority=priority)
        notif.mirrored = success

        if success:
            self._stats["mirrored_to_phone"] += 1
            self._history.append(notif)
            self._trim_history()
        return success

    async def mirror_jarvis_alert(self, message: str, urgency: str = "normal") -> bool:
        """Mirror a JARVIS alert to phone."""
        priority_map = {"low": -1, "normal": 0, "high": 1, "critical": 2}
        priority     = priority_map.get(urgency, 0)
        return await self.mirror_to_phone("JARVIS Alert", message, priority=priority)

    # ── PHONE → PC ────────────────────────────────────────────────────────────

    async def _handle_phone_notification(self, msg):
        """Handle an incoming notification from the phone."""
        metadata = getattr(msg, 'metadata', {}) if hasattr(msg, 'metadata') else {}
        app      = metadata.get("app", metadata.get("from", "Phone"))
        title    = metadata.get("title", "Phone Notification")
        body     = getattr(msg, 'content', str(msg))

        # Filter check
        if not self._should_mirror_to_pc(app):
            self._stats["filtered"] += 1
            return

        # DND check
        if self._dnd_active:
            return

        notif = MirroredNotification("phone", app, title, body)

        # Show on PC
        if self.notif_manager:
            self.notif_manager.notify(
                title=f"📱 {app}: {title}",
                message=body,
                category="phone_notification",
                urgency="normal",
            )
        notif.mirrored = True
        self._stats["mirrored_to_pc"] += 1
        self._history.append(notif)
        self._trim_history()

        # Fire event for JARVIS to handle
        if self.event_bus:
            await self.event_bus.publish("phone.notification_received",
                                          notif.to_dict(), source="NotifMirror")

    async def _handle_incoming_call(self, msg):
        """Handle incoming phone call notification."""
        metadata     = getattr(msg, 'metadata', {}) if hasattr(msg, 'metadata') else {}
        caller       = metadata.get("caller", "Unknown")
        self._active_call = {"caller": caller, "start": time.time()}

        if self.notif_manager:
            self.notif_manager.notify(
                title=f"📞 Incoming Call: {caller}",
                message="Your phone is ringing!",
                urgency="critical", sound=True,
            )
        if self.event_bus:
            await self.event_bus.publish("phone.incoming_call",
                                          {"caller": caller}, source="NotifMirror")

    async def _handle_jarvis_event(self, event):
        """Mirror important JARVIS events back to phone."""
        topic = getattr(event, 'topic', '')
        data  = getattr(event, 'data', {}) if hasattr(event, 'data') else {}
        # Mirror security events
        if "security" in topic and "threat" in topic:
            await self.mirror_to_phone(
                "⚠️ JARVIS Security Alert",
                data.get("action", "Security event detected"),
                priority=2,
            )

    # ── FILTER MANAGEMENT ─────────────────────────────────────────────────────

    def _should_mirror_to_pc(self, app: str) -> bool:
        if app in self._blocked_apps:
            return False
        if app in self._filter_rules:
            return self._filter_rules[app]
        return app in self._pc_mirror_apps and self._pc_mirror_apps[app]

    def set_app_filter(self, app: str, enabled: bool):
        self._filter_rules[app] = enabled

    def enable_dnd(self):
        self._dnd_active = True
        logger.info("NotificationMirror: DND enabled")

    def disable_dnd(self):
        self._dnd_active = False

    def get_history(self, limit: int = 20) -> List[Dict]:
        return [n.to_dict() for n in reversed(self._history[-limit:])]

    def _trim_history(self, max_size: int = 500):
        if len(self._history) > max_size:
            self._history = self._history[-400:]

    def get_stats(self) -> dict:
        return {**self._stats, "history": len(self._history), "dnd": self._dnd_active}

    def __repr__(self):
        return f"<NotificationMirror mirrored={self._stats['mirrored_to_phone']+self._stats['mirrored_to_pc']}>"