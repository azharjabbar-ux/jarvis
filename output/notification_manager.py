"""Notification Manager — System notifications and alerts"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — NOTIFICATION MANAGER                             ║
║                output/notification_manager.py                                ║
║                                                                              ║
║  Cross-platform desktop notifications, urgency levels, DND scheduling,      ║
║  sound alerts, notification history, and badge management.                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.NotificationManager")

SYSTEM = platform.system()


@dataclass
class Notification:
    """A single JARVIS notification."""
    title: str
    message: str
    urgency: str = "normal"         # low | normal | high | critical
    category: str = "general"       # health | productivity | security | system | reminder
    sound: bool = True
    persistent: bool = False
    action_label: str = ""
    action_callback: str = ""       # event topic to fire on action click
    icon: str = ""
    timestamp: float = field(default_factory=time.time)
    delivered: bool = False
    notification_id: str = field(default_factory=lambda: str(int(time.time() * 1000)))


class NotificationManager:
    """
    Cross-platform notification delivery.

    Platforms:
    - Windows: win10toast / plyer / ctypes
    - macOS:   osascript / terminal-notifier / plyer
    - Linux:   notify-send / plyer

    Features:
    - Urgency levels (low, normal, high, critical)
    - Do Not Disturb scheduling
    - Sound alerts with custom audio files
    - Notification history (last 200)
    - Badge count management
    - Rate limiting (max 1 per category per 30s)
    - Async non-blocking delivery
    """

    def __init__(
        self,
        sound_dir: str = "assets/sounds",
        dnd_start: str = "22:00",
        dnd_end: str   = "07:00",
    ):
        self.sound_dir    = sound_dir
        self.dnd_start    = dnd_start
        self.dnd_end      = dnd_end
        self._history: List[Notification] = []
        self._history_max = 200
        self._badge_count = 0
        self._dnd_enabled = False
        self._rate_limits: Dict[str, float] = {}   # category → last_delivered
        self._rate_interval = 30.0
        self._backend     = None
        self._stats = {"delivered": 0, "skipped_dnd": 0, "skipped_rate": 0, "errors": 0}

    async def initialize(self):
        self._backend = self._select_backend()
        logger.info(f"NotificationManager ready | backend={self._backend} dnd={self.dnd_start}-{self.dnd_end}")

    def _select_backend(self) -> str:
        try:
            from plyer import notification
            return "plyer"
        except ImportError:
            pass
        if SYSTEM == "Windows":
            try:
                from win10toast import ToastNotifier
                return "win10toast"
            except ImportError:
                pass
            return "ctypes_win"
        elif SYSTEM == "Darwin":
            return "osascript"
        else:
            return "notify_send"

    # ── PUBLIC NOTIFY ─────────────────────────────────────────────────────────

    def notify(
        self,
        title: str,
        message: str,
        urgency: str  = "normal",
        category: str = "general",
        sound: bool   = True,
        urgent: bool  = False,
        icon: str     = "",
    ) -> bool:
        """
        Send a desktop notification.
        Returns True if delivered, False if suppressed.
        """
        if urgent:
            urgency = "critical"

        notif = Notification(
            title=title, message=message,
            urgency=urgency, category=category,
            sound=sound, icon=icon,
        )

        # DND check (skip low/normal in DND, always deliver critical)
        if self._is_dnd() and urgency in ("low", "normal"):
            self._stats["skipped_dnd"] += 1
            logger.debug(f"Notification suppressed (DND): {title}")
            return False

        # Rate limiting per category (skip low urgency duplicates)
        if urgency == "low":
            now  = time.time()
            last = self._rate_limits.get(category, 0)
            if (now - last) < self._rate_interval:
                self._stats["skipped_rate"] += 1
                return False
            self._rate_limits[category] = now

        # Deliver
        success = self._deliver(notif)
        if success:
            notif.delivered = True
            self._badge_count += 1
            self._stats["delivered"] += 1

        # Add to history
        self._history.append(notif)
        if len(self._history) > self._history_max:
            self._history.pop(0)

        # Sound
        if sound and success:
            self._play_sound(urgency)

        return success

    async def notify_async(self, title: str, message: str, **kwargs) -> bool:
        """Async wrapper for notify."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.notify(title, message, **kwargs))

    # ── DELIVERY BACKENDS ─────────────────────────────────────────────────────

    def _deliver(self, notif: Notification) -> bool:
        try:
            if self._backend == "plyer":
                return self._deliver_plyer(notif)
            elif self._backend == "win10toast":
                return self._deliver_win10toast(notif)
            elif self._backend == "osascript":
                return self._deliver_osascript(notif)
            elif self._backend == "notify_send":
                return self._deliver_notify_send(notif)
            elif self._backend == "ctypes_win":
                return self._deliver_ctypes(notif)
        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Notification delivery failed: {e}")
            print(f"\n🔔 [{notif.urgency.upper()}] {notif.title}: {notif.message}\n")
            return True   # Still log as delivered (console fallback)
        return False

    def _deliver_plyer(self, notif: Notification) -> bool:
        from plyer import notification as plyer_notif
        icon_path = notif.icon or os.path.join("assets", "icons", "jarvis_tray.png")
        timeout   = 0 if notif.persistent else {"low": 3, "normal": 5, "high": 8, "critical": 0}.get(notif.urgency, 5)
        plyer_notif.notify(
            title=notif.title,
            message=notif.message,
            app_name="JARVIS",
            app_icon=icon_path if os.path.exists(icon_path) else "",
            timeout=timeout,
        )
        return True

    def _deliver_win10toast(self, notif: Notification) -> bool:
        from win10toast import ToastNotifier
        toaster = ToastNotifier()
        toaster.show_toast(
            notif.title, notif.message,
            duration=5,
            threaded=True,
        )
        return True

    def _deliver_osascript(self, notif: Notification) -> bool:
        import subprocess
        script = f'display notification "{notif.message}" with title "{notif.title}"'
        if notif.urgency == "critical":
            script += ' sound name "Glass"'
        subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)
        return True

    def _deliver_notify_send(self, notif: Notification) -> bool:
        import subprocess
        urgency_map = {"low": "low", "normal": "normal", "high": "critical", "critical": "critical"}
        urgency = urgency_map.get(notif.urgency, "normal")
        icon    = notif.icon or "dialog-information"
        subprocess.run(
            ["notify-send", "-u", urgency, "-i", icon, notif.title, notif.message],
            capture_output=True, timeout=5,
        )
        return True

    def _deliver_ctypes(self, notif: Notification) -> bool:
        """Windows MessageBox fallback."""
        import ctypes
        if notif.urgency == "critical":
            ctypes.windll.user32.MessageBoxW(0, notif.message, notif.title, 0x40)
        return True

    # ── SOUND ─────────────────────────────────────────────────────────────────

    def _play_sound(self, urgency: str):
        sound_file = {
            "critical": os.path.join(self.sound_dir, "alert.wav"),
            "high":     os.path.join(self.sound_dir, "alert.wav"),
            "normal":   os.path.join(self.sound_dir, "notify.wav"),
            "low":      "",
        }.get(urgency, "")

        if not sound_file or not os.path.exists(sound_file):
            return

        try:
            import threading
            def _play():
                try:
                    import pygame
                    pygame.mixer.init()
                    pygame.mixer.Sound(sound_file).play()
                except ImportError:
                    try:
                        import playsound
                        playsound.playsound(sound_file, block=False)
                    except Exception:
                        pass
            threading.Thread(target=_play, daemon=True).start()
        except Exception as e:
            logger.debug(f"Sound playback error: {e}")

    # ── DND ───────────────────────────────────────────────────────────────────

    def _is_dnd(self) -> bool:
        if self._dnd_enabled:
            return True
        try:
            now   = datetime.now()
            start = datetime.strptime(self.dnd_start, "%H:%M").replace(year=now.year, month=now.month, day=now.day)
            end   = datetime.strptime(self.dnd_end, "%H:%M").replace(year=now.year, month=now.month, day=now.day)
            if start > end:   # crosses midnight
                return now >= start or now <= end
            return start <= now <= end
        except Exception:
            return False

    def enable_dnd(self):
        self._dnd_enabled = True
        logger.info("Do Not Disturb enabled")

    def disable_dnd(self):
        self._dnd_enabled = False
        logger.info("Do Not Disturb disabled")

    # ── HISTORY & BADGE ───────────────────────────────────────────────────────

    def get_history(self, limit: int = 20, category: str = None) -> List[Dict]:
        history = list(reversed(self._history))
        if category:
            history = [n for n in history if n.category == category]
        return [
            {"title": n.title, "message": n.message, "urgency": n.urgency,
             "category": n.category, "time": datetime.fromtimestamp(n.timestamp).strftime("%H:%M")}
            for n in history[:limit]
        ]

    def clear_badge(self):
        self._badge_count = 0

    def get_badge_count(self) -> int:
        return self._badge_count

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "backend": self._backend,
            "history_count": len(self._history),
            "badge_count": self._badge_count,
            "dnd_active": self._is_dnd(),
        }

    def __repr__(self):
        return f"<NotificationManager backend={self._backend} delivered={self._stats['delivered']}>"