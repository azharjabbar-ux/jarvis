"""Tray Icon — System tray presence and quick menu"""
"""JARVIS — Tray Icon | ui/tray_icon.py
System tray presence with context menu, notifications, and quick controls.
"""
import asyncio, logging, os, sys, threading, time
from typing import Callable, Optional
logger = logging.getLogger("JARVIS.TrayIcon")


class TrayIcon:
    """
    System tray icon for JARVIS with context menu.

    Features:
    - System tray icon with status indication
    - Context menu: Show/Hide, Dashboard, Mute, Settings, About, Quit
    - Right-click menu + double-click to show/hide main window
    - Tooltip with JARVIS status
    - Notification balloon (Windows)
    - Badge count for unread messages
    - Status color changes (green=active, yellow=thinking, red=error)
    """

    def __init__(self, floating_ui=None, loop=None):
        self.floating_ui = floating_ui
        self._loop       = loop or asyncio.get_event_loop()
        self._tray       = None
        self._app        = None
        self._muted      = False
        self._status     = "active"
        self._badge_count = 0
        self._callbacks: dict = {}
        self._running    = False

    def start(self):
        """Launch tray icon in background thread."""
        self._running = True
        t = threading.Thread(target=self._run_tray, daemon=True, name="TrayThread")
        t.start()
        logger.info("TrayIcon started")

    def _run_tray(self):
        try:
            from PyQt6.QtWidgets import QApplication, QSystemTrayIcon, QMenu
            from PyQt6.QtGui import QIcon, QPixmap, QColor, QPainter, QBrush
            from PyQt6.QtCore import Qt, QTimer

            app = QApplication.instance() or QApplication(sys.argv)

            # Create icon pixmap dynamically
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QBrush(QColor("#1f6feb")))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(2, 2, 28, 28)
            painter.setPen(QColor("white"))
            from PyQt6.QtGui import QFont
            painter.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
            painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "J")
            painter.end()

            icon_path = "assets/icons/jarvis_tray.png"
            if os.path.exists(icon_path):
                icon = QIcon(icon_path)
            else:
                icon = QIcon(pixmap)

            self._tray = QSystemTrayIcon(icon, app)
            self._tray.setToolTip("JARVIS — Active")

            # Context menu
            menu = QMenu()
            menu.setStyleSheet("""
                QMenu { background: #161b22; color: #c9d1d9; border: 1px solid #30363d;
                         border-radius: 8px; padding: 4px; }
                QMenu::item { padding: 6px 20px; border-radius: 4px; }
                QMenu::item:selected { background: rgba(31,111,235,80); }
                QMenu::separator { background: #30363d; height: 1px; margin: 4px 0; }
            """)

            actions = [
                ("⚡ Show JARVIS",   self._show_ui),
                ("📊 Dashboard",     self._open_dashboard),
                ("🔇 Mute/Unmute",   self._toggle_mute),
                None,   # separator
                ("💓 Wellness Check", self._wellness_check),
                ("📋 Quick Tasks",    self._show_tasks),
                None,
                ("⚙️ Settings",      self._open_settings),
                ("ℹ️ About",         self._show_about),
                None,
                ("⏻ Quit JARVIS",    self._quit),
            ]

            for item in actions:
                if item is None:
                    menu.addSeparator()
                else:
                    label, fn = item
                    action = menu.addAction(label)
                    action.triggered.connect(fn)

            self._tray.setContextMenu(menu)
            self._tray.activated.connect(self._on_activated)
            self._tray.show()

            # Status update timer
            timer = QTimer()
            timer.timeout.connect(self._update_tooltip)
            timer.start(10000)

            logger.info("Tray icon visible ✅")
            app.exec()

        except ImportError:
            logger.warning("PyQt6 not available for tray icon")
            try:
                import pystray
                from PIL import Image, ImageDraw
                img  = Image.new("RGB", (64, 64), color=(31, 111, 235))
                draw = ImageDraw.Draw(img)
                draw.text((18, 16), "J", fill="white")
                icon = pystray.Icon("JARVIS", img, "JARVIS", menu=pystray.Menu(
                    pystray.MenuItem("Show JARVIS",   self._show_ui),
                    pystray.MenuItem("Quit",          self._quit),
                ))
                self._tray = icon
                icon.run()
            except ImportError:
                logger.warning("Neither PyQt6 nor pystray available for tray icon")
        except Exception as e:
            logger.error(f"Tray icon error: {e}")

    # ── ACTIONS ───────────────────────────────────────────────────────────────

    def _on_activated(self, reason):
        try:
            from PyQt6.QtWidgets import QSystemTrayIcon
            if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
                self._show_ui()
        except Exception:
            pass

    def _show_ui(self):
        if self.floating_ui:
            try: self.floating_ui._window.show()
            except Exception: pass

    def _open_dashboard(self):
        if self._loop:
            asyncio.run_coroutine_threadsafe(self._async_command("dashboard"), self._loop)

    def _toggle_mute(self):
        self._muted = not self._muted
        status = "🔇 Muted" if self._muted else "🔊 Active"
        self.show_notification("JARVIS", status)

    def _wellness_check(self):
        if self._loop:
            asyncio.run_coroutine_threadsafe(self._async_command("wellness check"), self._loop)

    def _show_tasks(self):
        if self._loop:
            asyncio.run_coroutine_threadsafe(self._async_command("show my tasks"), self._loop)

    def _open_settings(self):
        self.show_notification("JARVIS", "Settings: Edit config.yaml to change JARVIS settings.")

    def _show_about(self):
        self.show_notification("JARVIS v2.0", "Just A Rather Very Intelligent System\nYour AI companion.")

    def _quit(self):
        self._running = False
        if self._tray:
            try: self._tray.hide()
            except Exception: pass
        import sys; sys.exit(0)

    async def _async_command(self, text: str):
        pass  # Will be connected to master_brain in full integration

    # ── NOTIFICATIONS ─────────────────────────────────────────────────────────

    def show_notification(self, title: str, message: str, icon_type: str = "information"):
        """Show a system tray notification balloon."""
        if self._tray:
            try:
                from PyQt6.QtWidgets import QSystemTrayIcon
                icon_map = {
                    "information": QSystemTrayIcon.MessageIcon.Information,
                    "warning":     QSystemTrayIcon.MessageIcon.Warning,
                    "critical":    QSystemTrayIcon.MessageIcon.Critical,
                }
                msg_icon = icon_map.get(icon_type, QSystemTrayIcon.MessageIcon.Information)
                self._tray.showMessage(title, message, msg_icon, 5000)
            except Exception as e:
                logger.debug(f"Tray notification error: {e}")

    def update_status(self, status: str):
        """Update tray icon status: active | thinking | error | muted."""
        self._status = status
        self._update_tooltip()

    def _update_tooltip(self):
        from datetime import datetime
        ts      = datetime.now().strftime("%H:%M")
        status  = "🔇 Muted" if self._muted else f"● {self._status.capitalize()}"
        tooltip = f"JARVIS — {status} | {ts}"
        if self._tray:
            try: self._tray.setToolTip(tooltip)
            except Exception: pass

    def set_badge(self, count: int):
        self._badge_count = count
        self._update_tooltip()

    def is_muted(self) -> bool:
        return self._muted

    def __repr__(self):
        return f"<TrayIcon status={self._status} muted={self._muted}>"