"""Floating UI — PyQt6 always-on-top holographic overlay"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — FLOATING UI                                      ║
║                ui/floating_ui.py                                             ║
║                                                                              ║
║  PyQt6 always-on-top floating holographic overlay window.                   ║
║  Glass morphism aesthetic with chat panel, avatar, and controls.            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("JARVIS.FloatingUI")


class FloatingUI:
    """
    JARVIS main floating window — always-on-top holographic overlay.

    Features:
    - Semi-transparent glass-morphism design (dark theme)
    - Draggable anywhere on screen
    - Collapsible to minimal bar / tray icon
    - Integrated chat panel
    - Avatar animation area
    - Quick action buttons
    - Hotkey activation (Ctrl+Shift+J)
    - Multi-monitor aware positioning
    - Smooth fade in/out animations
    - System tray integration
    """

    def __init__(
        self,
        master_brain=None,
        tts_engine=None,
        memory=None,
        width: int  = 420,
        height: int = 620,
        opacity: float = 0.93,
        position: str = "bottom_right",
    ):
        self.master_brain = master_brain
        self.tts          = tts_engine
        self.memory       = memory
        self.width        = width
        self.height       = height
        self.opacity      = opacity
        self.position     = position
        self._app         = None
        self._window      = None
        self._chat_panel  = None
        self._avatar      = None
        self._running     = False
        self._minimized   = False
        self._loop        = None
        self._stats = {"messages_sent": 0, "uptime_sec": 0}
        self._start_time  = time.time()

    # ── LIFECYCLE ─────────────────────────────────────────────────────────────

    async def run_async(self):
        """Run the UI in the current event loop."""
        self._running = True
        self._loop    = asyncio.get_event_loop()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._run_qt)

    def _run_qt(self):
        """Launch PyQt6 application in thread."""
        try:
            from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget,
                                          QVBoxLayout, QHBoxLayout, QPushButton,
                                          QTextEdit, QLineEdit, QLabel, QFrame,
                                          QSizePolicy, QScrollArea)
            from PyQt6.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve, pyqtSignal, QThread
            from PyQt6.QtGui import (QColor, QPalette, QFont, QIcon, QPixmap,
                                      QPainter, QLinearGradient, QBrush, QCursor)

            self._app = QApplication.instance() or QApplication(sys.argv)
            self._app.setStyle("Fusion")
            self._apply_dark_palette()
            self._window = JarvisMainWindow(
                master_brain=self.master_brain, tts=self.tts, memory=self.memory,
                width=self.width, height=self.height, opacity=self.opacity,
                position=self.position, loop=self._loop,
            )
            self._window.show()
            self._app.exec()
        except ImportError:
            logger.warning("PyQt6 not installed — floating UI unavailable. Run: pip install PyQt6")
        except Exception as e:
            logger.error(f"FloatingUI error: {e}", exc_info=True)

    def _apply_dark_palette(self):
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtGui import QPalette, QColor
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window,          QColor(13, 17, 23))
        palette.setColor(QPalette.ColorRole.WindowText,      QColor(201, 209, 217))
        palette.setColor(QPalette.ColorRole.Base,            QColor(22, 27, 34))
        palette.setColor(QPalette.ColorRole.AlternateBase,   QColor(30, 37, 46))
        palette.setColor(QPalette.ColorRole.ToolTipBase,     QColor(13, 17, 23))
        palette.setColor(QPalette.ColorRole.ToolTipText,     QColor(201, 209, 217))
        palette.setColor(QPalette.ColorRole.Text,            QColor(201, 209, 217))
        palette.setColor(QPalette.ColorRole.Button,          QColor(22, 27, 34))
        palette.setColor(QPalette.ColorRole.ButtonText,      QColor(201, 209, 217))
        palette.setColor(QPalette.ColorRole.BrightText,      QColor(88, 166, 255))
        palette.setColor(QPalette.ColorRole.Highlight,       QColor(31, 111, 235))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
        QApplication.instance().setPalette(palette)

    async def stop(self):
        self._running = False
        if self._app:
            self._app.quit()

    def is_running(self) -> bool:
        return self._running

    def get_stats(self) -> dict:
        self._stats["uptime_sec"] = int(time.time() - self._start_time)
        return self._stats

    def __repr__(self):
        return f"<FloatingUI running={self._running} size={self.width}x{self.height}>"


class JarvisMainWindow:
    """PyQt6 main window — built only when PyQt6 is available."""

    def __init__(self, master_brain, tts, memory, width, height, opacity, position, loop):
        from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                                      QPushButton, QTextEdit, QLineEdit, QLabel, QFrame,
                                      QScrollArea, QSizePolicy)
        from PyQt6.QtCore import Qt, QTimer, QSize
        from PyQt6.QtGui import QFont, QColor, QIcon

        self._master = master_brain
        self._tts    = tts
        self._memory = memory
        self._loop   = loop
        self._win    = QMainWindow()
        self._win.setWindowTitle("JARVIS")
        self._win.resize(width, height)
        self._win.setWindowOpacity(opacity)
        self._win.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        self._win.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._setup_ui(width, height)
        self._position_window(position)
        self._setup_shortcuts()

        # Thread-safe chat bridge: the brain runs on the asyncio thread, but Qt
        # widgets may only be touched from the GUI thread. This QObject emits a
        # queued signal so replies are appended on the GUI thread.
        from PyQt6.QtCore import QObject, pyqtSignal, Qt as _Qt

        class _MsgEmitter(QObject):
            message = pyqtSignal(str, str, str)

            def __init__(self, window):
                super().__init__()
                self._window = window
                self.message.connect(self._deliver, _Qt.ConnectionType.QueuedConnection)

            def _deliver(self, sender, text, color):
                self._window._add_message(sender, text, color)

        self._msg_emitter = _MsgEmitter(self)

    def _setup_ui(self, w, h):
        from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                                      QTextEdit, QLineEdit, QLabel, QFrame, QScrollArea)
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtGui import QFont

        central = QWidget()
        central.setStyleSheet("""
            QWidget {
                background: rgba(13, 17, 23, 220);
                border-radius: 16px;
                border: 1px solid rgba(48, 54, 61, 180);
            }
        """)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Header bar ────────────────────────────────────────────────────────
        header = QWidget()
        header.setFixedHeight(48)
        header.setStyleSheet("""
            QWidget {
                background: rgba(22, 27, 34, 200);
                border-radius: 16px 16px 0 0;
                border-bottom: 1px solid rgba(48, 54, 61, 180);
            }
        """)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(14, 0, 14, 0)

        # JARVIS logo/title
        title_label = QLabel("⚡ JARVIS")
        title_label.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #58a6ff; background: transparent; border: none;")
        h_layout.addWidget(title_label)
        h_layout.addStretch()

        # Status indicator
        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet("color: #3fb950; font-size: 10px; background: transparent; border: none;")
        h_layout.addWidget(self._status_dot)

        # Control buttons
        for icon, tip, fn in [("─", "Minimize", self._toggle_minimize),
                               ("□", "Dashboard", self._open_dashboard),
                               ("×", "Close", self._win.hide)]:
            btn = QPushButton(icon)
            btn.setFixedSize(28, 28)
            btn.setToolTip(tip)
            btn.setStyleSheet("""
                QPushButton {
                    background: rgba(48, 54, 61, 120);
                    color: #8b949e; border-radius: 6px;
                    font-size: 14px; border: none;
                }
                QPushButton:hover { background: rgba(88, 166, 255, 80); color: #58a6ff; }
            """)
            btn.clicked.connect(fn)
            h_layout.addWidget(btn)

        layout.addWidget(header)

        # ── Avatar zone ───────────────────────────────────────────────────────
        self._avatar_area = QLabel("◈")
        self._avatar_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._avatar_area.setFixedHeight(80)
        self._avatar_area.setFont(QFont("Segoe UI", 36))
        self._avatar_area.setStyleSheet("""
            color: #58a6ff; background: rgba(31, 111, 235, 15);
            border-bottom: 1px solid rgba(48, 54, 61, 100); border-radius: 0;
        """)
        layout.addWidget(self._avatar_area)

        # ── Chat display ──────────────────────────────────────────────────────
        self._chat_display = QTextEdit()
        self._chat_display.setReadOnly(True)
        self._chat_display.setStyleSheet("""
            QTextEdit {
                background: rgba(13, 17, 23, 0);
                color: #c9d1d9; border: none;
                font-family: 'Segoe UI', sans-serif; font-size: 13px;
                padding: 12px; line-height: 1.5;
            }
            QScrollBar:vertical { background: rgba(22, 27, 34, 100); width: 6px; border-radius: 3px; }
            QScrollBar::handle:vertical { background: rgba(88, 166, 255, 120); border-radius: 3px; }
        """)
        self._chat_display.setHtml(
            "<p style='color:#3fb950; margin:0;'>⚡ JARVIS online. How can I help?</p>"
        )
        layout.addWidget(self._chat_display, 1)

        # ── Quick action buttons ───────────────────────────────────────────────
        qa_widget = QWidget()
        qa_widget.setStyleSheet("background: transparent; border: none;")
        qa_layout = QHBoxLayout(qa_widget)
        qa_layout.setContentsMargins(10, 4, 10, 4)
        qa_layout.setSpacing(6)
        for label, action in [("📋 Tasks", "show tasks"), ("🌤 Weather", "weather today"),
                               ("💓 Wellness", "wellness check"), ("📅 Today", "what's today's schedule")]:
            btn = QPushButton(label)
            btn.setFixedHeight(26)
            btn.setStyleSheet("""
                QPushButton {
                    background: rgba(31, 111, 235, 40); color: #58a6ff;
                    border: 1px solid rgba(31, 111, 235, 80); border-radius: 5px;
                    font-size: 11px; padding: 0 8px;
                }
                QPushButton:hover { background: rgba(31, 111, 235, 100); }
            """)
            btn.clicked.connect(lambda checked, a=action: self._send_quick_action(a))
            qa_layout.addWidget(btn)
        layout.addWidget(qa_widget)

        # ── Input area ────────────────────────────────────────────────────────
        input_frame = QFrame()
        input_frame.setStyleSheet("""
            QFrame {
                background: rgba(22, 27, 34, 180);
                border-top: 1px solid rgba(48, 54, 61, 180);
                border-radius: 0 0 16px 16px; padding: 8px;
            }
        """)
        input_layout = QHBoxLayout(input_frame)
        input_layout.setContentsMargins(10, 6, 10, 8)
        input_layout.setSpacing(8)

        self._input_field = QLineEdit()
        self._input_field.setPlaceholderText("Ask JARVIS anything...")
        self._input_field.setStyleSheet("""
            QLineEdit {
                background: rgba(13, 17, 23, 180); color: #c9d1d9;
                border: 1px solid rgba(48, 54, 61, 200); border-radius: 8px;
                padding: 8px 12px; font-size: 13px;
            }
            QLineEdit:focus { border-color: #58a6ff; }
        """)
        self._input_field.returnPressed.connect(self._on_send)
        input_layout.addWidget(self._input_field)

        send_btn = QPushButton("➤")
        send_btn.setFixedSize(36, 36)
        send_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #1f6feb, stop:1 #238636);
                color: white; border-radius: 8px; font-size: 16px; border: none;
            }
            QPushButton:hover { background: #388bfd; }
        """)
        send_btn.clicked.connect(self._on_send)
        input_layout.addWidget(send_btn)

        mic_btn = QPushButton("🎤")
        mic_btn.setFixedSize(36, 36)
        mic_btn.setStyleSheet("""
            QPushButton {
                background: rgba(48, 54, 61, 150); color: #8b949e;
                border-radius: 8px; font-size: 16px; border: none;
            }
            QPushButton:hover { background: rgba(88, 166, 255, 80); }
        """)
        mic_btn.clicked.connect(self._on_voice_input)
        input_layout.addWidget(mic_btn)

        layout.addWidget(input_frame)
        self._win.setCentralWidget(central)

        # ── Status update timer ────────────────────────────────────────────────
        self._timer = QTimer()
        self._timer.timeout.connect(self._update_status)
        self._timer.start(5000)

    def _position_window(self, position: str):
        from PyQt6.QtWidgets import QApplication
        screen = QApplication.primaryScreen().geometry()
        w, h   = self._win.width(), self._win.height()
        margin = 20
        positions = {
            "bottom_right": (screen.width() - w - margin, screen.height() - h - margin - 48),
            "bottom_left":  (margin, screen.height() - h - margin - 48),
            "top_right":    (screen.width() - w - margin, margin),
            "top_left":     (margin, margin),
            "center":       ((screen.width() - w) // 2, (screen.height() - h) // 2),
        }
        x, y = positions.get(position, positions["bottom_right"])
        self._win.move(x, y)

    def _setup_shortcuts(self):
        from PyQt6.QtGui import QKeySequence, QShortcut
        shortcut = QShortcut(QKeySequence("Ctrl+Shift+J"), self._win)
        shortcut.activated.connect(self._toggle_visibility)

    # ── INTERACTION ───────────────────────────────────────────────────────────

    def _on_send(self):
        text = self._input_field.text().strip()
        if not text:
            return
        self._input_field.clear()
        self._add_message("You", text, "#58a6ff")
        if self._loop and self._master:
            asyncio.run_coroutine_threadsafe(self._process_input(text), self._loop)

    async def _process_input(self, text: str):
        try:
            response = await self._master.process(input_text=text, source="ui")
            if response:
                self._add_message_threadsafe("JARVIS", response.get("text", ""), "#3fb950")
                if self._tts and response.get("speak"):
                    await self._tts.speak(response.get("speak", response.get("text", "")))
        except Exception as e:
            self._add_message_threadsafe("JARVIS", f"Error: {str(e)[:100]}", "#f85149")

    def _send_quick_action(self, action: str):
        self._add_message("You", action, "#58a6ff")
        if self._loop and self._master:
            asyncio.run_coroutine_threadsafe(self._process_input(action), self._loop)

    def _on_voice_input(self):
        if self._loop:
            asyncio.run_coroutine_threadsafe(self._start_voice(), self._loop)

    async def _start_voice(self):
        self._add_message_threadsafe("JARVIS", "🎤 Listening...", "#8b949e")
        # Voice input handled by main.py wake word / voice loop

    def _add_message(self, sender: str, text: str, color: str):
        from datetime import datetime
        import html as _html
        ts   = datetime.now().strftime("%H:%M")
        # Escape so LLM output containing <, >, & renders as text, then keep line breaks.
        safe = _html.escape(text or "").replace("\n", "<br>")
        markup = (f"<p style='margin: 4px 0;'>"
                  f"<span style='color:{color}; font-weight:600;'>{sender}</span>"
                  f"<span style='color:#484f58; font-size:11px;'> {ts}</span><br>"
                  f"<span style='color:#c9d1d9;'>{safe}</span></p>")
        self._chat_display.append(markup)
        sb = self._chat_display.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _add_message_threadsafe(self, sender: str, text: str, color: str):
        # Emit a queued signal — the slot runs on the GUI thread (see __init__).
        self._msg_emitter.message.emit(sender, text, color)

    def _update_status(self):
        hour  = __import__("datetime").datetime.now().hour
        color = "#3fb950" if 6 <= hour < 22 else "#d29922"
        self._status_dot.setStyleSheet(f"color: {color}; font-size: 10px; background: transparent; border: none;")

    def _toggle_minimize(self):
        if self._win.isMinimized():
            self._win.showNormal()
        else:
            self._win.showMinimized()

    def _toggle_visibility(self):
        if self._win.isVisible():
            self._win.hide()
        else:
            self._win.show()
            self._win.raise_()
            self._win.activateWindow()

    def _open_dashboard(self):
        if self._loop:
            asyncio.run_coroutine_threadsafe(self._show_dashboard(), self._loop)

    async def _show_dashboard(self):
        pass  # Dashboard opened separately

    def show(self):
        self._win.show()
        self._win.raise_()

    def hide(self):
        self._win.hide()