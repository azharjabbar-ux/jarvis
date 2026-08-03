"""Dashboard Main — Life management dashboard"""
"""JARVIS — Dashboard Main | ui/dashboard/dashboard_main.py
Life management dashboard window with all widget panels.
"""
import asyncio, logging, sys, time
from typing import Any, Dict, Optional
logger = logging.getLogger("JARVIS.DashboardMain")


class DashboardWindow:
    """Main JARVIS life dashboard — a full-screen or floating panel with all widgets."""

    def __init__(self, memory_manager=None, refresh_sec: int = 30):
        self.memory      = memory_manager
        self.refresh_sec = refresh_sec
        self._window     = None
        self._renderer   = None
        self._running    = False

    async def show(self):
        """Open dashboard window."""
        from output.dashboard_renderer import DashboardRenderer
        self._renderer = DashboardRenderer(memory_manager=self.memory, refresh_interval=self.refresh_sec)
        try:
            self._run_qt_dashboard()
        except ImportError:
            # Fallback: terminal dashboard
            state = await self._renderer.render(force_refresh=True)
            terminal_view = await self._renderer.render_to_terminal()
            print(terminal_view)
            # Also generate HTML
            html_path = await self._renderer.render_to_html()
            logger.info(f"Dashboard HTML saved: {html_path}")
            self._open_html(html_path)

    def _run_qt_dashboard(self):
        from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QGridLayout,
                                      QScrollArea, QLabel, QVBoxLayout, QPushButton,
                                      QHBoxLayout, QFrame, QProgressBar)
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtGui import QFont, QColor

        app = QApplication.instance() or QApplication(sys.argv)
        win = QMainWindow()
        win.setWindowTitle("⚡ JARVIS Life Dashboard")
        win.resize(1100, 720)
        win.setStyleSheet("QMainWindow { background: #0d1117; }")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: #0d1117; }")
        container = QWidget()
        container.setStyleSheet("background: #0d1117;")
        grid = QGridLayout(container)
        grid.setContentsMargins(20, 20, 20, 20)
        grid.setSpacing(16)

        # Title row
        title = QLabel("⚡ JARVIS Life Dashboard")
        title.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        title.setStyleSheet("color: #58a6ff; padding: 10px 0 20px 0;")
        grid.addWidget(title, 0, 0, 1, 3)

        # Widget placeholders (real widgets from renderer)
        widget_configs = [
            ("📊 Productivity", "#3fb950"),
            ("💓 Wellness",     "#f85149"),
            ("💰 Finance",      "#d29922"),
            ("🎯 Goals",        "#bc8cff"),
            ("😊 Mood",         "#58a6ff"),
            ("📅 Calendar",     "#58a6ff"),
            ("🖥️ System",       "#3fb950"),
            ("📚 Learning",     "#d29922"),
        ]

        row, col = 1, 0
        for title_text, accent in widget_configs:
            card = self._make_widget_card(title_text, accent)
            grid.addWidget(card, row, col)
            col += 1
            if col >= 3:
                col = 0
                row += 1

        scroll.setWidget(container)
        win.setCentralWidget(scroll)
        win.show()
        app.exec()

    def _make_widget_card(self, title: str, accent: str):
        from PyQt6.QtWidgets import QFrame, QVBoxLayout, QLabel, QProgressBar
        from PyQt6.QtGui import QFont
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background: #161b22;
                border-radius: 12px;
                border-left: 4px solid {accent};
                border-top: 1px solid #30363d;
                border-right: 1px solid #30363d;
                border-bottom: 1px solid #30363d;
                padding: 16px;
                min-height: 120px;
            }}
        """)
        layout = QVBoxLayout(card)
        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 11, bold := True))
        title_label.setStyleSheet(f"color: #8b949e; background: transparent; border: none;")
        layout.addWidget(title_label)
        value_label = QLabel("Loading...")
        value_label.setFont(QFont("Segoe UI", 18, bold := True))
        value_label.setStyleSheet(f"color: #e6edf3; background: transparent; border: none; margin: 8px 0;")
        layout.addWidget(value_label)
        bar = QProgressBar()
        bar.setValue(75)
        bar.setStyleSheet(f"""
            QProgressBar {{ background: #21262d; border-radius: 4px; height: 6px; border: none; }}
            QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}
        """)
        layout.addWidget(bar)
        return card

    def _open_html(self, path: str):
        import subprocess, platform
        if platform.system() == "Windows":
            subprocess.Popen(["start", path], shell=True)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def __repr__(self):
        return "<DashboardWindow>"