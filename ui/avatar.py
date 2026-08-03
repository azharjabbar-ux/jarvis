"""Avatar — Animated JARVIS visual avatar"""
"""JARVIS — Avatar | ui/avatar.py
Animated JARVIS visual avatar with emotion-driven expressions and speaking animations.
"""
import asyncio, logging, math, time
from typing import Any, Callable, Dict, Optional
logger = logging.getLogger("JARVIS.Avatar")

# Avatar states and their visual representations
AVATAR_STATES = {
    "idle":        {"symbol": "◈",  "color": "#58a6ff", "pulse": True,  "speed": 0.8},
    "listening":   {"symbol": "◉",  "color": "#3fb950", "pulse": True,  "speed": 1.5},
    "thinking":    {"symbol": "◌",  "color": "#d29922", "pulse": True,  "speed": 2.0},
    "speaking":    {"symbol": "◎",  "color": "#58a6ff", "pulse": True,  "speed": 3.0},
    "happy":       {"symbol": "◉",  "color": "#3fb950", "pulse": False, "speed": 1.0},
    "processing":  {"symbol": "⊙",  "color": "#bc8cff", "pulse": True,  "speed": 2.5},
    "error":       {"symbol": "◈",  "color": "#f85149", "pulse": False, "speed": 0.5},
    "wake":        {"symbol": "◈",  "color": "#1f6feb", "pulse": True,  "speed": 4.0},
    "sleep":       {"symbol": "◌",  "color": "#30363d", "pulse": False, "speed": 0.2},
    "alert":       {"symbol": "◉",  "color": "#d29922", "pulse": True,  "speed": 5.0},
}


class Avatar:
    """
    Animated JARVIS avatar widget.

    States: idle, listening, thinking, speaking, happy, processing, error, wake, sleep, alert
    Features:
    - Pulsating glow effect driven by state
    - Smooth state transitions
    - Emotion-driven color changes
    - Speaking animation (waveform)
    - Particle effects for wake word detection
    - PyQt6 widget rendering
    """

    def __init__(self, size: int = 80):
        self.size          = size
        self._state        = "idle"
        self._prev_state   = "idle"
        self._transition   = 0.0   # 0-1 interpolation
        self._pulse_phase  = 0.0
        self._widget       = None
        self._animation_timer = None
        self._speak_level  = 0.0   # 0-1 audio level for speaking animation
        self._particle_life = 0.0
        self._state_change_callbacks: list = []
        self._stats = {"state_changes": 0}

    def set_state(self, state: str, transition_ms: int = 300):
        """Change avatar state with smooth transition."""
        if state == self._state:
            return
        if state not in AVATAR_STATES:
            state = "idle"
        self._prev_state = self._state
        self._state      = state
        self._transition = 0.0
        self._stats["state_changes"] += 1
        for cb in self._state_change_callbacks:
            try: cb(state)
            except Exception: pass
        logger.debug(f"Avatar state: {self._prev_state} → {state}")

    def get_state(self) -> str:
        return self._state

    def set_speak_level(self, level: float):
        """Update speaking animation level (0-1)."""
        self._speak_level = max(0.0, min(1.0, level))

    def update_emotion(self, emotion: str):
        """Map emotion to avatar state."""
        emotion_state_map = {
            "happy":      "happy",
            "excited":    "happy",
            "sad":        "idle",
            "frustrated": "error",
            "stressed":   "alert",
            "thinking":   "thinking",
            "focused":    "processing",
        }
        state = emotion_state_map.get(emotion, "idle")
        if self._state not in ("speaking", "listening", "wake"):
            self.set_state(state)

    def get_current_config(self) -> Dict[str, Any]:
        """Get current visual config based on state and animation phase."""
        cfg  = AVATAR_STATES.get(self._state, AVATAR_STATES["idle"]).copy()
        # Pulse calculation
        if cfg["pulse"]:
            phase    = math.sin(self._pulse_phase * cfg["speed"]) * 0.5 + 0.5
            opacity  = 0.6 + phase * 0.4
            scale    = 0.95 + phase * 0.1
        else:
            opacity, scale = 1.0, 1.0
        cfg["opacity"] = opacity
        cfg["scale"]   = scale
        cfg["pulse_phase"] = self._pulse_phase
        # Speaking: add waveform bars
        cfg["speak_level"] = self._speak_level
        return cfg

    def tick(self, delta_sec: float = 0.05):
        """Update animation state — call from timer."""
        self._pulse_phase   += delta_sec * 2 * math.pi
        if self._pulse_phase > 2 * math.pi:
            self._pulse_phase -= 2 * math.pi
        if self._transition < 1.0:
            self._transition = min(1.0, self._transition + delta_sec * 3)
        if self._state == "speaking" and self._speak_level > 0:
            self._speak_level *= 0.95   # decay

    def create_qt_widget(self, parent=None):
        """Create PyQt6 widget for this avatar."""
        try:
            from PyQt6.QtWidgets import QWidget
            from PyQt6.QtCore import QTimer, Qt
            from PyQt6.QtGui import QPainter, QColor, QFont, QRadialGradient, QPen

            class AvatarWidget(QWidget):
                def __init__(self_, avatar_ref, size, parent):
                    super().__init__(parent)
                    self_._avatar = avatar_ref
                    self_.setFixedSize(size, size)
                    self_.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
                    timer = QTimer(self_)
                    timer.timeout.connect(self_.update_anim)
                    timer.start(50)

                def update_anim(self_):
                    self_._avatar.tick(0.05)
                    self_.update()

                def paintEvent(self_, event):
                    cfg     = self_._avatar.get_current_config()
                    painter = QPainter(self_)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                    cx, cy  = self_.width() // 2, self_.height() // 2
                    r       = int(min(cx, cy) * cfg["scale"])

                    # Outer glow
                    color = QColor(cfg["color"])
                    glow  = QRadialGradient(cx, cy, r)
                    glow.setColorAt(0, QColor(color.red(), color.green(), color.blue(), int(80 * cfg["opacity"])))
                    glow.setColorAt(1, QColor(0, 0, 0, 0))
                    from PyQt6.QtGui import QBrush
                    painter.setBrush(QBrush(glow))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)

                    # Inner ring
                    pen = QPen(color, 2)
                    pen.setColor(QColor(color.red(), color.green(), color.blue(), int(200 * cfg["opacity"])))
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(cx - r // 2, cy - r // 2, r, r)

                    # Symbol
                    font = QFont("Segoe UI", r // 2)
                    painter.setFont(font)
                    painter.setPen(QColor(cfg["color"]))
                    painter.drawText(self_.rect(), Qt.AlignmentFlag.AlignCenter, cfg["symbol"])

                    # Speaking waveform bars
                    if cfg["speak_level"] > 0.05:
                        bar_count = 5
                        bar_w     = 3
                        spacing   = 6
                        total_w   = bar_count * (bar_w + spacing) - spacing
                        start_x   = cx - total_w // 2
                        for i in range(bar_count):
                            import math as m
                            h_bar = int(r * 0.4 * cfg["speak_level"] * (0.5 + 0.5 * abs(m.sin(i * 0.8 + cfg["pulse_phase"]))))
                            bx    = start_x + i * (bar_w + spacing)
                            painter.setBrush(QBrush(QColor(cfg["color"])))
                            painter.drawRoundedRect(bx, cy + r // 2 - h_bar, bar_w, h_bar, 1, 1)

                    painter.end()

            self._widget = AvatarWidget(self, self.size, parent)
            return self._widget
        except ImportError:
            logger.warning("PyQt6 not available for avatar widget")
            return None

    def on_state_change(self, callback: Callable):
        self._state_change_callbacks.append(callback)

    def get_stats(self) -> dict:
        return {**self._stats, "current_state": self._state}

    def __repr__(self):
        return f"<Avatar state={self._state}>"