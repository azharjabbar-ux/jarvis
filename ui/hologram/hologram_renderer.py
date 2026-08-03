"""Hologram Renderer — 3D holographic effect rendering"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — HOLOGRAM RENDERER                                ║
║                ui/hologram/hologram_renderer.py                              ║
║                                                                              ║
║  3D holographic avatar rendering using OpenGL/PyOpenGL.                     ║
║  Renders a futuristic rotating hologram with particle effects.               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.HologramRenderer")


@dataclass
class HologramParticle:
    """A single particle in the hologram effect."""
    x: float; y: float; z: float
    vx: float; vy: float; vz: float
    life: float = 1.0           # 0-1, dies at 0
    color: Tuple[float, float, float] = (0.35, 0.65, 1.0)
    size: float = 2.0


class HologramRenderer:
    """
    Real-time 3D holographic avatar renderer.

    Renders:
    - Rotating wireframe sphere (JARVIS core)
    - Orbital particle rings
    - Energy beam effects
    - Pulsating glow based on audio level
    - Holographic scan lines
    - Data stream particles
    - State-driven color transitions

    Backends:
    1. PyOpenGL + GLFW (hardware accelerated)
    2. PyQt6 QPainter fallback (2D approximation)
    3. ASCII art terminal fallback
    """

    def __init__(
        self,
        width: int   = 400,
        height: int  = 400,
        fps: int     = 60,
        scale: float = 1.0,
    ):
        self.width   = width
        self.height  = height
        self.fps     = fps
        self.scale   = scale
        self._backend = None
        self._state   = "idle"
        self._rotation = 0.0        # Y-axis rotation
        self._pulse    = 0.0        # audio-driven pulse
        self._particles: List[HologramParticle] = []
        self._scan_y   = 0.0
        self._time     = 0.0
        self._running  = False
        self._color_state = (0.22, 0.67, 1.0)   # default blue

        # Pre-generate sphere wireframe vertices
        self._sphere_verts = self._generate_sphere(radius=1.0, rings=12, segments=16)
        self._ring_verts   = self._generate_ring(radius=1.4, count=64)
        self._stats = {"frames": 0, "particles_spawned": 0}

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"HologramRenderer ready | backend={self._backend} {self.width}x{self.height}")

    async def _select_backend(self) -> str:
        try:
            import OpenGL.GL as gl
            import glfw
            return "opengl"
        except ImportError:
            pass
        try:
            from PyQt6.QtWidgets import QOpenGLWidget
            return "pyqt6_2d"
        except ImportError:
            pass
        return "ascii"

    # ── MAIN RENDER LOOP ──────────────────────────────────────────────────────

    async def run(self):
        """Main render loop."""
        self._running = True
        if self._backend == "opengl":
            await asyncio.get_event_loop().run_in_executor(None, self._opengl_loop)
        elif self._backend == "pyqt6_2d":
            await asyncio.get_event_loop().run_in_executor(None, self._pyqt_loop)
        else:
            await self._ascii_loop()

    # ── OPENGL RENDERER ───────────────────────────────────────────────────────

    def _opengl_loop(self):
        """Full 3D OpenGL hologram render loop."""
        try:
            import OpenGL.GL as gl
            import OpenGL.GLU as glu
            import glfw

            if not glfw.init():
                return

            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
            glfw.window_hint(glfw.TRANSPARENT_FRAMEBUFFER, glfw.TRUE)
            glfw.window_hint(glfw.DECORATED, glfw.FALSE)
            glfw.window_hint(glfw.FLOATING, glfw.TRUE)

            window = glfw.create_window(self.width, self.height, "JARVIS Hologram", None, None)
            if not window:
                glfw.terminate()
                return

            glfw.make_context_current(window)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(gl.GL_LINE_SMOOTH)
            gl.glHint(gl.GL_LINE_SMOOTH_HINT, gl.GL_NICEST)

            dt = 1.0 / self.fps

            while not glfw.window_should_close(window) and self._running:
                self._update(dt)
                self._opengl_frame(gl, glu)
                glfw.swap_buffers(window)
                glfw.poll_events()
                self._stats["frames"] += 1
                import time as t
                t.sleep(dt)

            glfw.destroy_window(window)
            glfw.terminate()
        except Exception as e:
            logger.error(f"OpenGL loop error: {e}")

    def _opengl_frame(self, gl, glu):
        """Render one OpenGL frame."""
        r, g, b = self._color_state
        gl.glClearColor(0.05, 0.07, 0.09, 0.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        glu.gluPerspective(45, self.width / self.height, 0.1, 100.0)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        glu.gluLookAt(0, 0, 4, 0, 0, 0, 0, 1, 0)

        pulse_scale = 1.0 + self._pulse * 0.15
        gl.glPushMatrix()
        gl.glRotatef(self._rotation * 57.3, 0, 1, 0)   # Y rotation
        gl.glRotatef(15, 1, 0, 0)                        # tilt
        gl.glScalef(pulse_scale, pulse_scale, pulse_scale)

        # Wireframe sphere
        gl.glLineWidth(1.2)
        gl.glBegin(gl.GL_LINES)
        for i in range(0, len(self._sphere_verts) - 1, 2):
            x1, y1, z1 = self._sphere_verts[i]
            x2, y2, z2 = self._sphere_verts[i + 1]
            alpha = 0.4 + 0.4 * self._pulse
            gl.glColor4f(r, g, b, alpha)
            gl.glVertex3f(x1, y1, z1)
            gl.glVertex3f(x2, y2, z2)
        gl.glEnd()

        # Orbital ring
        gl.glLineWidth(2.0)
        gl.glBegin(gl.GL_LINE_LOOP)
        for x, y, z in self._ring_verts:
            gl.glColor4f(r, g, b, 0.8 + self._pulse * 0.2)
            gl.glVertex3f(x, y, z)
        gl.glEnd()
        gl.glPopMatrix()

        # Particles
        gl.glPointSize(3.0)
        gl.glBegin(gl.GL_POINTS)
        for p in self._particles:
            gl.glColor4f(p.color[0], p.color[1], p.color[2], p.life)
            gl.glVertex3f(p.x, p.y, p.z)
        gl.glEnd()

        # Scan line effect
        scan_y = (self._scan_y % 2.0) - 1.0
        gl.glLineWidth(1.5)
        gl.glBegin(gl.GL_LINES)
        gl.glColor4f(r, g, b, 0.15)
        gl.glVertex3f(-2, scan_y, -1)
        gl.glVertex3f(2, scan_y, -1)
        gl.glEnd()

    # ── PYQT6 2D FALLBACK ─────────────────────────────────────────────────────

    def _pyqt_loop(self):
        """2D PyQt6 hologram approximation."""
        try:
            import sys
            from PyQt6.QtWidgets import QApplication, QWidget
            from PyQt6.QtCore import QTimer, Qt
            from PyQt6.QtGui import QPainter, QColor, QPen, QBrush, QRadialGradient, QLinearGradient

            app = QApplication.instance() or QApplication(sys.argv)

            class HologramWidget(QWidget):
                def __init__(self_, renderer):
                    super().__init__()
                    self_._r     = renderer
                    self_.setFixedSize(renderer.width, renderer.height)
                    self_.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
                    self_.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
                    timer = QTimer(self_)
                    timer.timeout.connect(self_.tick)
                    timer.start(int(1000 / renderer.fps))

                def tick(self_):
                    self_._r._update(1.0 / self_._r.fps)
                    self_.update()
                    self_._r._stats["frames"] += 1

                def paintEvent(self_, event):
                    self_._r._pyqt_draw(QPainter(self_))

            widget = HologramWidget(self)
            widget.show()
            app.exec()
        except Exception as e:
            logger.error(f"PyQt6 hologram error: {e}")

    def _pyqt_draw(self, painter):
        """Draw hologram using 2D painter."""
        from PyQt6.QtGui import QPen, QColor, QBrush, QRadialGradient
        from PyQt6.QtCore import Qt

        painter.setRenderHint(painter.RenderHint.Antialiasing)
        cx, cy = self.width // 2, self.height // 2
        r, g, b = self._color_state
        qcol    = QColor(int(r*255), int(g*255), int(b*255))

        # Outer glow
        glow = QRadialGradient(cx, cy, cx * 0.9)
        glow.setColorAt(0, QColor(int(r*255), int(g*255), int(b*255), int(60 * (1 + self._pulse))))
        glow.setColorAt(1, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(glow))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(0, 0, self.width, self.height)

        # Rotating ellipses (sphere approximation)
        base_r = int(min(cx, cy) * 0.6 * (1.0 + self._pulse * 0.08))
        for i in range(6):
            angle = self._rotation + i * math.pi / 3
            rx    = int(base_r * abs(math.cos(angle)))
            ry    = base_r
            pen   = QPen(qcol, 1.5)
            alpha = int(80 + 120 * abs(math.cos(angle)))
            pen.setColor(QColor(int(r*255), int(g*255), int(b*255), alpha))
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(cx - rx, cy - ry, rx * 2, ry * 2)

        # Orbital ring
        outer_r = int(base_r * 1.4)
        pen = QPen(qcol, 2)
        pen.setColor(QColor(int(r*255), int(g*255), int(b*255), 180))
        painter.setPen(pen)
        painter.drawEllipse(cx - outer_r, cy - outer_r//4, outer_r*2, outer_r//2)

        # Scan line
        scan_y  = cy + int(math.sin(self._scan_y * math.pi) * base_r)
        scan_pen = QPen(QColor(int(r*255), int(g*255), int(b*255), 40), 1)
        painter.setPen(scan_pen)
        painter.drawLine(cx - base_r, scan_y, cx + base_r, scan_y)

        # Central symbol
        from PyQt6.QtGui import QFont
        font = QFont("Segoe UI", base_r // 3, bold := True)
        painter.setFont(font)
        painter.setPen(QColor(int(r*255), int(g*255), int(b*255), 220))
        painter.drawText(0, 0, self.width, self.height, Qt.AlignmentFlag.AlignCenter, "◈")
        painter.end()

    # ── ASCII FALLBACK ────────────────────────────────────────────────────────

    async def _ascii_loop(self):
        """Terminal ASCII hologram animation."""
        frames = ["◌ JARVIS ◌", "◍ JARVIS ◍", "◎ JARVIS ◎", "● JARVIS ●",
                  "◉ JARVIS ◉", "◎ JARVIS ◎", "◍ JARVIS ◍"]
        i = 0
        while self._running:
            print(f"\r\033[94m{frames[i % len(frames)]}\033[0m", end="", flush=True)
            i += 1
            await asyncio.sleep(0.3)

    # ── UPDATE ────────────────────────────────────────────────────────────────

    def _update(self, dt: float):
        """Update hologram animation state."""
        self._time     += dt
        self._rotation += dt * 0.8    # radians/sec
        self._scan_y   += dt * 1.2
        if self._pulse > 0:
            self._pulse = max(0, self._pulse - dt * 2)

        # Spawn particles occasionally
        if len(self._particles) < 50 and self._time % 0.1 < dt:
            self._spawn_particle()

        # Update particles
        for p in self._particles:
            p.x    += p.vx * dt
            p.y    += p.vy * dt
            p.z    += p.vz * dt
            p.life -= dt * 0.5
        self._particles = [p for p in self._particles if p.life > 0]

    def _spawn_particle(self):
        """Spawn a new orbit particle."""
        import random
        angle = random.uniform(0, math.pi * 2)
        r     = 1.4 + random.uniform(-0.1, 0.1)
        speed = 0.3
        p = HologramParticle(
            x=math.cos(angle) * r, y=random.uniform(-0.2, 0.2), z=math.sin(angle) * r,
            vx=-math.sin(angle) * speed, vy=random.uniform(-0.05, 0.05), vz=math.cos(angle) * speed,
            life=1.0, color=self._color_state, size=random.uniform(1.5, 3.5),
        )
        self._particles.append(p)
        self._stats["particles_spawned"] += 1

    # ── CONTROL ───────────────────────────────────────────────────────────────

    def set_state(self, state: str):
        self._state = state
        state_colors = {
            "idle":       (0.22, 0.67, 1.0),
            "listening":  (0.25, 0.71, 0.32),
            "thinking":   (0.82, 0.60, 0.13),
            "speaking":   (0.22, 0.67, 1.0),
            "error":      (0.97, 0.32, 0.29),
            "wake":       (0.12, 0.43, 0.92),
            "happy":      (0.25, 0.71, 0.32),
        }
        self._color_state = state_colors.get(state, (0.22, 0.67, 1.0))

    def pulse(self, level: float = 1.0):
        """Trigger a pulse effect (e.g., on audio beat)."""
        self._pulse = max(self._pulse, min(1.0, level))

    async def stop(self):
        self._running = False

    # ── GEOMETRY HELPERS ──────────────────────────────────────────────────────

    def _generate_sphere(self, radius: float, rings: int, segments: int) -> List[Tuple]:
        """Generate wireframe sphere line segment pairs."""
        verts = []
        for i in range(rings + 1):
            lat  = math.pi * (-0.5 + i / rings)
            y    = radius * math.sin(lat)
            r    = radius * math.cos(lat)
            for j in range(segments):
                lon1 = 2 * math.pi * j / segments
                lon2 = 2 * math.pi * (j + 1) / segments
                verts.append((r * math.cos(lon1), y, r * math.sin(lon1)))
                verts.append((r * math.cos(lon2), y, r * math.sin(lon2)))
        return verts

    def _generate_ring(self, radius: float, count: int) -> List[Tuple]:
        """Generate orbital ring vertices."""
        return [(radius * math.cos(2 * math.pi * i / count), 0,
                 radius * math.sin(2 * math.pi * i / count)) for i in range(count)]

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend, "state": self._state,
                "particles": len(self._particles)}

    def __repr__(self):
        return f"<HologramRenderer backend={self._backend} frames={self._stats['frames']}>"