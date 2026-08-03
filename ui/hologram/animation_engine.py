"""Animation Engine — Avatar and UI animation system"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — ANIMATION ENGINE                                 ║
║                ui/hologram/animation_engine.py                               ║
║                                                                              ║
║  Keyframe-based animation system for all JARVIS UI elements.                ║
║  Manages easing, sequencing, looping, and event-driven transitions.         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.AnimationEngine")


# ── EASING FUNCTIONS ──────────────────────────────────────────────────────────

class Easing:
    """Collection of easing functions (t: 0→1, returns 0→1)."""

    @staticmethod
    def linear(t: float) -> float:
        return t

    @staticmethod
    def ease_in_quad(t: float) -> float:
        return t * t

    @staticmethod
    def ease_out_quad(t: float) -> float:
        return 1 - (1 - t) ** 2

    @staticmethod
    def ease_in_out_quad(t: float) -> float:
        return 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2

    @staticmethod
    def ease_out_cubic(t: float) -> float:
        return 1 - (1 - t) ** 3

    @staticmethod
    def ease_in_out_cubic(t: float) -> float:
        return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2

    @staticmethod
    def ease_out_elastic(t: float) -> float:
        c4 = (2 * math.pi) / 3
        if t == 0 or t == 1:
            return t
        return 2 ** (-10 * t) * math.sin((t * 10 - 0.75) * c4) + 1

    @staticmethod
    def ease_out_bounce(t: float) -> float:
        n1, d1 = 7.5625, 2.75
        if t < 1 / d1:
            return n1 * t * t
        elif t < 2 / d1:
            t -= 1.5 / d1
            return n1 * t * t + 0.75
        elif t < 2.5 / d1:
            t -= 2.25 / d1
            return n1 * t * t + 0.9375
        else:
            t -= 2.625 / d1
            return n1 * t * t + 0.984375

    @staticmethod
    def ease_in_back(t: float) -> float:
        c1, c3 = 1.70158, 2.70158
        return c3 * t * t * t - c1 * t * t

    @staticmethod
    def spring(t: float, tension: float = 0.3, friction: float = 0.4) -> float:
        """Spring easing with configurable tension and friction."""
        decay    = math.exp(-friction * t * 6)
        oscillation = math.sin(t * math.pi * (1 / tension))
        return 1 - decay * oscillation


# ── KEYFRAME ──────────────────────────────────────────────────────────────────

@dataclass
class Keyframe:
    time_pct: float       # 0.0-1.0 position in animation timeline
    value: Any
    easing: Callable = field(default=Easing.ease_in_out_quad)


@dataclass
class Animation:
    """A single animation track."""
    name: str
    target: str               # property path e.g. "opacity", "position.x"
    keyframes: List[Keyframe]
    duration_sec: float
    loop: bool = False
    loop_count: int = -1      # -1 = infinite
    delay_sec: float = 0.0
    on_complete: Optional[Callable] = None
    on_frame: Optional[Callable] = None
    started_at: Optional[float] = None
    completed: bool = False
    current_loop: int = 0

    def get_value_at(self, t: float) -> Any:
        """Interpolate value at normalized time t (0-1)."""
        if not self.keyframes:
            return None
        if t <= self.keyframes[0].time_pct:
            return self.keyframes[0].value
        if t >= self.keyframes[-1].time_pct:
            return self.keyframes[-1].value

        for i in range(len(self.keyframes) - 1):
            k1, k2 = self.keyframes[i], self.keyframes[i + 1]
            if k1.time_pct <= t <= k2.time_pct:
                segment_t = (t - k1.time_pct) / (k2.time_pct - k1.time_pct)
                eased_t   = k2.easing(segment_t)
                return self._interpolate(k1.value, k2.value, eased_t)
        return self.keyframes[-1].value

    def _interpolate(self, v1: Any, v2: Any, t: float) -> Any:
        """Interpolate between two values."""
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            return v1 + (v2 - v1) * t
        if isinstance(v1, tuple) and isinstance(v2, tuple) and len(v1) == len(v2):
            return tuple(a + (b - a) * t for a, b in zip(v1, v2))
        return v2 if t > 0.5 else v1


# ── ANIMATION ENGINE ──────────────────────────────────────────────────────────

class AnimationEngine:
    """
    Keyframe animation system for all JARVIS UI elements.

    Features:
    - Multiple simultaneous animation tracks
    - Easing functions (linear, ease-in/out, elastic, bounce, spring)
    - Looping with configurable count
    - Animation sequences (chain animations)
    - Event-driven triggers (on wake word, on emotion, etc.)
    - Property interpolation (float, tuple, color)
    - Completion callbacks
    - Pause / resume / cancel per animation
    - Pre-built animation presets for JARVIS states
    """

    def __init__(self, fps: int = 60):
        self.fps          = fps
        self._animations: Dict[str, Animation] = {}
        self._sequences: Dict[str, List[str]]  = {}
        self._values: Dict[str, Any]           = {}    # current property values
        self._running     = False
        self._loop_task   = None
        self._stats = {"animations_played": 0, "frames": 0}

        # Pre-built presets
        self._presets = {
            "fade_in":    self._preset_fade_in,
            "fade_out":   self._preset_fade_out,
            "pulse":      self._preset_pulse,
            "slide_in":   self._preset_slide_in,
            "bounce_in":  self._preset_bounce_in,
            "shake":      self._preset_shake,
            "spin":       self._preset_spin,
            "glow":       self._preset_glow,
            "wake":       self._preset_wake_word,
            "speaking":   self._preset_speaking,
            "thinking":   self._preset_thinking,
        }

    # ── LIFECYCLE ─────────────────────────────────────────────────────────────

    async def start(self):
        """Start the animation update loop."""
        self._running  = True
        self._loop_task = asyncio.create_task(self._update_loop())
        logger.info(f"AnimationEngine started | fps={self.fps}")

    async def stop(self):
        self._running = False
        if self._loop_task:
            self._loop_task.cancel()

    async def _update_loop(self):
        interval = 1.0 / self.fps
        while self._running:
            try:
                now = time.time()
                await self._tick(now)
                self._stats["frames"] += 1
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Animation tick error: {e}")

    async def _tick(self, now: float):
        """Update all active animations."""
        completed = []
        for name, anim in self._animations.items():
            if anim.completed or anim.started_at is None:
                continue

            elapsed = now - anim.started_at - anim.delay_sec
            if elapsed < 0:
                continue

            t = min(1.0, elapsed / anim.duration_sec)
            value = anim.get_value_at(t)

            # Update value dict
            self._values[anim.target] = value

            # on_frame callback
            if anim.on_frame:
                try: anim.on_frame(value, t)
                except Exception: pass

            # Check completion
            if t >= 1.0:
                if anim.loop and (anim.loop_count < 0 or anim.current_loop < anim.loop_count - 1):
                    anim.started_at = now
                    anim.current_loop += 1
                else:
                    anim.completed = True
                    completed.append(name)
                    if anim.on_complete:
                        try: anim.on_complete()
                        except Exception: pass

    # ── PLAY ANIMATION ────────────────────────────────────────────────────────

    def play(
        self,
        name: str,
        target: str,
        keyframes: List[Keyframe],
        duration: float,
        loop: bool = False,
        loop_count: int = -1,
        delay: float = 0.0,
        on_complete: Callable = None,
        on_frame: Callable = None,
    ) -> str:
        """Play a custom animation."""
        anim = Animation(
            name=name, target=target, keyframes=keyframes,
            duration_sec=duration, loop=loop, loop_count=loop_count,
            delay_sec=delay, on_complete=on_complete, on_frame=on_frame,
            started_at=time.time(),
        )
        self._animations[name] = anim
        self._stats["animations_played"] += 1
        return name

    def play_preset(self, preset_name: str, target: str = "avatar",
                    on_complete: Callable = None, **kwargs) -> Optional[str]:
        """Play a pre-built animation preset."""
        builder = self._presets.get(preset_name)
        if not builder:
            logger.warning(f"Unknown preset: {preset_name}")
            return None
        anim = builder(target=target, on_complete=on_complete, **kwargs)
        self._animations[anim.name] = anim
        self._stats["animations_played"] += 1
        return anim.name

    def stop_animation(self, name: str):
        """Stop a specific animation."""
        if name in self._animations:
            self._animations[name].completed = True

    def cancel_all(self):
        for anim in self._animations.values():
            anim.completed = True

    # ── SEQUENCE ──────────────────────────────────────────────────────────────

    async def play_sequence(self, animations: List[Dict]) -> None:
        """Play animations one after another."""
        for anim_def in animations:
            preset   = anim_def.get("preset")
            target   = anim_def.get("target", "avatar")
            duration = anim_def.get("duration", 0.5)
            done     = asyncio.Event()

            if preset:
                self.play_preset(preset, target, on_complete=done.set)
            else:
                self.play(
                    name=f"seq_{time.time()}",
                    target=target,
                    keyframes=anim_def.get("keyframes", []),
                    duration=duration,
                    on_complete=done.set,
                )
            await asyncio.wait_for(done.wait(), timeout=duration + 2.0)

    # ── GET VALUE ─────────────────────────────────────────────────────────────

    def get(self, target: str, default: Any = None) -> Any:
        """Get current animated value for a property."""
        return self._values.get(target, default)

    def get_float(self, target: str, default: float = 0.0) -> float:
        return float(self.get(target, default))

    def get_color(self, target: str, default: Tuple = (1, 1, 1)) -> Tuple:
        return self.get(target, default)

    # ── PRESETS ───────────────────────────────────────────────────────────────

    def _preset_fade_in(self, target: str, duration: float = 0.5,
                         on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"fade_in_{target}", target=f"{target}.opacity",
            keyframes=[Keyframe(0.0, 0.0, Easing.ease_out_quad),
                       Keyframe(1.0, 1.0, Easing.ease_out_quad)],
            duration_sec=duration, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_fade_out(self, target: str, duration: float = 0.4,
                          on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"fade_out_{target}", target=f"{target}.opacity",
            keyframes=[Keyframe(0.0, 1.0, Easing.linear),
                       Keyframe(1.0, 0.0, Easing.linear)],
            duration_sec=duration, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_pulse(self, target: str, duration: float = 1.0,
                       loop: bool = True, on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"pulse_{target}", target=f"{target}.scale",
            keyframes=[Keyframe(0.0, 1.0, Easing.ease_in_out_quad),
                       Keyframe(0.5, 1.08, Easing.ease_in_out_quad),
                       Keyframe(1.0, 1.0, Easing.ease_in_out_quad)],
            duration_sec=duration, loop=loop, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_slide_in(self, target: str, duration: float = 0.4,
                          direction: str = "right", on_complete: Callable = None, **kw) -> Animation:
        start_x = -400 if direction == "left" else 400
        return Animation(
            name=f"slide_in_{target}", target=f"{target}.position.x",
            keyframes=[Keyframe(0.0, start_x, Easing.ease_out_cubic),
                       Keyframe(1.0, 0.0,     Easing.ease_out_cubic)],
            duration_sec=duration, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_bounce_in(self, target: str, duration: float = 0.6,
                           on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"bounce_{target}", target=f"{target}.scale",
            keyframes=[Keyframe(0.0, 0.0, Easing.ease_out_bounce),
                       Keyframe(1.0, 1.0, Easing.ease_out_bounce)],
            duration_sec=duration, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_shake(self, target: str, duration: float = 0.4,
                       intensity: float = 10.0, on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"shake_{target}", target=f"{target}.position.x",
            keyframes=[
                Keyframe(0.0, 0.0,         Easing.linear),
                Keyframe(0.15, -intensity, Easing.linear),
                Keyframe(0.30,  intensity, Easing.linear),
                Keyframe(0.45, -intensity, Easing.linear),
                Keyframe(0.60,  intensity, Easing.linear),
                Keyframe(0.80, -intensity//2, Easing.linear),
                Keyframe(1.0, 0.0,         Easing.linear),
            ],
            duration_sec=duration, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_spin(self, target: str, duration: float = 1.0,
                      loop: bool = True, on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"spin_{target}", target=f"{target}.rotation",
            keyframes=[Keyframe(0.0, 0.0,   Easing.linear),
                       Keyframe(1.0, 360.0, Easing.linear)],
            duration_sec=duration, loop=loop, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_glow(self, target: str, duration: float = 1.5,
                      loop: bool = True, on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name=f"glow_{target}", target=f"{target}.glow_intensity",
            keyframes=[Keyframe(0.0, 0.3, Easing.ease_in_out_quad),
                       Keyframe(0.5, 1.0, Easing.ease_in_out_quad),
                       Keyframe(1.0, 0.3, Easing.ease_in_out_quad)],
            duration_sec=duration, loop=loop, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_wake_word(self, target: str = "avatar",
                           on_complete: Callable = None, **kw) -> Animation:
        """Dramatic wake-word detected animation."""
        return Animation(
            name="wake_word_anim", target=f"{target}.scale",
            keyframes=[Keyframe(0.0, 1.0,  Easing.ease_out_elastic),
                       Keyframe(0.2, 1.25, Easing.ease_out_elastic),
                       Keyframe(0.5, 1.1,  Easing.spring),
                       Keyframe(1.0, 1.0,  Easing.ease_out_quad)],
            duration_sec=0.6, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_speaking(self, target: str = "avatar", loop: bool = True,
                          on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name="speaking_anim", target=f"{target}.speak_level",
            keyframes=[Keyframe(0.0, 0.2, Easing.ease_in_out_quad),
                       Keyframe(0.25, 0.8, Easing.ease_in_out_quad),
                       Keyframe(0.5, 0.4, Easing.ease_in_out_quad),
                       Keyframe(0.75, 0.9, Easing.ease_in_out_quad),
                       Keyframe(1.0, 0.2, Easing.ease_in_out_quad)],
            duration_sec=0.4, loop=True, on_complete=on_complete, started_at=time.time(),
        )

    def _preset_thinking(self, target: str = "avatar", loop: bool = True,
                          on_complete: Callable = None, **kw) -> Animation:
        return Animation(
            name="thinking_anim", target=f"{target}.rotation",
            keyframes=[Keyframe(0.0, 0.0,  Easing.ease_in_out_quad),
                       Keyframe(1.0, 360.0, Easing.ease_in_out_quad)],
            duration_sec=2.0, loop=True, on_complete=on_complete, started_at=time.time(),
        )

    # ── EVENT TRIGGERS ────────────────────────────────────────────────────────

    def on_wake_word(self):
        """Trigger wake word animation sequence."""
        self.play_preset("wake", "avatar")
        self.play_preset("glow", "border", duration=0.5, loop=False)

    def on_speaking_start(self):
        self.play_preset("speaking", "avatar", loop=True)

    def on_speaking_stop(self):
        self.stop_animation("speaking_anim")
        self.play_preset("fade_out", "speaking_indicator", duration=0.2)

    def on_thinking_start(self):
        self.play_preset("thinking", "avatar", loop=True)

    def on_thinking_stop(self):
        self.stop_animation("thinking_anim")

    def on_emotion(self, emotion: str):
        emotion_presets = {
            "happy":      ("glow",    {"duration": 0.8}),
            "excited":    ("bounce_in", {}),
            "frustrated": ("shake",    {"intensity": 8.0}),
            "tired":      ("pulse",    {"duration": 2.0}),
        }
        preset_info = emotion_presets.get(emotion)
        if preset_info:
            preset, kwargs = preset_info
            self.play_preset(preset, "avatar", **kwargs)

    def get_stats(self) -> dict:
        active = sum(1 for a in self._animations.values() if not a.completed)
        return {**self._stats, "active_animations": active,
                "total_animations": len(self._animations)}

    def __repr__(self):
        active = sum(1 for a in self._animations.values() if not a.completed)
        return f"<AnimationEngine fps={self.fps} active={active}>"