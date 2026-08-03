"""Typing Analyzer — Behavioral biometrics from typing rhythm"""
"""JARVIS — Typing Analyzer | perception/typing_analyzer.py
Behavioral biometrics from keyboard dynamics: speed, rhythm, stress.
"""
import asyncio, logging, time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.TypingAnalyzer")


class TypingAnalyzer:
    """
    Non-intrusive typing behavior analysis.

    Metrics tracked:
    - Words per minute (WPM)
    - Characters per minute (CPM)
    - Inter-key delay (rhythm regularity)
    - Error rate (backspace frequency)
    - Burst vs pause patterns
    - Session WPM trend (rising = energized, falling = tired)

    Used for:
    - Fatigue detection
    - Behavioral biometric authentication
    - Stress/emotion inference
    - Proactive suggestions
    """

    def __init__(self, memory_manager=None, window_size: int = 60):
        self.memory         = memory_manager
        self.window_size    = window_size   # seconds
        self._key_events: deque = deque(maxlen=500)
        self._word_times: deque = deque(maxlen=200)
        self._backspaces    = 0
        self._total_keys    = 0
        self._session_start = time.time()
        self._baseline_wpm: Optional[float] = None
        self._stats = {"sessions": 1, "total_keys": 0, "total_words": 0}

    async def initialize(self):
        if self.memory:
            baseline = await self.memory.behavioral.get("typing_baseline_wpm")
            if baseline:
                self._baseline_wpm = float(baseline)
        logger.info(f"TypingAnalyzer ready | baseline_wpm={self._baseline_wpm}")

    # ── KEY EVENT RECORDING ───────────────────────────────────────────────────

    def record_keypress(self, key: str = "", is_space: bool = False, is_backspace: bool = False):
        """Record a single key press event."""
        now = time.time()
        self._key_events.append({"t": now, "k": key, "bs": is_backspace, "sp": is_space})
        self._total_keys += 1
        self._stats["total_keys"] += 1

        if is_backspace:
            self._backspaces += 1
        if is_space:
            self._word_times.append(now)
            self._stats["total_words"] += 1

    def record_keystroke_hook(self):
        """Attach pynput keyboard listener (call once on startup)."""
        try:
            from pynput import keyboard

            def on_press(key):
                try:
                    char = key.char if hasattr(key, 'char') and key.char else ""
                    is_space  = key == keyboard.Key.space
                    is_bs     = key == keyboard.Key.backspace
                    self.record_keypress(char, is_space, is_bs)
                except Exception:
                    pass

            listener = keyboard.Listener(on_press=on_press)
            listener.daemon = True
            listener.start()
            logger.info("Keyboard listener attached ✅")
            return listener
        except ImportError:
            logger.warning("pynput not installed — typing analysis limited")
            return None

    # ── METRICS ───────────────────────────────────────────────────────────────

    def get_current_wpm(self, window_sec: float = 60) -> float:
        """Words per minute in the last N seconds."""
        now    = time.time()
        cutoff = now - window_sec
        recent_words = sum(1 for t in self._word_times if t >= cutoff)
        elapsed = min(window_sec, now - self._session_start)
        if elapsed < 5:
            return 0.0
        return round(recent_words / (elapsed / 60), 1)

    def get_current_cpm(self, window_sec: float = 60) -> float:
        """Characters per minute in the last N seconds."""
        now    = time.time()
        cutoff = now - window_sec
        recent = sum(1 for e in self._key_events if e["t"] >= cutoff and not e["bs"])
        elapsed = min(window_sec, now - self._session_start)
        if elapsed < 5:
            return 0.0
        return round(recent / (elapsed / 60), 1)

    def get_error_rate(self) -> float:
        """Fraction of keystrokes that are backspaces."""
        if self._total_keys == 0:
            return 0.0
        return round(self._backspaces / self._total_keys, 3)

    def get_rhythm_regularity(self) -> float:
        """
        Measures typing rhythm consistency (0=erratic, 1=perfectly regular).
        Based on standard deviation of inter-key delays.
        """
        if len(self._key_events) < 10:
            return 1.0
        times = [e["t"] for e in list(self._key_events)[-50:]]
        delays = [times[i+1] - times[i] for i in range(len(times)-1)]
        delays = [d for d in delays if d < 2.0]   # exclude pauses > 2s
        if not delays:
            return 1.0
        import statistics
        try:
            mean = statistics.mean(delays)
            std  = statistics.stdev(delays)
            cv   = std / mean if mean > 0 else 0
            return round(max(0.0, 1.0 - min(cv, 1.0)), 3)
        except Exception:
            return 1.0

    def get_burst_pause_ratio(self) -> float:
        """Ratio of active typing time vs pause time."""
        if len(self._key_events) < 5:
            return 1.0
        times  = [e["t"] for e in self._key_events]
        active = 0
        paused = 0
        for i in range(1, len(times)):
            gap = times[i] - times[i-1]
            if gap < 0.5:
                active += gap
            else:
                paused += gap
        total = active + paused
        return round(active / total, 3) if total > 0 else 1.0

    def detect_stress(self) -> str:
        """Infer stress level from typing patterns."""
        wpm       = self.get_current_wpm()
        error_rate = self.get_error_rate()
        rhythm    = self.get_rhythm_regularity()
        baseline  = self._baseline_wpm or wpm

        score = 0
        if wpm > baseline * 1.25 and error_rate > 0.08:
            score += 2   # fast + lots of errors = stressed
        if rhythm < 0.5:
            score += 1   # erratic rhythm
        if wpm < baseline * 0.65:
            score += 2   # much slower than usual = tired/bored
        if error_rate > 0.12:
            score += 1

        if score >= 4:   return "high_stress"
        if score >= 2:   return "mild_stress"
        if score == 0 and wpm > baseline * 1.1:
            return "energized"
        return "normal"

    def get_wpm_trend(self, windows: int = 3) -> str:
        """Is typing speed increasing, decreasing, or stable?"""
        now = time.time()
        segment = 120   # 2-min windows
        wpm_segments = []
        for i in range(windows, 0, -1):
            start  = now - i * segment
            end    = now - (i-1) * segment
            words  = sum(1 for t in self._word_times if start <= t < end)
            wpm_segments.append(words / (segment / 60))

        if len(wpm_segments) < 2:
            return "stable"
        if wpm_segments[-1] > wpm_segments[0] * 1.1:
            return "increasing"
        elif wpm_segments[-1] < wpm_segments[0] * 0.9:
            return "decreasing"
        return "stable"

    # ── BASELINE LEARNING ─────────────────────────────────────────────────────

    async def update_baseline(self):
        """Update WPM baseline in memory after a good typing session."""
        wpm = self.get_current_wpm()
        if wpm > 20:   # only update if meaningful typing happened
            self._baseline_wpm = wpm
            if self.memory:
                await self.memory.behavioral.set("typing_baseline_wpm", str(wpm))
                await self.memory.behavioral.log_typing_speed(self.get_current_cpm())

    # ── FULL REPORT ───────────────────────────────────────────────────────────

    def get_full_report(self) -> Dict[str, Any]:
        return {
            "wpm": self.get_current_wpm(),
            "cpm": self.get_current_cpm(),
            "error_rate": self.get_error_rate(),
            "rhythm_regularity": self.get_rhythm_regularity(),
            "burst_pause_ratio": self.get_burst_pause_ratio(),
            "stress_level": self.detect_stress(),
            "wpm_trend": self.get_wpm_trend(),
            "baseline_wpm": self._baseline_wpm,
            "session_keys": self._total_keys,
            "session_words": len(self._word_times),
        }

    def get_stats(self) -> dict:
        return {**self._stats, "current_wpm": self.get_current_wpm(),
                "stress": self.detect_stress(), "error_rate": self.get_error_rate()}

    def __repr__(self):
        return f"<TypingAnalyzer wpm={self.get_current_wpm()} stress={self.detect_stress()}>"