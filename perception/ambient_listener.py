"""Ambient Listener — Passive background sound monitoring"""
"""JARVIS — Ambient Listener | perception/ambient_listener.py
Passive background audio monitoring: phone rings, alarms, doorbells, music.
"""
import asyncio, logging, os, threading, time
from typing import Any, Callable, Coroutine, Dict, List, Optional
logger = logging.getLogger("JARVIS.AmbientListener")

AMBIENT_PATTERNS = {
    "phone_ring":   {"freq_range": (400, 500), "pattern": "periodic", "action": "phone_call_detected"},
    "alarm":        {"freq_range": (800, 1200), "pattern": "periodic", "action": "alarm_detected"},
    "doorbell":     {"freq_range": (700, 900), "pattern": "short", "action": "doorbell_detected"},
    "loud_noise":   {"freq_range": (0, 8000), "pattern": "burst", "action": "loud_event_detected"},
    "silence":      {"freq_range": (0, 50), "pattern": "sustained", "action": "silence_detected"},
    "music":        {"freq_range": (80, 8000), "pattern": "sustained_varied", "action": "music_detected"},
    "speech":       {"freq_range": (300, 3400), "pattern": "varied", "action": "speech_detected"},
}


class AmbientListener:
    """
    Passive ambient sound monitoring.

    Listens continuously in background without active STT.
    Detects: phone rings, alarms, doorbells, loud events, silence, music.
    Fires event callbacks to master_brain via event_bus.

    Uses energy + frequency analysis — NOT recording/storing audio.
    """

    def __init__(
        self,
        callback: Callable = None,
        master_brain=None,
        event_bus=None,
        sample_rate: int = 16000,
        frame_duration_ms: int = 100,
        energy_threshold: float = 0.02,
    ):
        self.callback         = callback
        self.master_brain     = master_brain
        self.event_bus        = event_bus
        self.sample_rate      = sample_rate
        self.frame_duration   = frame_duration_ms / 1000
        self.energy_threshold = energy_threshold
        self._running         = False
        self._thread: Optional[threading.Thread] = None
        self._loop            = None
        self._last_events: Dict[str, float] = {}    # event_type → last_fired
        self._event_cooldown  = 5.0                 # seconds between same event
        self._noise_history: List[float] = []
        self._ambient_baseline = 0.0
        self._enabled         = os.getenv("ENABLE_AMBIENT_LISTENER", "true").lower() == "true"
        self._stats = {"frames_processed": 0, "events_fired": 0, "by_type": {}}

    async def start(self):
        if not self._enabled:
            logger.info("AmbientListener disabled via config")
            return
        self._running = True
        self._loop    = asyncio.get_event_loop()
        self._thread  = threading.Thread(
            target=self._capture_loop, daemon=True, name="AmbientThread"
        )
        self._thread.start()
        logger.info("AmbientListener started — passive monitoring active")

    async def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
        logger.info("AmbientListener stopped")

    # ── CAPTURE LOOP ──────────────────────────────────────────────────────────

    def _capture_loop(self):
        """Background thread — continuously samples audio environment."""
        try:
            import pyaudio, numpy as np
            frames_per_buffer = int(self.sample_rate * self.frame_duration)
            pa = pyaudio.PyAudio()
            stream = pa.open(
                rate=self.sample_rate, channels=1,
                format=pyaudio.paFloat32, input=True,
                frames_per_buffer=frames_per_buffer,
            )
            logger.info("Ambient audio stream open")
            # Calibrate baseline (first 3 seconds)
            baseline_frames = []
            for _ in range(30):
                data = stream.read(frames_per_buffer, exception_on_overflow=False)
                audio = np.frombuffer(data, dtype=np.float32)
                baseline_frames.append(float(np.sqrt(np.mean(audio ** 2))))
            self._ambient_baseline = sum(baseline_frames) / len(baseline_frames)
            logger.info(f"Ambient baseline calibrated: {self._ambient_baseline:.4f}")

            while self._running:
                try:
                    data  = stream.read(frames_per_buffer, exception_on_overflow=False)
                    audio = np.frombuffer(data, dtype=np.float32)
                    self._analyze_frame(audio)
                    self._stats["frames_processed"] += 1
                except Exception as e:
                    logger.debug(f"Frame read error: {e}")
                    time.sleep(0.1)

            stream.stop_stream()
            stream.close()
            pa.terminate()
        except ImportError:
            logger.warning("pyaudio not installed — ambient listening disabled")
            while self._running:
                time.sleep(1)
        except Exception as e:
            logger.error(f"Ambient listener error: {e}")

    # ── AUDIO ANALYSIS ────────────────────────────────────────────────────────

    def _analyze_frame(self, audio):
        """Analyze audio frame for ambient events."""
        try:
            import numpy as np
            rms = float(np.sqrt(np.mean(audio ** 2)))
            self._noise_history.append(rms)
            if len(self._noise_history) > 100:
                self._noise_history.pop(0)

            relative_energy = rms / (self._ambient_baseline + 1e-8)

            # Detect silence
            if rms < 0.001 and relative_energy < 0.1:
                self._maybe_fire("silence", {"energy": rms})
                return

            # Detect loud sudden event
            if relative_energy > 10.0 and rms > 0.1:
                self._maybe_fire("loud_noise", {"energy": rms, "relative": relative_energy})

            # Frequency analysis for specific sounds
            if len(audio) >= 256:
                freqs = np.fft.rfftfreq(len(audio), d=1.0 / self.sample_rate)
                fft   = np.abs(np.fft.rfft(audio))

                # Phone ring: energy concentrated 400-500 Hz, periodic
                phone_energy = self._band_energy(fft, freqs, 400, 500)
                if phone_energy > 0.3 and relative_energy > 3.0:
                    self._maybe_fire("phone_ring", {"band_energy": phone_energy})

                # Alarm: 800-1200 Hz
                alarm_energy = self._band_energy(fft, freqs, 800, 1200)
                if alarm_energy > 0.4 and relative_energy > 5.0:
                    self._maybe_fire("alarm", {"band_energy": alarm_energy})

                # Speech: 300-3400 Hz sustained
                speech_energy = self._band_energy(fft, freqs, 300, 3400)
                if speech_energy > 0.5 and rms > 0.01 and relative_energy > 2.0:
                    self._maybe_fire("speech_nearby", {"band_energy": speech_energy})

                # Music: broad frequency content
                broad_energy = self._band_energy(fft, freqs, 80, 8000)
                if broad_energy > 0.6 and rms > 0.005:
                    self._maybe_fire("music", {"band_energy": broad_energy})

        except Exception as e:
            logger.debug(f"Frame analysis error: {e}")

    def _band_energy(self, fft, freqs, low_hz: float, high_hz: float) -> float:
        """Return fraction of energy in a frequency band."""
        try:
            import numpy as np
            mask  = (freqs >= low_hz) & (freqs <= high_hz)
            band  = fft[mask]
            total = np.sum(fft) + 1e-8
            return float(np.sum(band) / total)
        except Exception:
            return 0.0

    # ── EVENT FIRING ──────────────────────────────────────────────────────────

    def _maybe_fire(self, event_type: str, data: Dict = None):
        """Fire event if cooldown has passed."""
        now  = time.time()
        last = self._last_events.get(event_type, 0.0)
        if (now - last) < self._event_cooldown:
            return
        self._last_events[event_type] = now
        self._stats["events_fired"] += 1
        self._stats["by_type"][event_type] = self._stats["by_type"].get(event_type, 0) + 1
        logger.info(f"🔊 Ambient event: {event_type} | {data}")

        payload = {"event_type": event_type, **(data or {}), "timestamp": now}
        if self._loop and self._loop.is_running():
            if self.callback:
                asyncio.run_coroutine_threadsafe(
                    self.callback(event_type, payload), self._loop
                )
            if self.event_bus:
                asyncio.run_coroutine_threadsafe(
                    self.event_bus.publish(f"ambient.{event_type}", payload, source="AmbientListener"),
                    self._loop
                )

    # ── MANUAL EVENTS ─────────────────────────────────────────────────────────

    async def simulate_event(self, event_type: str, data: Dict = None):
        """Manually trigger an ambient event (for testing)."""
        self._maybe_fire(event_type, data or {})

    def set_cooldown(self, event_type: str, seconds: float):
        """Set custom cooldown for a specific event type."""
        self._last_events[event_type] = time.time() - (self._event_cooldown - seconds)

    def get_noise_level(self) -> str:
        if not self._noise_history:
            return "unknown"
        avg = sum(self._noise_history[-10:]) / min(10, len(self._noise_history))
        if avg < 0.001:   return "silent"
        if avg < 0.01:    return "quiet"
        if avg < 0.05:    return "moderate"
        if avg < 0.15:    return "loud"
        return "very_loud"

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "running": self._running,
            "noise_level": self.get_noise_level(),
            "baseline": round(self._ambient_baseline, 5),
        }

    def __repr__(self):
        return f"<AmbientListener running={self._running} events={self._stats['events_fired']}>"