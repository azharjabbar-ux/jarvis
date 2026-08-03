"""Wake Word Detector — Always-on Hey Jarvis detection"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — WAKE WORD DETECTOR                               ║
║                perception/wake_word.py                                       ║
║                                                                              ║
║  Always-on "Hey Jarvis" detection. Supports Porcupine, OpenWakeWord,        ║
║  and a simple energy-based fallback. Runs in background thread.             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import threading
import time
from typing import Callable, Coroutine, Optional

logger = logging.getLogger("JARVIS.WakeWord")


class WakeWordDetector:
    """
    Always-on wake word engine.

    Backend priority:
    1. Porcupine (pvporcupine) — most accurate, needs Picovoice key
    2. OpenWakeWord              — free, open-source
    3. Energy + keyword fallback — no deps, basic accuracy

    Runs audio capture in a background daemon thread.
    Fires async callback when wake word is detected.
    """

    def __init__(
        self,
        callback: Callable[[], Coroutine],
        wake_word: str = "hey jarvis",
        sensitivity: float = 0.7,
        sample_rate: int = 16000,
        frame_length: int = 512,
    ):
        self.callback      = callback
        self.wake_word     = wake_word.lower()
        self.sensitivity   = sensitivity
        self.sample_rate   = sample_rate
        self.frame_length  = frame_length
        self._running      = False
        self._thread: Optional[threading.Thread] = None
        self._backend      = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._detections   = 0
        self._last_detect  = 0.0
        self._cooldown_sec = 2.0   # prevent double-triggers
        logger.info(f"WakeWordDetector: phrase='{wake_word}' sensitivity={sensitivity}")

    # ── LIFECYCLE ─────────────────────────────────────────────────────────────

    async def start(self):
        self._running = True
        self._loop    = asyncio.get_event_loop()
        backend       = await self._select_backend()
        self._backend = backend
        self._thread  = threading.Thread(
            target=self._capture_loop, args=(backend,), daemon=True, name="WakeWordThread"
        )
        self._thread.start()
        logger.info(f"WakeWordDetector started | backend={backend}")

    async def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
        logger.info("WakeWordDetector stopped")

    # ── BACKEND SELECTION ─────────────────────────────────────────────────────

    async def _select_backend(self) -> str:
        # Try Porcupine first
        pico_key = os.getenv("PORCUPINE_ACCESS_KEY", "")
        if pico_key:
            try:
                import pvporcupine
                logger.info("Using Porcupine backend ✅")
                return "porcupine"
            except ImportError:
                pass

        # Try OpenWakeWord
        try:
            import openwakeword
            logger.info("Using OpenWakeWord backend ✅")
            return "openwakeword"
        except ImportError:
            pass

        # Energy-based fallback
        logger.warning("Wake word: using energy+keyword fallback (limited accuracy)")
        return "energy_fallback"

    # ── CAPTURE LOOP ──────────────────────────────────────────────────────────

    def _capture_loop(self, backend: str):
        """Runs in background thread — captures audio and checks for wake word."""
        logger.info(f"Audio capture thread started [{backend}]")
        try:
            if backend == "porcupine":
                self._porcupine_loop()
            elif backend == "openwakeword":
                self._openwakeword_loop()
            else:
                self._energy_fallback_loop()
        except Exception as e:
            logger.error(f"Wake word capture loop crashed: {e}", exc_info=True)

    def _porcupine_loop(self):
        import pvporcupine, pyaudio, struct
        porcupine = pvporcupine.create(
            access_key=os.getenv("PORCUPINE_ACCESS_KEY"),
            keywords=["jarvis"],
            sensitivities=[self.sensitivity],
        )
        pa  = pyaudio.PyAudio()
        stream = pa.open(
            rate=porcupine.sample_rate,
            channels=1,
            format=pyaudio.paInt16,
            input=True,
            frames_per_buffer=porcupine.frame_length,
        )
        logger.info("Porcupine listening...")
        try:
            while self._running:
                pcm  = stream.read(porcupine.frame_length, exception_on_overflow=False)
                pcm  = struct.unpack_from(f"{porcupine.frame_length}h", pcm)
                result = porcupine.process(pcm)
                if result >= 0:
                    self._on_detection()
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()
            porcupine.delete()

    def _openwakeword_loop(self):
        import numpy as np
        import pyaudio
        from openwakeword.model import Model
        oww    = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
        pa     = pyaudio.PyAudio()
        stream = pa.open(rate=16000, channels=1, format=pyaudio.paInt16,
                         input=True, frames_per_buffer=1280)
        logger.info("OpenWakeWord listening...")
        try:
            while self._running:
                audio = np.frombuffer(stream.read(1280, exception_on_overflow=False), dtype=np.int16)
                pred  = oww.predict(audio)
                for mdl, score in pred.items():
                    if score >= self.sensitivity:
                        self._on_detection()
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

    def _energy_fallback_loop(self):
        """Basic energy threshold + STT keyword detection fallback."""
        try:
            import speech_recognition as sr
            r = sr.Recognizer()
            r.energy_threshold = 300
            r.dynamic_energy_threshold = True
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=1)
                logger.info("Energy fallback: listening for wake phrase...")
                while self._running:
                    try:
                        audio = r.listen(source, timeout=2, phrase_time_limit=3)
                        text  = r.recognize_google(audio).lower()
                        if any(p in text for p in ["hey jarvis", "jarvis", "hey travis"]):
                            self._on_detection()
                    except sr.WaitTimeoutError:
                        pass
                    except sr.UnknownValueError:
                        pass
                    except Exception as e:
                        logger.debug(f"Fallback STT error: {e}")
                        time.sleep(0.5)
        except ImportError:
            logger.warning("speech_recognition not installed — wake word disabled")
            while self._running:
                time.sleep(1)

    # ── DETECTION HANDLER ─────────────────────────────────────────────────────

    def _on_detection(self):
        now = time.time()
        if (now - self._last_detect) < self._cooldown_sec:
            return
        self._last_detect = now
        self._detections += 1
        logger.info(f"🎤 Wake word detected! (#{self._detections})")
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.callback(), self._loop)

    def get_stats(self) -> dict:
        return {
            "backend": self._backend,
            "detections": self._detections,
            "running": self._running,
            "sensitivity": self.sensitivity,
        }

    def __repr__(self):
        return f"<WakeWordDetector backend={self._backend} detections={self._detections}>"