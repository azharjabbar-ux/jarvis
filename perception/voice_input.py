"""Voice Input — Whisper STT with emotion detection"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — VOICE INPUT PROCESSOR                            ║
║                perception/voice_input.py                                     ║
║                                                                              ║
║  Real-time speech-to-text using Whisper (local) or cloud STT.               ║
║  Includes noise cancellation, VAD, emotion tagging per utterance.           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import io
import logging
import os
import time
import wave
from typing import Any, Dict, Optional

logger = logging.getLogger("JARVIS.VoiceInput")

STT_BACKENDS = ["whisper_local", "whisper_api", "google", "azure", "deepgram"]


class VoiceInputProcessor:
    """
    Converts spoken audio to text with emotion metadata.

    Pipeline:
    1. Capture audio via microphone (PyAudio)
    2. Voice Activity Detection (webrtcvad) — trim silence
    3. Noise reduction (noisereduce)
    4. Transcription (Whisper local → cloud fallback)
    5. Emotion detection hook → tags result
    6. Returns structured dict: {text, emotion, confidence, language, duration}

    Supports: streaming, file input, and single-shot recording.
    """

    def __init__(
        self,
        emotion_detector=None,
        language: str = "auto",
        whisper_model: str = None,
        sample_rate: int = 16000,
        timeout_sec: float = 10.0,
        silence_timeout: float = 2.0,
    ):
        self.emotion_detector = emotion_detector
        self.language         = language
        self.whisper_model    = whisper_model or os.getenv("WHISPER_MODEL", "base")
        self.sample_rate      = sample_rate
        self.timeout_sec      = timeout_sec
        self.silence_timeout  = silence_timeout
        self._whisper         = None
        self._backend         = None
        self._stats = {"recordings": 0, "transcriptions": 0, "errors": 0, "total_words": 0}

    async def initialize(self):
        await self._load_whisper()
        logger.info(f"VoiceInput ready | backend={self._backend} model={self.whisper_model}")

    # ── WHISPER LOADING ───────────────────────────────────────────────────────

    async def _load_whisper(self):
        """Load Whisper model in thread pool."""
        try:
            import whisper
            loop = asyncio.get_event_loop()
            self._whisper = await loop.run_in_executor(
                None, lambda: whisper.load_model(self.whisper_model)
            )
            self._backend = "whisper_local"
            logger.info(f"Whisper {self.whisper_model} loaded ✅")
        except ImportError:
            try:
                import faster_whisper
                from faster_whisper import WhisperModel
                loop = asyncio.get_event_loop()
                self._whisper = await loop.run_in_executor(
                    None, lambda: WhisperModel(self.whisper_model, device="auto", compute_type="auto")
                )
                self._backend = "faster_whisper"
                logger.info(f"Faster-Whisper {self.whisper_model} loaded ✅")
            except ImportError:
                logger.warning("Whisper not available — using speech_recognition fallback")
                self._backend = "speech_recognition"

    # ── MAIN LISTEN METHOD ────────────────────────────────────────────────────

    async def listen(
        self,
        timeout: float = None,
        audio_file: str = None,
    ) -> Dict[str, Any]:
        """
        Listen for voice input and return transcription result.

        Returns:
            {
                "text": str,
                "emotion": str,
                "confidence": float,
                "language": str,
                "duration": float,
                "words": int,
            }
        """
        self._stats["recordings"] += 1
        timeout = timeout or self.timeout_sec
        start   = time.time()

        try:
            if audio_file:
                audio_data = await self._load_audio_file(audio_file)
            else:
                audio_data = await self._capture_audio(timeout)

            if audio_data is None:
                return self._empty_result("No audio captured")

            text, confidence, lang = await self._transcribe(audio_data)
            duration = time.time() - start

            if not text or not text.strip():
                return self._empty_result("Empty transcription")

            self._stats["transcriptions"] += 1
            self._stats["total_words"] += len(text.split())

            # Emotion detection
            emotion = "neutral"
            if self.emotion_detector and text:
                emotion = await self.emotion_detector.detect_from_text(text)

            result = {
                "text": text.strip(),
                "emotion": emotion,
                "confidence": confidence,
                "language": lang or self.language,
                "duration": round(duration, 2),
                "words": len(text.split()),
            }
            logger.info(f"Transcribed: '{text[:60]}' | emotion={emotion} conf={confidence:.2f}")
            return result

        except Exception as e:
            self._stats["errors"] += 1
            logger.error(f"Voice input error: {e}")
            return self._empty_result(str(e))

    # ── AUDIO CAPTURE ─────────────────────────────────────────────────────────

    async def _capture_audio(self, timeout: float) -> Optional[bytes]:
        """Record audio with VAD-based silence detection."""
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(None, lambda: self._record_with_vad(timeout))
        except Exception as e:
            logger.error(f"Audio capture error: {e}")
            return None

    def _record_with_vad(self, timeout: float) -> Optional[bytes]:
        """Blocking audio capture with WebRTC VAD silence detection."""
        try:
            import pyaudio, webrtcvad, noisereduce as nr, numpy as np
            vad = webrtcvad.Vad(2)   # aggressiveness 0–3
            pa  = pyaudio.PyAudio()
            stream = pa.open(
                rate=self.sample_rate, channels=1,
                format=pyaudio.paInt16, input=True,
                frames_per_buffer=320,
            )
            frames       = []
            silent_frames = 0
            max_silent   = int(self.silence_timeout * self.sample_rate / 320)
            max_frames   = int(timeout * self.sample_rate / 320)
            speech_started = False
            logger.debug("Recording audio...")

            for _ in range(max_frames):
                frame = stream.read(320, exception_on_overflow=False)
                is_speech = vad.is_speech(frame, self.sample_rate)
                if is_speech:
                    speech_started = True
                    silent_frames  = 0
                    frames.append(frame)
                elif speech_started:
                    frames.append(frame)
                    silent_frames += 1
                    if silent_frames > max_silent:
                        break

            stream.stop_stream()
            stream.close()
            pa.terminate()

            if not frames:
                return None

            # Noise reduction
            raw  = b"".join(frames)
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            try:
                reduced = nr.reduce_noise(y=data, sr=self.sample_rate)
                return reduced.astype(np.int16).tobytes()
            except Exception:
                return raw

        except ImportError as e:
            logger.warning(f"Audio deps missing ({e}) — using speech_recognition")
            return self._record_sr_fallback(timeout)
        except Exception as e:
            logger.error(f"VAD record error: {e}")
            return self._record_sr_fallback(timeout)

    def _record_sr_fallback(self, timeout: float) -> Optional[bytes]:
        """speech_recognition fallback recording."""
        try:
            import speech_recognition as sr
            r = sr.Recognizer()
            with sr.Microphone(sample_rate=self.sample_rate) as source:
                r.adjust_for_ambient_noise(source, duration=0.3)
                audio = r.listen(source, timeout=timeout, phrase_time_limit=timeout)
            return audio.get_wav_data()
        except Exception as e:
            logger.error(f"SR fallback record error: {e}")
            return None

    # ── TRANSCRIPTION ─────────────────────────────────────────────────────────

    async def _transcribe(self, audio_data: bytes):
        """Transcribe audio bytes → (text, confidence, language)."""
        loop = asyncio.get_event_loop()

        if self._backend == "whisper_local":
            return await loop.run_in_executor(None, lambda: self._whisper_transcribe(audio_data))
        elif self._backend == "faster_whisper":
            return await loop.run_in_executor(None, lambda: self._faster_whisper_transcribe(audio_data))
        elif self._backend == "speech_recognition":
            return await self._sr_transcribe(audio_data)
        else:
            return await self._cloud_transcribe(audio_data)

    def _whisper_lang(self):
        """Whisper wants a bare 2-letter code ('en'), not a locale ('en-US')."""
        if not self.language or self.language == "auto":
            return None
        return self.language.split("-")[0].lower()

    def _whisper_transcribe(self, audio_data: bytes):
        import numpy as np, io, soundfile as sf
        try:
            audio_np, _ = sf.read(io.BytesIO(audio_data), dtype="float32")
        except Exception:
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

        lang = self._whisper_lang()
        opts = {"language": lang, "task": "transcribe"}
        result = self._whisper.transcribe(audio_np, **opts)
        text = result.get("text", "").strip()
        lang = result.get("language", "en")
        segments = result.get("segments", [])
        avg_conf = sum(s.get("avg_logprob", -1) for s in segments) / max(1, len(segments))
        confidence = min(1.0, max(0.0, (avg_conf + 1.0)))
        return text, confidence, lang

    def _faster_whisper_transcribe(self, audio_data: bytes):
        import numpy as np, io, soundfile as sf
        try:
            audio_np, _ = sf.read(io.BytesIO(audio_data), dtype="float32")
        except Exception:
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

        lang = self._whisper_lang()
        segments, info = self._whisper.transcribe(audio_np, language=lang)
        text = " ".join([s.text for s in segments]).strip()
        return text, 0.9, info.language

    async def _sr_transcribe(self, audio_data: bytes):
        try:
            import speech_recognition as sr
            r     = sr.Recognizer()
            audio = sr.AudioData(audio_data, self.sample_rate, 2)
            text  = r.recognize_google(audio, language=self.language if self.language != "auto" else "en-US")
            return text, 0.8, "en"
        except Exception as e:
            logger.debug(f"SR transcribe error: {e}")
            return "", 0.0, "en"

    async def _cloud_transcribe(self, audio_data: bytes):
        """OpenAI Whisper API fallback."""
        openai_key = os.getenv("OPENAI_API_KEY", "")
        if not openai_key:
            return "", 0.0, "en"
        try:
            import httpx
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    files={"file": ("audio.wav", audio_data, "audio/wav")},
                    data={"model": "whisper-1"},
                )
                text = r.json().get("text", "")
                return text, 0.9, "en"
        except Exception as e:
            logger.error(f"Cloud transcribe error: {e}")
            return "", 0.0, "en"

    async def _load_audio_file(self, path: str) -> Optional[bytes]:
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return f.read()

    def _empty_result(self, reason: str = "") -> Dict[str, Any]:
        return {"text": "", "emotion": "neutral", "confidence": 0.0,
                "language": "en", "duration": 0.0, "words": 0, "error": reason}

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend, "model": self.whisper_model}

    def __repr__(self):
        return f"<VoiceInput backend={self._backend} transcriptions={self._stats['transcriptions']}>"