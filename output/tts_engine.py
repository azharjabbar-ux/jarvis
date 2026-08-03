"""TTS Engine — ElevenLabs/Coqui/pyttsx3 text-to-speech"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — TTS ENGINE                                       ║
║                output/tts_engine.py                                          ║
║                                                                              ║
║  Multi-backend text-to-speech with emotion-adaptive pitch/speed/tone.        ║
║  ElevenLabs → Coqui → pyttsx3 fallback chain. Voice cloning support.        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import io
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.TTSEngine")

# Emotion → voice parameter mapping
EMOTION_VOICE_PARAMS = {
    "neutral":    {"stability": 0.75, "similarity": 0.75, "style": 0.0,  "speed": 1.0,  "pitch": 1.0},
    "happy":      {"stability": 0.55, "similarity": 0.80, "style": 0.4,  "speed": 1.1,  "pitch": 1.05},
    "excited":    {"stability": 0.45, "similarity": 0.75, "style": 0.6,  "speed": 1.2,  "pitch": 1.1},
    "sad":        {"stability": 0.85, "similarity": 0.85, "style": 0.1,  "speed": 0.88, "pitch": 0.93},
    "angry":      {"stability": 0.40, "similarity": 0.70, "style": 0.5,  "speed": 1.05, "pitch": 0.97},
    "frustrated": {"stability": 0.50, "similarity": 0.75, "style": 0.3,  "speed": 0.95, "pitch": 0.95},
    "stressed":   {"stability": 0.55, "similarity": 0.75, "style": 0.2,  "speed": 1.05, "pitch": 1.0},
    "calm":       {"stability": 0.90, "similarity": 0.80, "style": 0.05, "speed": 0.92, "pitch": 0.97},
    "warm":       {"stability": 0.80, "similarity": 0.80, "style": 0.2,  "speed": 0.95, "pitch": 0.98},
    "attentive":  {"stability": 0.70, "similarity": 0.78, "style": 0.1,  "speed": 0.95, "pitch": 1.0},
    "tired":      {"stability": 0.88, "similarity": 0.82, "style": 0.0,  "speed": 0.85, "pitch": 0.92},
    "empathetic": {"stability": 0.82, "similarity": 0.82, "style": 0.15, "speed": 0.90, "pitch": 0.96},
    "professional":{"stability":0.80, "similarity": 0.75, "style": 0.05, "speed": 0.97, "pitch": 1.0},
    "friendly":   {"stability": 0.70, "similarity": 0.78, "style": 0.25, "speed": 1.0,  "pitch": 1.0},
}

# Tone → fallback emotion if no emotion given
TONE_EMOTION_MAP = {
    "warm":        "warm",
    "friendly":    "friendly",
    "professional":"professional",
    "empathetic":  "empathetic",
    "attentive":   "attentive",
    "concise":     "calm",
    "casual":      "happy",
    "excited":     "excited",
    "motivational":"excited",
}


@dataclass
class TTSRequest:
    text: str
    emotion: str = "neutral"
    tone: str    = "friendly"
    priority: int = 5
    request_id: str = field(default_factory=lambda: str(__import__("uuid").uuid4())[:8])


class TTSEngine:
    """
    Adaptive text-to-speech engine for JARVIS.

    Backend priority:
    1. ElevenLabs  — best quality, cloud, emotion-adaptive
    2. Coqui TTS   — local, decent quality, XTTS v2 voice cloning
    3. Azure TTS   — cloud fallback with SSML emotion support
    4. pyttsx3     — always-available offline fallback

    Features:
    - Emotion-aware voice parameters (pitch, speed, stability)
    - Async non-blocking speech queue
    - Audio caching for repeated phrases
    - Interrupt in-progress speech
    - Volume control
    - SSML markup support
    """

    def __init__(self, volume: float = 1.0):
        self.volume          = volume
        self._backend        = None
        self._speak_queue: asyncio.Queue = asyncio.Queue()
        self._cache: Dict[str, bytes]    = {}
        self._cache_max      = 50
        self._speaking       = False
        self._interrupt_flag = False
        self._worker_task: Optional[asyncio.Task] = None
        self._el_client      = None       # ElevenLabs client
        self._coqui_model    = None       # Coqui TTS model
        self._pyttsx_engine  = None       # pyttsx3 engine
        self._stats = {"speaks": 0, "cache_hits": 0, "errors": 0, "chars_spoken": 0}
        self._eleven_key     = os.getenv("ELEVENLABS_API_KEY", "")
        self._eleven_voice   = os.getenv("ELEVENLABS_VOICE_ID", "")
        self._azure_key      = os.getenv("AZURE_SPEECH_KEY", "")
        self._azure_region   = os.getenv("AZURE_SPEECH_REGION", "eastus")

    # ── INITIALIZATION ────────────────────────────────────────────────────────

    async def initialize(self):
        self._backend = await self._select_backend()
        self._worker_task = asyncio.create_task(self._speech_worker())
        logger.info(f"TTSEngine ready | backend={self._backend}")

    async def _select_backend(self) -> str:
        # ElevenLabs
        if self._eleven_key:
            try:
                from elevenlabs.client import ElevenLabs
                self._el_client = ElevenLabs(api_key=self._eleven_key)
                logger.info("ElevenLabs TTS connected ✅")
                return "elevenlabs"
            except ImportError:
                logger.info("elevenlabs package not installed")

        # Coqui TTS (local)
        try:
            from TTS.api import TTS
            loop = asyncio.get_event_loop()
            self._coqui_model = await loop.run_in_executor(
                None, lambda: TTS("tts_models/en/ljspeech/tacotron2-DDC")
            )
            logger.info("Coqui TTS loaded ✅")
            return "coqui"
        except ImportError:
            pass
        except Exception as e:
            logger.info(f"Coqui TTS unavailable: {e}")

        # Azure TTS
        if self._azure_key:
            try:
                import azure.cognitiveservices.speech as speechsdk
                logger.info("Azure TTS connected ✅")
                return "azure"
            except ImportError:
                pass

        # pyttsx3 fallback
        try:
            import pyttsx3
            self._pyttsx_engine = pyttsx3.init()
            self._pyttsx_engine.setProperty("rate", 175)
            self._pyttsx_engine.setProperty("volume", self.volume)
            logger.info("pyttsx3 TTS ready (offline fallback) ✅")
            return "pyttsx3"
        except Exception as e:
            logger.warning(f"pyttsx3 unavailable: {e}")

        return "none"

    # ── PUBLIC SPEAK API ──────────────────────────────────────────────────────

    async def speak(
        self,
        text: str,
        emotion: str = "neutral",
        tone: str    = "friendly",
        priority: int = 5,
        wait: bool   = False,
    ):
        """Queue text for speech output."""
        if not text or not text.strip():
            return
        if self._backend == "none":
            logger.warning(f"TTS unavailable — would say: {text[:60]}")
            return

        # Map tone to emotion if no specific emotion
        if emotion == "neutral" and tone in TONE_EMOTION_MAP:
            emotion = TONE_EMOTION_MAP[tone]

        req = TTSRequest(text=text.strip(), emotion=emotion, tone=tone, priority=priority)
        await self._speak_queue.put((priority, time.time(), req))
        self._stats["speaks"] += 1
        self._stats["chars_spoken"] += len(text)

        if wait:
            await self._wait_until_done()

    async def speak_urgent(self, text: str, emotion: str = "neutral"):
        """High-priority speech that interrupts current utterance."""
        await self.interrupt()
        await self.speak(text, emotion=emotion, priority=1, wait=True)

    async def interrupt(self):
        """Stop current speech immediately."""
        self._interrupt_flag = True
        await asyncio.sleep(0.05)
        self._interrupt_flag = False

    async def speak_ssml(self, ssml: str):
        """Speak using SSML markup (Azure/ElevenLabs only)."""
        if self._backend == "azure":
            await self._azure_speak_ssml(ssml)
        else:
            # Strip tags and speak plain
            import re
            plain = re.sub(r"<[^>]+>", "", ssml)
            await self.speak(plain)

    # ── SPEECH WORKER ─────────────────────────────────────────────────────────

    async def _speech_worker(self):
        """Async worker that processes speech queue."""
        logger.debug("TTS speech worker started")
        while True:
            try:
                _, _, req = await asyncio.wait_for(
                    self._speak_queue.get(), timeout=1.0
                )
                self._speaking = True
                await self._synthesize_and_play(req)
                self._speaking = False
                self._speak_queue.task_done()
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._stats["errors"] += 1
                self._speaking = False
                logger.error(f"TTS worker error: {e}")

    async def _synthesize_and_play(self, req: TTSRequest):
        """Synthesize audio and play it."""
        # Check cache
        cache_key = f"{req.text[:80]}_{req.emotion}"
        if cache_key in self._cache:
            self._stats["cache_hits"] += 1
            await self._play_audio(self._cache[cache_key])
            return

        # Get voice params for emotion
        params = EMOTION_VOICE_PARAMS.get(req.emotion, EMOTION_VOICE_PARAMS["neutral"])

        audio_data = None
        try:
            if self._backend == "elevenlabs":
                audio_data = await self._elevenlabs_synthesize(req.text, params)
            elif self._backend == "coqui":
                audio_data = await self._coqui_synthesize(req.text, params)
            elif self._backend == "azure":
                audio_data = await self._azure_synthesize(req.text, params, req.emotion)
            elif self._backend == "pyttsx3":
                await self._pyttsx3_speak(req.text, params)
                return
        except Exception as e:
            logger.error(f"Synthesis error ({self._backend}): {e}")
            await self._pyttsx3_fallback(req.text)
            return

        if audio_data:
            # Cache it
            if len(self._cache) >= self._cache_max:
                oldest = next(iter(self._cache))
                del self._cache[oldest]
            self._cache[cache_key] = audio_data
            await self._play_audio(audio_data)

    # ── BACKEND SYNTHESIZERS ──────────────────────────────────────────────────

    async def _elevenlabs_synthesize(self, text: str, params: dict) -> bytes:
        loop = asyncio.get_event_loop()
        voice_id = self._eleven_voice or "21m00Tcm4TlvDq8ikWAM"   # default Rachel voice

        def _synth():
            audio = self._el_client.generate(
                text=text,
                voice=voice_id,
                model="eleven_multilingual_v2",
                voice_settings={
                    "stability": params["stability"],
                    "similarity_boost": params["similarity"],
                    "style": params.get("style", 0.0),
                    "use_speaker_boost": True,
                },
            )
            return b"".join(audio)

        return await loop.run_in_executor(None, _synth)

    async def _coqui_synthesize(self, text: str, params: dict) -> bytes:
        import tempfile
        loop = asyncio.get_event_loop()
        tmp_path = os.path.join(tempfile.gettempdir(), f"jarvis_tts_{int(time.time()*1000)}.wav")

        def _synth():
            self._coqui_model.tts_to_file(
                text=text,
                file_path=tmp_path,
                speed=params.get("speed", 1.0),
            )
            with open(tmp_path, "rb") as f:
                return f.read()

        data = await loop.run_in_executor(None, _synth)
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return data

    async def _azure_synthesize(self, text: str, params: dict, emotion: str) -> bytes:
        import azure.cognitiveservices.speech as speechsdk
        config = speechsdk.SpeechConfig(
            subscription=self._azure_key, region=self._azure_region
        )
        config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Audio16Khz128KBitRateMonoMp3
        )
        # SSML with style
        style_map = {
            "happy": "cheerful", "sad": "sad", "angry": "angry",
            "excited": "excited", "empathetic": "empathetic",
            "calm": "calm", "neutral": "general",
        }
        style = style_map.get(emotion, "general")
        ssml  = f"""<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis'
                    xmlns:mstts='https://www.w3.org/2001/mstts' xml:lang='en-US'>
                    <voice name='en-US-AriaNeural'>
                    <mstts:express-as style='{style}' styledegree='1.5'>
                    <prosody rate='{params.get("speed", 1.0)}' pitch='{(params.get("pitch",1.0)-1)*100:+.0f}%'>
                    {text}
                    </prosody></mstts:express-as></voice></speak>"""

        loop       = asyncio.get_event_loop()
        synthesizer = speechsdk.SpeechSynthesizer(speech_config=config, audio_config=None)
        result     = await loop.run_in_executor(None, lambda: synthesizer.speak_ssml_async(ssml).get())
        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            return result.audio_data
        raise Exception(f"Azure TTS failed: {result.reason}")

    async def _azure_speak_ssml(self, ssml: str):
        audio = await self._azure_synthesize("", {}, "neutral")
        if audio:
            await self._play_audio(audio)

    async def _pyttsx3_speak(self, text: str, params: dict):
        """Blocking pyttsx3 speech in thread executor."""
        if not self._pyttsx_engine:
            return
        loop = asyncio.get_event_loop()
        rate = int(175 * params.get("speed", 1.0))

        def _speak():
            try:
                self._pyttsx_engine.setProperty("rate", rate)
                self._pyttsx_engine.setProperty("volume", self.volume)
                self._pyttsx_engine.say(text)
                self._pyttsx_engine.runAndWait()
            except Exception as e:
                logger.debug(f"pyttsx3 speak error: {e}")

        await loop.run_in_executor(None, _speak)

    async def _pyttsx3_fallback(self, text: str):
        """Emergency pyttsx3 fallback when primary backend fails."""
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, engine.runAndWait)
        except Exception as e:
            logger.error(f"pyttsx3 fallback failed: {e}")

    # ── AUDIO PLAYBACK ────────────────────────────────────────────────────────

    async def _play_audio(self, audio_data: bytes):
        """Play audio bytes through system speakers."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: self._play_blocking(audio_data))

    def _play_blocking(self, audio_data: bytes):
        """Blocking audio playback — runs in thread executor."""
        if self._interrupt_flag:
            return
        try:
            import pygame
            pygame.mixer.init()
            sound = pygame.mixer.Sound(io.BytesIO(audio_data))
            sound.set_volume(self.volume)
            channel = sound.play()
            while channel.get_busy() and not self._interrupt_flag:
                time.sleep(0.05)
            if self._interrupt_flag:
                channel.stop()
        except ImportError:
            try:
                import playsound, tempfile
                tmp = os.path.join(tempfile.gettempdir(), f"jarvis_play_{int(time.time()*1000)}.mp3")
                with open(tmp, "wb") as f:
                    f.write(audio_data)
                playsound.playsound(tmp, block=True)
                os.remove(tmp)
            except Exception as e:
                logger.debug(f"Audio playback error: {e}")

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    async def _wait_until_done(self, timeout: float = 30.0):
        """Wait until speech queue is empty."""
        deadline = time.time() + timeout
        while (self._speaking or not self._speak_queue.empty()) and time.time() < deadline:
            await asyncio.sleep(0.1)

    def set_volume(self, volume: float):
        self.volume = max(0.0, min(1.0, volume))
        if self._pyttsx_engine:
            self._pyttsx_engine.setProperty("volume", self.volume)

    def is_speaking(self) -> bool:
        return self._speaking

    def clear_cache(self):
        self._cache.clear()

    async def shutdown(self):
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "backend": self._backend,
            "cache_size": len(self._cache),
            "queue_size": self._speak_queue.qsize(),
            "volume": self.volume,
        }

    def __repr__(self):
        return f"<TTSEngine backend={self._backend} speaks={self._stats['speaks']}>"