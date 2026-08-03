"""Voice Cloner — Clone and customize JARVIS voice"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — VOICE CLONER                                     ║
║                output/voice_cloner.py                                        ║
║                                                                              ║
║  Clone and customize the JARVIS voice from audio samples.                   ║
║  Supports Coqui XTTS v2, ElevenLabs voice cloning, and custom models.       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.VoiceCloner")


@dataclass
class VoiceProfile:
    """A cloned voice profile."""
    profile_id: str
    name: str
    description: str = ""
    backend: str = ""
    model_path: str = ""           # Local model path (Coqui)
    remote_voice_id: str = ""      # ElevenLabs voice ID
    sample_paths: List[str] = field(default_factory=list)
    language: str = "en"
    created_at: float = field(default_factory=time.time)
    quality_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "profile_id": self.profile_id, "name": self.name,
            "description": self.description, "backend": self.backend,
            "remote_voice_id": self.remote_voice_id,
            "sample_count": len(self.sample_paths),
            "language": self.language, "created_at": self.created_at,
            "quality_score": self.quality_score,
        }


class VoiceCloner:
    """
    Voice cloning engine for custom JARVIS voices.

    Backends:
    1. Coqui XTTS v2  — local, high quality, needs 6-30s audio
    2. ElevenLabs     — cloud, best quality, needs 1+ minute audio
    3. Voice conversion — apply style to existing TTS voice

    Workflow:
    1. Collect audio samples from user
    2. Clone voice → create VoiceProfile
    3. TTSEngine uses profile for all speech
    """

    def __init__(
        self,
        voices_dir: str = "data/voice_profiles",
        samples_dir: str = "data/voice_samples",
    ):
        self.voices_dir  = voices_dir
        self.samples_dir = samples_dir
        self._profiles: Dict[str, VoiceProfile] = {}
        self._active_profile: Optional[str] = None
        self._xtts_model = None
        self._el_client  = None
        self._backend    = None
        os.makedirs(voices_dir,  exist_ok=True)
        os.makedirs(samples_dir, exist_ok=True)
        self._load_profiles()

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"VoiceCloner ready | backend={self._backend} profiles={len(self._profiles)}")

    async def _select_backend(self) -> str:
        # ElevenLabs (cloud, best quality)
        el_key = os.getenv("ELEVENLABS_API_KEY", "")
        if el_key:
            try:
                from elevenlabs.client import ElevenLabs
                self._el_client = ElevenLabs(api_key=el_key)
                return "elevenlabs"
            except ImportError:
                pass

        # Coqui XTTS v2 (local)
        try:
            from TTS.api import TTS
            return "coqui_xtts"
        except ImportError:
            pass

        return "disabled"

    # ── VOICE CLONING ─────────────────────────────────────────────────────────

    async def clone_from_samples(
        self,
        name: str,
        sample_paths: List[str],
        description: str = "",
        language: str = "en",
    ) -> Optional[VoiceProfile]:
        """
        Clone a voice from audio sample files.

        Args:
            name:         Name for this voice profile
            sample_paths: List of WAV/MP3 file paths (6-30 seconds each)
            description:  Description of this voice
            language:     Language code

        Returns:
            VoiceProfile if successful, None otherwise
        """
        if not sample_paths:
            logger.error("No sample paths provided for voice cloning")
            return None

        valid_samples = [p for p in sample_paths if os.path.exists(p)]
        if not valid_samples:
            logger.error("No valid sample files found")
            return None

        logger.info(f"Cloning voice '{name}' from {len(valid_samples)} samples...")

        if self._backend == "elevenlabs":
            return await self._clone_elevenlabs(name, description, valid_samples)
        elif self._backend == "coqui_xtts":
            return await self._setup_coqui_xtts(name, description, valid_samples, language)
        else:
            logger.warning("No voice cloning backend available")
            return None

    async def _clone_elevenlabs(
        self, name: str, description: str, sample_paths: List[str]
    ) -> Optional[VoiceProfile]:
        """Clone voice using ElevenLabs API."""
        try:
            loop = asyncio.get_event_loop()

            def _clone():
                files = []
                for path in sample_paths[:25]:   # EL max 25 samples
                    with open(path, "rb") as f:
                        files.append(f.read())
                voice = self._el_client.clone(
                    name=name,
                    description=description or f"JARVIS cloned voice: {name}",
                    files=files,
                )
                return voice.voice_id

            voice_id = await loop.run_in_executor(None, _clone)
            profile  = VoiceProfile(
                profile_id=str(uuid.uuid4()),
                name=name,
                description=description,
                backend="elevenlabs",
                remote_voice_id=voice_id,
                sample_paths=sample_paths,
                quality_score=0.95,
            )
            self._save_profile(profile)
            logger.info(f"ElevenLabs voice cloned: {name} | voice_id={voice_id}")
            return profile

        except Exception as e:
            logger.error(f"ElevenLabs cloning failed: {e}")
            return None

    async def _setup_coqui_xtts(
        self, name: str, description: str, sample_paths: List[str], language: str
    ) -> Optional[VoiceProfile]:
        """Setup Coqui XTTS v2 with reference audio for zero-shot cloning."""
        try:
            from TTS.api import TTS
            loop = asyncio.get_event_loop()

            if not self._xtts_model:
                self._xtts_model = await loop.run_in_executor(
                    None, lambda: TTS("tts_models/multilingual/multi-dataset/xtts_v2")
                )
                logger.info("Coqui XTTS v2 model loaded ✅")

            # Store reference audio path (XTTS uses it at inference time)
            primary_sample = sample_paths[0]

            profile = VoiceProfile(
                profile_id=str(uuid.uuid4()),
                name=name,
                description=description,
                backend="coqui_xtts",
                model_path=primary_sample,   # Reference audio for XTTS
                sample_paths=sample_paths,
                language=language,
                quality_score=0.85,
            )
            self._save_profile(profile)
            logger.info(f"Coqui XTTS voice profile created: {name}")
            return profile

        except Exception as e:
            logger.error(f"Coqui XTTS setup failed: {e}")
            return None

    # ── SYNTHESIZE WITH CLONED VOICE ──────────────────────────────────────────

    async def synthesize(
        self,
        text: str,
        profile_id: str = None,
        speed: float = 1.0,
        language: str = "en",
    ) -> Optional[bytes]:
        """
        Synthesize speech using a cloned voice profile.
        Returns audio bytes or None.
        """
        pid     = profile_id or self._active_profile
        profile = self._profiles.get(pid) if pid else None

        if not profile:
            if self._profiles:
                profile = list(self._profiles.values())[0]
            else:
                logger.warning("No voice profiles available for synthesis")
                return None

        try:
            if profile.backend == "elevenlabs":
                return await self._synthesize_elevenlabs(text, profile, speed)
            elif profile.backend == "coqui_xtts":
                return await self._synthesize_coqui_xtts(text, profile, speed, language)
        except Exception as e:
            logger.error(f"Voice synthesis error: {e}")
        return None

    async def _synthesize_elevenlabs(
        self, text: str, profile: VoiceProfile, speed: float
    ) -> Optional[bytes]:
        loop = asyncio.get_event_loop()

        def _synth():
            audio = self._el_client.generate(
                text=text,
                voice=profile.remote_voice_id,
                model="eleven_multilingual_v2",
                voice_settings={"stability": 0.75, "similarity_boost": 0.85},
            )
            return b"".join(audio)

        return await loop.run_in_executor(None, _synth)

    async def _synthesize_coqui_xtts(
        self, text: str, profile: VoiceProfile, speed: float, language: str
    ) -> Optional[bytes]:
        import io
        loop      = asyncio.get_event_loop()
        tmp_path  = f"/tmp/jarvis_xtts_{int(time.time()*1000)}.wav"

        def _synth():
            self._xtts_model.tts_to_file(
                text=text,
                file_path=tmp_path,
                speaker_wav=profile.model_path,   # Reference audio for voice cloning
                language=language or profile.language,
                speed=speed,
            )
            with open(tmp_path, "rb") as f:
                return f.read()

        data = await loop.run_in_executor(None, _synth)
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return data

    # ── PROFILE MANAGEMENT ────────────────────────────────────────────────────

    def set_active_profile(self, profile_id: str) -> bool:
        if profile_id in self._profiles:
            self._active_profile = profile_id
            logger.info(f"Active voice profile: {self._profiles[profile_id].name}")
            return True
        return False

    def get_profiles(self) -> List[Dict]:
        return [p.to_dict() for p in self._profiles.values()]

    def get_active_profile(self) -> Optional[VoiceProfile]:
        if self._active_profile:
            return self._profiles.get(self._active_profile)
        return None

    async def delete_profile(self, profile_id: str) -> bool:
        """Delete a voice profile locally (and from ElevenLabs if applicable)."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return False
        if profile.backend == "elevenlabs" and profile.remote_voice_id and self._el_client:
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, lambda: self._el_client.voices.delete(profile.remote_voice_id))
            except Exception as e:
                logger.warning(f"EL voice delete failed: {e}")

        del self._profiles[profile_id]
        profile_file = os.path.join(self.voices_dir, f"{profile_id}.json")
        if os.path.exists(profile_file):
            os.remove(profile_file)
        if self._active_profile == profile_id:
            self._active_profile = None
        return True

    # ── SAMPLE RECORDING ──────────────────────────────────────────────────────

    async def record_sample(self, output_filename: str = None, duration_sec: int = 30) -> str:
        """Record an audio sample from the microphone for cloning."""
        filename = output_filename or f"sample_{int(time.time())}.wav"
        filepath = os.path.join(self.samples_dir, filename)
        try:
            import pyaudio, wave
            loop   = asyncio.get_event_loop()
            path   = await loop.run_in_executor(
                None, lambda: self._record_blocking(filepath, duration_sec)
            )
            logger.info(f"Voice sample recorded: {path}")
            return path
        except ImportError:
            logger.error("pyaudio not installed — cannot record sample")
            return ""

    def _record_blocking(self, filepath: str, duration_sec: int) -> str:
        import pyaudio, wave
        pa      = pyaudio.PyAudio()
        stream  = pa.open(rate=22050, channels=1, format=pyaudio.paInt16, input=True, frames_per_buffer=1024)
        frames  = []
        for _ in range(0, int(22050 / 1024 * duration_sec)):
            frames.append(stream.read(1024))
        stream.stop_stream()
        stream.close()
        pa.terminate()
        with wave.open(filepath, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(pa.get_sample_size(pyaudio.paInt16))
            wf.setframerate(22050)
            wf.writeframes(b"".join(frames))
        return filepath

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_profile(self, profile: VoiceProfile):
        import json
        self._profiles[profile.profile_id] = profile
        path = os.path.join(self.voices_dir, f"{profile.profile_id}.json")
        with open(path, "w") as f:
            json.dump(profile.to_dict(), f, indent=2)

    def _load_profiles(self):
        import json
        if not os.path.exists(self.voices_dir):
            return
        for fname in os.listdir(self.voices_dir):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(self.voices_dir, fname)) as f:
                        data = json.load(f)
                    profile = VoiceProfile(
                        profile_id=data["profile_id"],
                        name=data.get("name", ""),
                        backend=data.get("backend", ""),
                        remote_voice_id=data.get("remote_voice_id", ""),
                        language=data.get("language", "en"),
                        quality_score=data.get("quality_score", 0.0),
                    )
                    self._profiles[profile.profile_id] = profile
                except Exception as e:
                    logger.debug(f"Could not load profile {fname}: {e}")
        if self._profiles:
            self._active_profile = list(self._profiles.keys())[0]

    def get_stats(self) -> dict:
        return {
            "backend": self._backend,
            "profiles": len(self._profiles),
            "active_profile": self._profiles[self._active_profile].name if self._active_profile else None,
        }

    def __repr__(self):
        return f"<VoiceCloner backend={self._backend} profiles={len(self._profiles)}>"