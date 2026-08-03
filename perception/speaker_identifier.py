"""Speaker Identifier — Recognize who is speaking"""
"""JARVIS — Speaker Identifier | perception/speaker_identifier.py
Voice-print based speaker recognition. Identifies WHO is speaking.
"""
import asyncio, logging, os, json, time
from typing import Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.SpeakerIdentifier")


class SpeakerIdentifier:
    """
    Identifies which enrolled speaker is talking.
    Uses Resemblyzer speaker embeddings for voice-print comparison.
    Supports: enrollment, identification, and multi-speaker diarization.
    """

    def __init__(
        self,
        profiles_dir: str = "data/speaker_profiles",
        threshold: float = 0.85,
    ):
        self.profiles_dir = profiles_dir
        self.threshold    = threshold
        self._encoder     = None
        self._profiles: Dict[str, List[float]] = {}    # name → embedding
        self._stats = {"identifications": 0, "enrollments": 0, "unknowns": 0}
        os.makedirs(profiles_dir, exist_ok=True)
        self._load_profiles()

    async def initialize(self):
        await self._load_encoder()
        logger.info(f"SpeakerIdentifier ready | profiles={len(self._profiles)} threshold={self.threshold}")

    async def _load_encoder(self):
        try:
            from resemblyzer import VoiceEncoder
            loop = asyncio.get_event_loop()
            self._encoder = await loop.run_in_executor(None, VoiceEncoder)
            logger.info("Resemblyzer encoder loaded ✅")
        except ImportError:
            logger.warning("resemblyzer not installed — speaker ID disabled. Run: pip install resemblyzer")

    # ── ENROLLMENT ────────────────────────────────────────────────────────────

    async def enroll(self, name: str, audio_samples: List[bytes], sample_rate: int = 16000) -> bool:
        """
        Enroll a new speaker with 3-5 audio samples.
        Returns True if enrollment succeeded.
        """
        if not self._encoder:
            return False
        if len(audio_samples) < 2:
            logger.warning("Need at least 2 audio samples for enrollment")
            return False
        try:
            import numpy as np
            from resemblyzer import preprocess_wav
            embeddings = []
            loop = asyncio.get_event_loop()
            for audio_bytes in audio_samples:
                audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                wav      = preprocess_wav(audio_np, source_sr=sample_rate)
                emb      = await loop.run_in_executor(None, lambda w=wav: self._encoder.embed_utterance(w))
                embeddings.append(emb)
            mean_emb = np.mean(embeddings, axis=0).tolist()
            self._profiles[name] = mean_emb
            self._save_profiles()
            self._stats["enrollments"] += 1
            logger.info(f"Speaker enrolled: {name} ({len(audio_samples)} samples)")
            return True
        except Exception as e:
            logger.error(f"Enrollment failed: {e}")
            return False

    # ── IDENTIFICATION ────────────────────────────────────────────────────────

    async def identify(self, audio_bytes: bytes, sample_rate: int = 16000) -> Tuple[str, float]:
        """
        Identify speaker from audio.
        Returns (speaker_name, similarity_score). Unknown = "unknown".
        """
        self._stats["identifications"] += 1
        if not self._encoder or not self._profiles:
            return "unknown", 0.0
        try:
            import numpy as np
            from resemblyzer import preprocess_wav
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            loop     = asyncio.get_event_loop()
            wav      = preprocess_wav(audio_np, source_sr=sample_rate)
            emb      = await loop.run_in_executor(None, lambda: self._encoder.embed_utterance(wav))

            best_name  = "unknown"
            best_score = 0.0
            for name, profile_emb in self._profiles.items():
                profile = np.array(profile_emb)
                score   = float(np.dot(emb, profile) / (np.linalg.norm(emb) * np.linalg.norm(profile) + 1e-8))
                if score > best_score:
                    best_score = score
                    best_name  = name

            if best_score < self.threshold:
                self._stats["unknowns"] += 1
                return "unknown", round(best_score, 3)
            return best_name, round(best_score, 3)
        except Exception as e:
            logger.error(f"Identification failed: {e}")
            return "unknown", 0.0

    def get_enrolled_speakers(self) -> List[str]:
        return list(self._profiles.keys())

    def remove_speaker(self, name: str) -> bool:
        if name in self._profiles:
            del self._profiles[name]
            self._save_profiles()
            return True
        return False

    def _save_profiles(self):
        try:
            with open(os.path.join(self.profiles_dir, "profiles.json"), "w") as f:
                json.dump(self._profiles, f)
        except Exception as e:
            logger.warning(f"Profile save failed: {e}")

    def _load_profiles(self):
        path = os.path.join(self.profiles_dir, "profiles.json")
        if not os.path.exists(path):
            return
        try:
            with open(path) as f:
                self._profiles = json.load(f)
            logger.info(f"Loaded {len(self._profiles)} speaker profiles")
        except Exception as e:
            logger.warning(f"Profile load failed: {e}")

    def get_stats(self) -> dict:
        return {**self._stats, "enrolled_speakers": len(self._profiles)}

    def __repr__(self):
        return f"<SpeakerIdentifier profiles={len(self._profiles)}>"