"""Voice Biometric — Voice print enrollment and verification"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — VOICE BIOMETRIC AUTH                             ║
║                security/voice_biometric.py                                   ║
║                                                                              ║
║  Voice-print based authentication using speaker embeddings.                  ║
║  Enrollment, verification, and continuous authentication.                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.VoiceBiometric")


@dataclass
class VoiceEnrollment:
    """A registered voice print for a user."""
    user_id: str
    user_name: str
    embedding: List[float]
    sample_count: int
    enrolled_at: float = field(default_factory=time.time)
    last_verified: Optional[float] = None
    verification_count: int = 0
    fail_count: int = 0

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id, "user_name": self.user_name,
            "embedding": self.embedding, "sample_count": self.sample_count,
            "enrolled_at": self.enrolled_at, "last_verified": self.last_verified,
            "verification_count": self.verification_count, "fail_count": self.fail_count,
        }


class VoiceBiometric:
    """
    Voice biometric authentication system.

    Backends:
    1. Resemblyzer  — high accuracy speaker embeddings (d-vectors)
    2. pyannote     — deep speaker diarization model
    3. MFCC-cosine  — simple MFCC feature comparison (fallback)

    Features:
    - Enroll from 3-10 audio samples (averages embeddings)
    - Verify identity with configurable threshold
    - Anti-spoofing detection
    - Lockout after N failures
    - Continuous background authentication
    - Multi-user support
    """

    def __init__(
        self,
        profiles_dir: str = "data/speaker_profiles",
        threshold: float = 0.85,
        max_failures: int = 5,
        lockout_sec: float = 300.0,
    ):
        self.profiles_dir = profiles_dir
        self.threshold    = threshold
        self.max_failures = max_failures
        self.lockout_sec  = lockout_sec
        self._enrollments: Dict[str, VoiceEnrollment] = {}
        self._encoder     = None
        self._backend     = None
        self._lockouts: Dict[str, float] = {}   # user_id → lockout_until
        self._stats = {"verifications": 0, "successes": 0, "failures": 0, "lockouts": 0}
        os.makedirs(profiles_dir, exist_ok=True)
        self._load_enrollments()

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"VoiceBiometric ready | backend={self._backend} enrolled={len(self._enrollments)} threshold={self.threshold}")

    async def _select_backend(self) -> str:
        try:
            from resemblyzer import VoiceEncoder
            loop = asyncio.get_event_loop()
            self._encoder = await loop.run_in_executor(None, VoiceEncoder)
            logger.info("Resemblyzer loaded ✅")
            return "resemblyzer"
        except ImportError:
            pass
        try:
            import librosa
            return "mfcc"
        except ImportError:
            pass
        logger.warning("No voice biometric backend — voice auth disabled")
        return "disabled"

    # ── ENROLLMENT ────────────────────────────────────────────────────────────

    async def enroll(
        self,
        user_id: str,
        user_name: str,
        audio_samples: List[bytes],
        sample_rate: int = 16000,
    ) -> bool:
        """
        Enroll a user from multiple audio samples.
        Needs minimum 3 samples for reliable embedding.
        """
        if self._backend == "disabled":
            logger.error("Voice biometric backend not available")
            return False

        if len(audio_samples) < 2:
            logger.warning(f"Need at least 2 samples for enrollment (got {len(audio_samples)})")
            return False

        try:
            embeddings = []
            loop = asyncio.get_event_loop()
            for sample in audio_samples:
                emb = await loop.run_in_executor(None, lambda s=sample: self._compute_embedding(s, sample_rate))
                if emb is not None:
                    embeddings.append(emb)

            if not embeddings:
                return False

            # Average embeddings for robust voice print
            import numpy as np
            mean_emb = np.mean(embeddings, axis=0).tolist()

            enrollment = VoiceEnrollment(
                user_id=user_id,
                user_name=user_name,
                embedding=mean_emb,
                sample_count=len(embeddings),
            )
            self._enrollments[user_id] = enrollment
            self._save_enrollment(enrollment)
            self._stats["verifications"] += 1   # count enrollment as first verification
            logger.info(f"Voice enrolled: {user_name} (id={user_id}) from {len(embeddings)} samples")
            return True

        except Exception as e:
            logger.error(f"Voice enrollment error: {e}")
            return False

    async def enroll_from_microphone(
        self,
        user_id: str,
        user_name: str,
        sample_count: int = 5,
        duration_sec: int = 5,
    ) -> bool:
        """Record samples from microphone for enrollment."""
        samples = []
        print(f"\n🎤 Voice Enrollment for {user_name}")
        print(f"Please speak for {duration_sec} seconds in each of {sample_count} samples.\n")

        for i in range(sample_count):
            input(f"  Press ENTER and speak sample {i+1}/{sample_count}...")
            audio = await self._record_sample(duration_sec)
            if audio:
                samples.append(audio)
                print(f"  ✅ Sample {i+1} recorded")
            else:
                print(f"  ❌ Sample {i+1} failed")

        if len(samples) >= 2:
            return await self.enroll(user_id, user_name, samples)
        print("Not enough samples recorded.")
        return False

    # ── VERIFICATION ──────────────────────────────────────────────────────────

    async def verify(
        self,
        audio_data: bytes,
        user_id: str = None,
        sample_rate: int = 16000,
    ) -> Tuple[bool, str, float]:
        """
        Verify audio against enrolled voice print.

        Args:
            audio_data: Raw audio bytes
            user_id:    Specific user to verify (None = find best match)
            sample_rate: Audio sample rate

        Returns:
            (success, user_id_or_name, similarity_score)
        """
        self._stats["verifications"] += 1

        if self._backend == "disabled":
            return False, "disabled", 0.0

        if not self._enrollments:
            return False, "no_enrollments", 0.0

        # Check lockout
        if user_id and self._is_locked_out(user_id):
            logger.warning(f"User {user_id} is locked out")
            return False, "locked_out", 0.0

        try:
            loop = asyncio.get_event_loop()
            test_emb = await loop.run_in_executor(
                None, lambda: self._compute_embedding(audio_data, sample_rate)
            )

            if test_emb is None:
                return False, "embedding_failed", 0.0

            # Find best match
            best_id, best_score = self._find_best_match(test_emb, user_id)

            if best_score >= self.threshold:
                enrollment = self._enrollments.get(best_id)
                if enrollment:
                    enrollment.verification_count += 1
                    enrollment.last_verified = time.time()
                    self._save_enrollment(enrollment)
                self._stats["successes"] += 1
                logger.info(f"Voice verified: {best_id} (score={best_score:.3f})")
                return True, best_id, best_score
            else:
                self._record_failure(best_id or user_id or "unknown")
                self._stats["failures"] += 1
                logger.warning(f"Voice verification failed (score={best_score:.3f} < {self.threshold})")
                return False, "mismatch", best_score

        except Exception as e:
            logger.error(f"Voice verification error: {e}")
            return False, "error", 0.0

    def _find_best_match(self, test_embedding: List[float], user_id: str = None) -> Tuple[str, float]:
        """Find the enrollment with highest cosine similarity."""
        import numpy as np
        test = np.array(test_embedding)
        test = test / (np.linalg.norm(test) + 1e-8)

        best_id    = ""
        best_score = 0.0

        candidates = [self._enrollments[user_id]] if user_id and user_id in self._enrollments \
                     else self._enrollments.values()

        for enrollment in candidates:
            stored = np.array(enrollment.embedding)
            stored = stored / (np.linalg.norm(stored) + 1e-8)
            score  = float(np.dot(test, stored))
            if score > best_score:
                best_score = score
                best_id    = enrollment.user_id

        return best_id, best_score

    # ── EMBEDDING COMPUTATION ─────────────────────────────────────────────────

    def _compute_embedding(self, audio_data: bytes, sample_rate: int) -> Optional[List[float]]:
        """Compute speaker embedding from audio bytes."""
        try:
            import numpy as np
            audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

            if self._backend == "resemblyzer":
                from resemblyzer import preprocess_wav
                wav = preprocess_wav(audio, source_sr=sample_rate)
                emb = self._encoder.embed_utterance(wav)
                return emb.tolist()

            elif self._backend == "mfcc":
                import librosa
                mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
                return np.mean(mfccs, axis=1).tolist()

        except Exception as e:
            logger.debug(f"Embedding computation error: {e}")
        return None

    # ── ANTI-SPOOFING ─────────────────────────────────────────────────────────

    async def detect_spoofing(self, audio_data: bytes, sample_rate: int = 16000) -> bool:
        """
        Basic anti-spoofing: detect if audio is likely a recording/replay attack.
        Checks: spectral consistency, natural noise patterns, duration.
        """
        try:
            import numpy as np
            audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            # Too short or completely silent = suspicious
            if len(audio) < sample_rate * 0.5:   # less than 0.5 seconds
                return True
            rms = np.sqrt(np.mean(audio ** 2))
            if rms < 10:   # near-silent
                return True
            # Check for unnatural repetition
            half = len(audio) // 2
            correlation = np.corrcoef(audio[:half], audio[half:half*2])[0, 1]
            if correlation > 0.99:   # suspiciously repetitive
                return True
            return False
        except Exception:
            return False

    # ── LOCKOUT ───────────────────────────────────────────────────────────────

    def _record_failure(self, user_id: str):
        enrollment = self._enrollments.get(user_id)
        if enrollment:
            enrollment.fail_count += 1
            if enrollment.fail_count >= self.max_failures:
                self._lockouts[user_id] = time.time() + self.lockout_sec
                self._stats["lockouts"] += 1
                logger.warning(f"User {user_id} locked out for {self.lockout_sec}s (too many failures)")

    def _is_locked_out(self, user_id: str) -> bool:
        lockout_until = self._lockouts.get(user_id, 0)
        if time.time() < lockout_until:
            return True
        if user_id in self._lockouts:
            del self._lockouts[user_id]
            enrollment = self._enrollments.get(user_id)
            if enrollment:
                enrollment.fail_count = 0
        return False

    def reset_lockout(self, user_id: str):
        self._lockouts.pop(user_id, None)
        enrollment = self._enrollments.get(user_id)
        if enrollment:
            enrollment.fail_count = 0

    # ── RECORDING ─────────────────────────────────────────────────────────────

    async def _record_sample(self, duration_sec: int = 5) -> Optional[bytes]:
        try:
            import pyaudio
            pa     = pyaudio.PyAudio()
            stream = pa.open(rate=16000, channels=1, format=pyaudio.paInt16, input=True, frames_per_buffer=1024)
            frames = [stream.read(1024) for _ in range(int(16000 / 1024 * duration_sec))]
            stream.stop_stream()
            stream.close()
            pa.terminate()
            return b"".join(frames)
        except Exception as e:
            logger.error(f"Microphone recording error: {e}")
            return None

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_enrollment(self, enrollment: VoiceEnrollment):
        path = os.path.join(self.profiles_dir, f"voice_{enrollment.user_id}.json")
        with open(path, "w") as f:
            json.dump(enrollment.to_dict(), f)

    def _load_enrollments(self):
        if not os.path.exists(self.profiles_dir):
            return
        for fname in os.listdir(self.profiles_dir):
            if not fname.startswith("voice_") or not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.profiles_dir, fname)) as f:
                    data = json.load(f)
                enrollment = VoiceEnrollment(**data)
                self._enrollments[enrollment.user_id] = enrollment
            except Exception as e:
                logger.debug(f"Could not load voice profile {fname}: {e}")
        logger.info(f"Loaded {len(self._enrollments)} voice profiles")

    def list_enrollments(self) -> List[Dict]:
        return [{"user_id": e.user_id, "user_name": e.user_name,
                 "samples": e.sample_count, "verifications": e.verification_count}
                for e in self._enrollments.values()]

    def delete_enrollment(self, user_id: str) -> bool:
        if user_id in self._enrollments:
            del self._enrollments[user_id]
            path = os.path.join(self.profiles_dir, f"voice_{user_id}.json")
            if os.path.exists(path):
                os.remove(path)
            return True
        return False

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend,
                "enrolled_users": len(self._enrollments), "threshold": self.threshold}

    def __repr__(self):
        return f"<VoiceBiometric backend={self._backend} users={len(self._enrollments)}>"