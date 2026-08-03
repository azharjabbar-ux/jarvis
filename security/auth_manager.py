"""Auth Manager — Unified authentication orchestrator"""
"""JARVIS — Auth Manager | security/auth_manager.py
Unified authentication orchestrator combining all biometric + PIN methods.
"""
import asyncio, logging, os, time
from typing import Any, Dict, Optional
logger = logging.getLogger("JARVIS.AuthManager")


class AuthManager:
    """
    Unified authentication controller.
    Orchestrates: PIN, voice biometric, face ID, behavioral auth.
    Supports: single-factor and multi-factor modes.
    """

    def __init__(self, memory_manager=None):
        self.memory           = memory_manager
        self._voice_biometric = None
        self._face_id         = None
        self._behavioral_auth = None
        self._auth_mode       = os.getenv("AUTH_MODE", "none")
        self._pin_hash        = ""
        self._session_valid   = False
        self._session_start   = 0.0
        self._session_timeout = int(os.getenv("SESSION_TIMEOUT_MIN", "480")) * 60
        self._fail_count      = 0
        self._max_fails       = int(os.getenv("MAX_FAILED_ATTEMPTS", "5"))
        self._lockout_until   = 0.0
        self._stats = {"auth_attempts": 0, "auth_successes": 0, "auth_failures": 0}

    async def initialize(self):
        """Initialize all auth backends."""
        from security.voice_biometric import VoiceBiometric
        from security.face_id import FaceID
        from security.behavioral_auth import BehavioralAuth

        self._voice_biometric = VoiceBiometric()
        self._face_id         = FaceID()
        self._behavioral_auth = BehavioralAuth()

        await asyncio.gather(
            self._voice_biometric.initialize(),
            self._face_id.initialize(),
            self._behavioral_auth.initialize(),
            return_exceptions=True,
        )

        # Load PIN hash
        import hashlib
        pin = os.getenv("JARVIS_PIN", "0000")
        salt = os.getenv("JARVIS_SECRET_KEY", "jarvis_salt")
        self._pin_hash = hashlib.sha256(f"{pin}{salt}".encode()).hexdigest()

        logger.info(f"AuthManager ready | mode={self._auth_mode}")

    # ── MAIN AUTH ─────────────────────────────────────────────────────────────

    async def authenticate(self, mode: str = None) -> Dict[str, Any]:
        """Authenticate user. Returns {success, user_name, method, score}."""
        mode = mode or self._auth_mode
        self._stats["auth_attempts"] += 1

        if mode == "none":
            return self._success("User", "none", 1.0)

        if self._is_locked_out():
            return self._failure("Account locked. Try again later.")

        if self._is_session_valid():
            return self._success("User", "session", 1.0)

        result = None
        if mode == "pin":
            result = await self._auth_pin()
        elif mode == "voice":
            result = await self._auth_voice()
        elif mode == "face":
            result = await self._auth_face()
        elif mode == "multi":
            result = await self._auth_multi()
        else:
            return self._success("User", "none", 1.0)

        if result and result["success"]:
            self._start_session()
            self._fail_count = 0
            self._stats["auth_successes"] += 1
        else:
            self._fail_count += 1
            if self._fail_count >= self._max_fails:
                lockout_min = int(os.getenv("LOCKOUT_DURATION_MIN", "30"))
                self._lockout_until = time.time() + lockout_min * 60
                logger.warning(f"Auth locked out for {lockout_min} min")
            self._stats["auth_failures"] += 1

        return result or self._failure("Authentication failed")

    async def _auth_pin(self) -> Dict:
        import hashlib, getpass
        try:
            pin  = await asyncio.get_event_loop().run_in_executor(None, lambda: getpass.getpass("JARVIS PIN: "))
            salt = os.getenv("JARVIS_SECRET_KEY", "jarvis_salt")
            h    = hashlib.sha256(f"{pin}{salt}".encode()).hexdigest()
            if h == self._pin_hash:
                return self._success("User", "pin", 1.0)
            return self._failure("Incorrect PIN")
        except Exception as e:
            return self._failure(str(e))

    async def _auth_voice(self) -> Dict:
        if not self._voice_biometric:
            return self._failure("Voice biometric not initialized")
        audio = await self._voice_biometric._record_sample(5)
        if not audio:
            return self._failure("Could not record voice sample")
        success, user_id, score = await self._voice_biometric.verify(audio)
        if success:
            return self._success(user_id, "voice", score)
        return self._failure(f"Voice not recognized (score={score:.2f})")

    async def _auth_face(self) -> Dict:
        if not self._face_id:
            return self._failure("Face ID not initialized")
        success, user_id, score = await self._face_id.verify_from_webcam()
        if success:
            return self._success(user_id, "face", score)
        return self._failure(f"Face not recognized (score={score:.2f})")

    async def _auth_multi(self) -> Dict:
        """Require 2 of: PIN, voice, face."""
        successes = 0
        methods   = []
        for method in ["pin", "voice", "face"]:
            result = await getattr(self, f"_auth_{method}")()
            if result["success"]:
                successes += 1
                methods.append(method)
            if successes >= 2:
                break
        if successes >= 2:
            return self._success("User", f"multi:{'+'.join(methods)}", 1.0)
        return self._failure("Multi-factor authentication failed")

    # ── SESSION ───────────────────────────────────────────────────────────────

    def _start_session(self):
        self._session_valid = True
        self._session_start = time.time()

    def _is_session_valid(self) -> bool:
        if not self._session_valid:
            return False
        if (time.time() - self._session_start) > self._session_timeout:
            self._session_valid = False
            return False
        return True

    def invalidate_session(self):
        self._session_valid = False

    def _is_locked_out(self) -> bool:
        if time.time() < self._lockout_until:
            return True
        self._lockout_until = 0.0
        return False

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _success(self, user_name: str, method: str, score: float) -> Dict:
        return {"success": True, "user_name": user_name, "method": method,
                "score": round(score, 3), "session_started": time.time()}

    def _failure(self, reason: str) -> Dict:
        return {"success": False, "reason": reason, "user_name": "", "method": ""}

    def get_stats(self) -> dict:
        return {**self._stats, "mode": self._auth_mode,
                "session_valid": self._is_session_valid(), "fail_count": self._fail_count}

    def __repr__(self):
        return f"<AuthManager mode={self._auth_mode} session={self._is_session_valid()}>"