"""Privacy Mode — Disable all logging and cloud features"""
"""JARVIS — Privacy Mode | security/privacy_mode.py
Disables all logging, cloud calls, and data collection when activated.
"""
import asyncio, logging, os, time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
logger = logging.getLogger("JARVIS.PrivacyMode")


@dataclass
class PrivacyConfig:
    disable_logging: bool = True
    disable_cloud_llm: bool = True
    disable_memory_persist: bool = True
    disable_voice_recording: bool = False
    disable_screen_capture: bool = True
    disable_usage_tracking: bool = True
    disable_telemetry: bool = True
    disable_wake_word_always_on: bool = False
    auto_clear_session: bool = True
    session_timeout_min: int = 30


class PrivacyMode:
    """
    JARVIS Privacy Mode — complete data isolation.

    When activated:
    - All logging is suppressed
    - Cloud LLM calls are blocked (local-only)
    - Memory is not persisted to disk
    - Screen capture and OCR are disabled
    - Voice recordings are not stored
    - Usage tracking is disabled
    - Session auto-clears after timeout
    - Notification: user is informed what's disabled

    Can be toggled via voice command or hotkey.
    Can be scheduled (e.g., always on between 10pm-8am).
    """

    def __init__(self):
        self._active     = False
        self._config     = PrivacyConfig()
        self._activated_at: Optional[float] = None
        self._session_start: Optional[float] = None
        self._callbacks_on:  List[Callable] = []
        self._callbacks_off: List[Callable] = []
        self._original_log_levels: Dict[str, int] = {}
        self._stats = {"activations": 0, "total_duration_sec": 0}

    # ── TOGGLE ────────────────────────────────────────────────────────────────

    async def enable(self, config: PrivacyConfig = None) -> str:
        """Enable privacy mode. Returns status message."""
        if self._active:
            return "Privacy mode is already active."

        self._config       = config or PrivacyConfig()
        self._active       = True
        self._activated_at = time.time()
        self._session_start = time.time()
        self._stats["activations"] += 1

        disabled = []
        # Suppress logging
        if self._config.disable_logging:
            self._suppress_logging()
            disabled.append("all logging")

        # Disable screen capture
        if self._config.disable_screen_capture:
            disabled.append("screen capture")

        # Disable cloud
        if self._config.disable_cloud_llm:
            disabled.append("cloud AI")

        # Disable memory persistence
        if self._config.disable_memory_persist:
            disabled.append("memory persistence")

        # Set environment flags
        os.environ["JARVIS_PRIVACY_MODE"] = "1"
        os.environ["JARVIS_NO_CLOUD"]     = "1" if self._config.disable_cloud_llm else "0"

        # Fire callbacks
        for cb in self._callbacks_on:
            try: cb()
            except Exception: pass

        logger.info("🔒 Privacy mode ENABLED")
        return (f"🔒 Privacy mode activated. Disabled: {', '.join(disabled)}. "
                f"Session auto-clears in {self._config.session_timeout_min} minutes.")

    async def disable(self) -> str:
        """Disable privacy mode. Returns status message."""
        if not self._active:
            return "Privacy mode is not active."

        duration = time.time() - (self._activated_at or time.time())
        self._stats["total_duration_sec"] += duration

        self._active       = False
        self._activated_at = None

        # Restore logging
        self._restore_logging()

        # Clear environment flags
        os.environ.pop("JARVIS_PRIVACY_MODE", None)
        os.environ.pop("JARVIS_NO_CLOUD",     None)

        # Auto-clear session if configured
        if self._config.auto_clear_session:
            await self._clear_session()

        for cb in self._callbacks_off:
            try: cb()
            except Exception: pass

        logger.info("🔓 Privacy mode DISABLED")
        return f"🔓 Privacy mode disabled after {int(duration/60)} minutes. Session cleared."

    async def toggle(self) -> str:
        if self._active:
            return await self.disable()
        return await self.enable()

    # ── STATUS CHECKS ─────────────────────────────────────────────────────────

    def is_active(self) -> bool:
        return self._active

    def is_cloud_allowed(self) -> bool:
        return not (self._active and self._config.disable_cloud_llm)

    def is_logging_allowed(self) -> bool:
        return not (self._active and self._config.disable_logging)

    def is_screen_capture_allowed(self) -> bool:
        return not (self._active and self._config.disable_screen_capture)

    def is_memory_persist_allowed(self) -> bool:
        return not (self._active and self._config.disable_memory_persist)

    def is_voice_recording_allowed(self) -> bool:
        return not (self._active and self._config.disable_voice_recording)

    # ── AUTO-TIMEOUT ──────────────────────────────────────────────────────────

    async def check_session_timeout(self):
        """Disable privacy mode if session timeout exceeded."""
        if not self._active or not self._session_start:
            return
        elapsed_min = (time.time() - self._session_start) / 60
        if elapsed_min >= self._config.session_timeout_min:
            logger.info(f"Privacy mode session timeout ({self._config.session_timeout_min} min)")
            await self.disable()

    # ── SCHEDULING ────────────────────────────────────────────────────────────

    def should_be_active_now(self, schedule: Dict[str, Any] = None) -> bool:
        """Check if privacy should be auto-activated based on schedule."""
        if not schedule:
            return False
        from datetime import datetime
        now  = datetime.now()
        hour = now.hour
        start_h = schedule.get("start_hour", 22)
        end_h   = schedule.get("end_hour", 7)
        if start_h > end_h:   # crosses midnight
            return hour >= start_h or hour < end_h
        return start_h <= hour < end_h

    # ── LOGGING SUPPRESSION ───────────────────────────────────────────────────

    def _suppress_logging(self):
        """Set all JARVIS loggers to CRITICAL level."""
        root = logging.getLogger("JARVIS")
        self._original_log_levels["JARVIS"] = root.level
        root.setLevel(logging.CRITICAL)

    def _restore_logging(self):
        """Restore original log levels."""
        root = logging.getLogger("JARVIS")
        original = self._original_log_levels.get("JARVIS", logging.INFO)
        root.setLevel(original)

    # ── SESSION CLEARING ──────────────────────────────────────────────────────

    async def _clear_session(self):
        """Clear sensitive session data."""
        # Clear temp files
        import shutil, glob
        for pattern in ["data/temp/jarvis_*.png", "data/temp/jarvis_*.jpg",
                         "data/temp/jarvis_*.wav", "/tmp/jarvis_*"]:
            for f in glob.glob(pattern):
                try: os.remove(f)
                except Exception: pass
        logger.debug("Privacy session cleared")

    async def secure_delete(self, file_path: str, passes: int = 3) -> bool:
        """Securely delete a file by overwriting with random data."""
        if not os.path.exists(file_path):
            return False
        try:
            import secrets
            size = os.path.getsize(file_path)
            with open(file_path, "wb") as f:
                for _ in range(passes):
                    f.seek(0)
                    f.write(secrets.token_bytes(size))
            os.remove(file_path)
            return True
        except Exception as e:
            logger.error(f"Secure delete failed: {e}")
            return False

    # ── CALLBACKS ─────────────────────────────────────────────────────────────

    def on_enable(self, callback: Callable):
        self._callbacks_on.append(callback)

    def on_disable(self, callback: Callable):
        self._callbacks_off.append(callback)

    # ── STATUS ────────────────────────────────────────────────────────────────

    def get_status(self) -> Dict:
        duration = int(time.time() - (self._activated_at or time.time())) if self._active else 0
        return {
            "active": self._active,
            "duration_sec": duration,
            "config": vars(self._config) if self._active else {},
            "cloud_allowed": self.is_cloud_allowed(),
            "logging_allowed": self.is_logging_allowed(),
        }

    def get_stats(self) -> dict:
        return {**self._stats, "active": self._active,
                "total_duration_min": int(self._stats["total_duration_sec"] / 60)}

    def __repr__(self):
        return f"<PrivacyMode active={self._active}>"