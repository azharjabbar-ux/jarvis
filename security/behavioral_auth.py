"""Behavioral Auth — Typing rhythm biometric authentication"""
"""JARVIS — Behavioral Auth | security/behavioral_auth.py
Typing rhythm and mouse dynamics biometric authentication.
"""
import asyncio, json, logging, math, os, time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.BehavioralAuth")


@dataclass
class TypingProfile:
    user_id: str
    user_name: str
    avg_wpm: float
    avg_dwell_ms: float      # key hold duration
    avg_flight_ms: float     # time between keys
    rhythm_regularity: float # 0-1
    error_rate: float
    sample_count: int
    enrolled_at: float = field(default_factory=time.time)
    last_verified: Optional[float] = None

    def to_dict(self) -> dict:
        return {"user_id": self.user_id, "user_name": self.user_name,
                "avg_wpm": self.avg_wpm, "avg_dwell_ms": self.avg_dwell_ms,
                "avg_flight_ms": self.avg_flight_ms,
                "rhythm_regularity": self.rhythm_regularity,
                "error_rate": self.error_rate, "sample_count": self.sample_count,
                "enrolled_at": self.enrolled_at, "last_verified": self.last_verified}


class BehavioralAuth:
    """
    Continuous behavioral biometric authentication.

    Analyzes: WPM, dwell time, flight time, rhythm regularity, error rate.
    Used as a passive background authentication layer — doesn't interrupt user.
    Raises alert if behavior suddenly changes (possible account takeover).
    """

    def __init__(self, profiles_dir: str = "data/speaker_profiles",
                 threshold: float = 0.75, window_events: int = 50):
        self.profiles_dir = profiles_dir
        self.threshold    = threshold
        self.window       = window_events
        self._profiles: Dict[str, TypingProfile] = {}
        self._current_events: deque = deque(maxlen=200)
        self._active_user: Optional[str] = None
        self._auth_score: float = 1.0
        self._anomaly_callbacks: List = []
        self._stats = {"checks": 0, "anomalies": 0, "verified": 0}
        os.makedirs(profiles_dir, exist_ok=True)
        self._load_profiles()

    async def initialize(self):
        logger.info(f"BehavioralAuth ready | profiles={len(self._profiles)} threshold={self.threshold}")

    # ── ENROLLMENT ────────────────────────────────────────────────────────────

    async def enroll(self, user_id: str, user_name: str,
                     key_events: List[Dict] = None, duration_sec: int = 60) -> bool:
        """Enroll user from typing data. Events: {key, press_time, release_time}."""
        if key_events is None:
            key_events = await self._collect_typing_sample(duration_sec)

        if len(key_events) < 20:
            logger.warning("Need more typing data for enrollment")
            return False

        features = self._extract_features(key_events)
        profile  = TypingProfile(user_id=user_id, user_name=user_name, **features,
                                  sample_count=len(key_events))
        self._profiles[user_id] = profile
        self._save_profile(profile)
        logger.info(f"Behavioral profile enrolled: {user_name} (wpm={features['avg_wpm']:.0f})")
        return True

    async def _collect_typing_sample(self, duration_sec: int) -> List[Dict]:
        """Collect keystroke dynamics via pynput for duration_sec seconds."""
        events    = []
        key_times = {}
        stop_time = time.time() + duration_sec

        try:
            from pynput import keyboard

            def on_press(key):
                key_times[str(key)] = time.time()

            def on_release(key):
                press = key_times.pop(str(key), None)
                if press:
                    events.append({"key": str(key), "press": press,
                                   "release": time.time(), "dwell": (time.time() - press) * 1000})

            listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            listener.start()
            print(f"  🎹 Type normally for {duration_sec} seconds...")
            while time.time() < stop_time:
                await asyncio.sleep(0.1)
            listener.stop()
        except ImportError:
            logger.warning("pynput not available for keystroke collection")

        return events

    def _extract_features(self, events: List[Dict]) -> Dict:
        if len(events) < 5:
            return {"avg_wpm": 0, "avg_dwell_ms": 0, "avg_flight_ms": 0,
                    "rhythm_regularity": 0, "error_rate": 0}

        dwells  = [e.get("dwell", 0) for e in events if e.get("dwell")]
        presses = sorted([e["press"] for e in events])
        flights = [presses[i+1] - presses[i] for i in range(len(presses)-1) if presses[i+1] - presses[i] < 2]
        flights_ms = [f * 1000 for f in flights]
        backspaces = sum(1 for e in events if "backspace" in str(e.get("key","")).lower())

        duration = presses[-1] - presses[0] if len(presses) >= 2 else 1.0
        wpm      = (len(events) / 5) / (duration / 60) if duration > 0 else 0

        # Rhythm regularity = inverse of coefficient of variation of flight times
        if flights_ms and len(flights_ms) > 1:
            mean_f = sum(flights_ms) / len(flights_ms)
            std_f  = math.sqrt(sum((f - mean_f)**2 for f in flights_ms) / len(flights_ms))
            cv     = std_f / (mean_f + 1e-8)
            rhythm = max(0.0, min(1.0, 1.0 - cv))
        else:
            rhythm = 0.5

        return {
            "avg_wpm": round(wpm, 1),
            "avg_dwell_ms": round(sum(dwells) / max(len(dwells), 1), 1),
            "avg_flight_ms": round(sum(flights_ms) / max(len(flights_ms), 1), 1),
            "rhythm_regularity": round(rhythm, 3),
            "error_rate": round(backspaces / max(len(events), 1), 3),
        }

    # ── VERIFICATION ──────────────────────────────────────────────────────────

    def verify_current_session(self, user_id: str) -> Tuple[bool, float]:
        """Verify current typing behavior against enrolled profile."""
        self._stats["checks"] += 1
        profile = self._profiles.get(user_id)
        if not profile or len(self._current_events) < 20:
            return True, 1.0  # Insufficient data = pass through

        events   = list(self._current_events)[-50:]
        features = self._extract_features(events)
        score    = self._compute_similarity(features, profile)
        self._auth_score = score

        if score >= self.threshold:
            self._stats["verified"] += 1
            return True, round(score, 3)
        else:
            self._stats["anomalies"] += 1
            logger.warning(f"Behavioral anomaly: score={score:.3f} for user {user_id}")
            return False, round(score, 3)

    def _compute_similarity(self, features: Dict, profile: TypingProfile) -> float:
        """Multi-feature similarity with weighted components."""
        weights   = {"avg_wpm": 0.30, "avg_dwell_ms": 0.25,
                     "avg_flight_ms": 0.25, "rhythm_regularity": 0.15, "error_rate": 0.05}
        total     = 0.0
        for feat, weight in weights.items():
            current = features.get(feat, 0)
            enrolled = getattr(profile, feat, 0)
            if enrolled == 0:
                sim = 1.0
            else:
                ratio = min(current, enrolled) / max(current, enrolled, 0.001)
                sim   = ratio
            total += sim * weight
        return total

    # ── CONTINUOUS MONITORING ─────────────────────────────────────────────────

    def record_keyevent(self, key: str, press_time: float, release_time: float):
        """Feed a key event for continuous monitoring."""
        self._current_events.append({
            "key": key, "press": press_time,
            "release": release_time,
            "dwell": (release_time - press_time) * 1000,
        })

    def attach_keyboard_monitor(self):
        """Attach pynput listener for passive monitoring."""
        try:
            from pynput import keyboard
            key_times = {}

            def on_press(key):
                key_times[str(key)] = time.time()

            def on_release(key):
                press = key_times.pop(str(key), None)
                if press:
                    self.record_keyevent(str(key), press, time.time())

            listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            listener.daemon = True
            listener.start()
            logger.info("Behavioral keyboard monitor attached ✅")
            return listener
        except ImportError:
            logger.warning("pynput not available")
            return None

    def get_current_auth_score(self) -> float:
        return self._auth_score

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_profile(self, profile: TypingProfile):
        path = os.path.join(self.profiles_dir, f"typing_{profile.user_id}.json")
        with open(path, "w") as f:
            json.dump(profile.to_dict(), f, indent=2)

    def _load_profiles(self):
        if not os.path.exists(self.profiles_dir):
            return
        for fname in os.listdir(self.profiles_dir):
            if not fname.startswith("typing_") or not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.profiles_dir, fname)) as f:
                    data = json.load(f)
                p = TypingProfile(**data)
                self._profiles[p.user_id] = p
            except Exception as e:
                logger.debug(f"Typing profile load error {fname}: {e}")

    def get_stats(self) -> dict:
        return {**self._stats, "profiles": len(self._profiles),
                "auth_score": round(self._auth_score, 3), "threshold": self.threshold}

    def __repr__(self):
        return f"<BehavioralAuth profiles={len(self._profiles)} score={self._auth_score:.2f}>"