"""Fatigue Detector — Detect tiredness from face + behavior"""
"""JARVIS — Fatigue Detector | perception/fatigue_detector.py
Multi-signal fatigue detection: EAR, blink rate, session duration, typing.
"""
import asyncio, logging, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.FatigueDetector")


@dataclass
class FatigueReport:
    fatigue_score: float          # 0.0 (fresh) → 1.0 (critically tired)
    fatigue_level: str            # normal | mild | moderate | high | critical
    primary_signal: str           # what triggered: ear | blink | session | typing
    recommendations: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "fatigue_score": round(self.fatigue_score, 3),
            "fatigue_level": self.fatigue_level,
            "primary_signal": self.primary_signal,
            "recommendations": self.recommendations,
        }


class FatigueDetector:
    """
    Combines multiple signals to produce a comprehensive fatigue score.

    Signals (weighted):
    1. EAR (Eye Aspect Ratio)       — 35% weight: low EAR = drowsy eyes
    2. Blink rate                   — 20% weight: too fast/slow = strain
    3. Session duration             — 25% weight: longer = more tired
    4. Typing speed decline         — 15% weight: slowing = tired
    5. Time of day                  — 5%  weight: late night boost

    Emits alerts and recommendations automatically.
    """

    def __init__(self, session_start: float = None):
        self._session_start     = session_start or time.time()
        self._ear_history: List[float]       = []
        self._blink_history: List[float]     = []   # blink timestamps
        self._typing_speeds: List[float]     = []
        self._last_report: Optional[FatigueReport] = None
        self._alert_cooldown    = 300.0   # 5 min between alerts
        self._last_alert_time   = 0.0
        self._stats = {"reports_generated": 0, "alerts_sent": 0}

    # ── INPUT SIGNALS ─────────────────────────────────────────────────────────

    def update_ear(self, ear: float):
        """Feed EAR value from FaceAnalyzer."""
        self._ear_history.append(ear)
        if len(self._ear_history) > 100:
            self._ear_history = self._ear_history[-60:]

    def record_blink(self):
        """Record a blink event timestamp."""
        now = time.time()
        self._blink_history.append(now)
        self._blink_history = [t for t in self._blink_history if now - t < 60]

    def update_typing_speed(self, chars_per_minute: float):
        self._typing_speeds.append(chars_per_minute)
        if len(self._typing_speeds) > 50:
            self._typing_speeds = self._typing_speeds[-30:]

    # ── FATIGUE ANALYSIS ──────────────────────────────────────────────────────

    async def analyze(self) -> FatigueReport:
        """Generate a comprehensive fatigue report from all signals."""
        self._stats["reports_generated"] += 1

        ear_score     = self._score_ear()
        blink_score   = self._score_blink_rate()
        session_score = self._score_session_duration()
        typing_score  = self._score_typing_speed()
        time_score    = self._score_time_of_day()

        # Weighted average
        total = (
            ear_score     * 0.35 +
            blink_score   * 0.20 +
            session_score * 0.25 +
            typing_score  * 0.15 +
            time_score    * 0.05
        )

        level, primary = self._classify(total, ear_score, blink_score, session_score)
        recs           = self._build_recommendations(level, ear_score, blink_score, session_score)

        report = FatigueReport(
            fatigue_score=round(total, 3),
            fatigue_level=level,
            primary_signal=primary,
            recommendations=recs,
        )
        self._last_report = report
        return report

    def _score_ear(self) -> float:
        if not self._ear_history:
            return 0.0
        avg_ear = sum(self._ear_history[-10:]) / min(10, len(self._ear_history))
        if avg_ear < 0.15:   return 1.0   # very drowsy
        elif avg_ear < 0.18: return 0.8
        elif avg_ear < 0.22: return 0.5
        elif avg_ear < 0.26: return 0.2
        return 0.0

    def _score_blink_rate(self) -> float:
        bpm = len(self._blink_history)   # blinks in last 60 sec
        if bpm == 0:      return 0.5     # unknown
        if bpm < 8:       return 0.8     # too infrequent = staring (tired)
        if bpm > 25:      return 0.7     # too frequent = eye strain
        if 12 <= bpm <= 20: return 0.0   # normal range
        return 0.3

    def _score_session_duration(self) -> float:
        hours = (time.time() - self._session_start) / 3600
        if hours < 1:   return 0.0
        if hours < 2:   return 0.15
        if hours < 3:   return 0.35
        if hours < 4:   return 0.55
        if hours < 6:   return 0.75
        return 1.0

    def _score_typing_speed(self) -> float:
        if len(self._typing_speeds) < 5:
            return 0.0
        baseline = sum(self._typing_speeds[:5]) / 5
        recent   = sum(self._typing_speeds[-5:]) / 5
        if baseline == 0:
            return 0.0
        decline = (baseline - recent) / baseline
        return max(0.0, min(1.0, decline * 2))

    def _score_time_of_day(self) -> float:
        from datetime import datetime
        hour = datetime.now().hour
        if 0 <= hour < 6:   return 0.9   # very late/early
        if 22 <= hour:      return 0.6
        if 13 <= hour <= 15: return 0.3  # post-lunch dip
        return 0.0

    def _classify(self, score: float, ear: float, blink: float, session: float):
        primary = "session"
        if ear > blink and ear > session:
            primary = "ear"
        elif blink > session:
            primary = "blink"

        if score < 0.2:   return "normal", primary
        if score < 0.4:   return "mild", primary
        if score < 0.6:   return "moderate", primary
        if score < 0.8:   return "high", primary
        return "critical", primary

    def _build_recommendations(self, level: str, ear: float, blink: float, session: float) -> List[str]:
        recs = []
        if level == "normal":
            return ["Keep going! You're doing great."]
        if ear > 0.4:
            recs.append("Your eyes are getting heavy — take a 10-minute break")
        if blink < 0.2:
            recs.append("Blink more frequently to reduce eye strain (20-20-20 rule)")
        if session > 0.5:
            hours = (time.time() - self._session_start) / 3600
            recs.append(f"You've been working for {hours:.1f} hours — step away for 15 minutes")
        if level in ("high", "critical"):
            recs.extend([
                "Drink some water and splash cold water on your face",
                "Consider a 20-30 minute power nap if possible",
                "Dim your screen brightness",
            ])
        return recs or ["Take a short break to recharge"]

    # ── STATUS ────────────────────────────────────────────────────────────────

    def should_alert(self) -> bool:
        if not self._last_report:
            return False
        if self._last_report.fatigue_level not in ("high", "critical"):
            return False
        return (time.time() - self._last_alert_time) >= self._alert_cooldown

    def record_alert_sent(self):
        self._last_alert_time = time.time()
        self._stats["alerts_sent"] += 1

    def reset_session(self):
        self._session_start = time.time()
        self._ear_history.clear()
        self._blink_history.clear()
        self._typing_speeds.clear()
        logger.info("Fatigue session reset")

    def get_quick_status(self) -> str:
        if not self._last_report:
            return "normal"
        return self._last_report.fatigue_level

    def get_stats(self) -> dict:
        hours = round((time.time() - self._session_start) / 3600, 1)
        return {
            **self._stats,
            "session_hours": hours,
            "blinks_last_min": len(self._blink_history),
            "current_level": self.get_quick_status(),
        }

    def __repr__(self):
        return f"<FatigueDetector level={self.get_quick_status()} reports={self._stats['reports_generated']}>"