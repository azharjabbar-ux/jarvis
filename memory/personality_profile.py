"""Personality Profile — MBTI-style user model and preferences"""
"""JARVIS — Personality Profile | memory/personality_profile.py
MBTI-style user model, communication preferences, interests, skill map.
"""
import asyncio, json, logging, os, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.PersonalityProfile")


@dataclass
class UserProfile:
    user_name: str = ""
    preferred_name: str = ""
    mbti_type: str = ""               # e.g. INTJ, ENFP
    communication_style: str = "balanced"  # direct|diplomatic|balanced|detailed
    preferred_tone: str = "friendly"
    humor_appreciation: str = "moderate"  # none|light|moderate|high
    learning_style: str = "visual"    # visual|auditory|reading|kinesthetic
    work_style: str = "focused"       # focused|multitasker|collaborative
    motivation_style: str = "achievement"  # achievement|social|autonomy|purpose
    stress_response: str = "problem_solve"  # problem_solve|withdraw|talk
    interests: List[str] = field(default_factory=list)
    skills: Dict[str, str] = field(default_factory=dict)   # skill → level (beginner/intermediate/expert)
    goals: List[str] = field(default_factory=list)
    dislikes: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=lambda: ["English"])
    timezone: str = "auto"
    wake_time: str = "07:00"
    sleep_time: str = "23:00"
    occupation: str = ""
    education: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "user_name": self.user_name, "preferred_name": self.preferred_name,
            "mbti_type": self.mbti_type, "communication_style": self.communication_style,
            "preferred_tone": self.preferred_tone, "humor_appreciation": self.humor_appreciation,
            "learning_style": self.learning_style, "work_style": self.work_style,
            "motivation_style": self.motivation_style, "stress_response": self.stress_response,
            "interests": self.interests, "skills": self.skills,
            "goals": self.goals, "dislikes": self.dislikes,
            "languages": self.languages, "timezone": self.timezone,
            "wake_time": self.wake_time, "sleep_time": self.sleep_time,
            "occupation": self.occupation, "education": self.education,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UserProfile":
        p = cls()
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p


class PersonalityProfile:
    """
    Builds and maintains a dynamic user personality model.

    Features:
    - Store and update user profile (MBTI, preferences, style)
    - Track interests, skills, goals over time
    - Infer personality traits from interaction patterns
    - Generate personalized system prompt context
    - Compare current vs historical traits (growth tracking)
    """

    def __init__(self, data_dir: str = "data"):
        self._file    = os.path.join(data_dir, "user_profile.json")
        self._profile = UserProfile()
        self._trait_observations: List[Dict] = []
        self._lock    = asyncio.Lock()
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    async def initialize(self):
        logger.info(f"PersonalityProfile ready | user={self._profile.user_name or 'unknown'}")

    # ── PROFILE MANAGEMENT ────────────────────────────────────────────────────

    async def update(self, **kwargs):
        """Update any profile field."""
        async with self._lock:
            for key, val in kwargs.items():
                if hasattr(self._profile, key):
                    setattr(self._profile, key, val)
            self._profile.updated_at = time.time()
            self._save()

    async def add_interest(self, interest: str):
        async with self._lock:
            if interest not in self._profile.interests:
                self._profile.interests.append(interest)
                self._save()

    async def add_skill(self, skill: str, level: str = "beginner"):
        async with self._lock:
            self._profile.skills[skill] = level
            self._save()

    async def add_goal(self, goal: str):
        async with self._lock:
            if goal not in self._profile.goals:
                self._profile.goals.append(goal)
                if len(self._profile.goals) > 20:
                    self._profile.goals = self._profile.goals[-15:]
                self._save()

    async def remove_goal(self, goal: str):
        async with self._lock:
            self._profile.goals = [g for g in self._profile.goals if goal.lower() not in g.lower()]
            self._save()

    # ── INFERENCE ─────────────────────────────────────────────────────────────

    async def observe_behavior(self, observation_type: str, data: Dict):
        """
        Record a behavioral observation to infer personality traits over time.
        e.g.: {"type": "prefers_detailed", "context": "code explanation"}
        """
        async with self._lock:
            self._trait_observations.append({
                "type": observation_type, "data": data, "ts": time.time()
            })
            if len(self._trait_observations) > 500:
                self._trait_observations = self._trait_observations[-400:]
            self._infer_traits()
            self._save()

    def _infer_traits(self):
        """Update profile based on accumulated observations."""
        type_counts: Dict[str, int] = {}
        for obs in self._trait_observations[-50:]:
            t = obs.get("type", "")
            type_counts[t] = type_counts.get(t, 0) + 1

        if type_counts.get("prefers_brief", 0) > type_counts.get("prefers_detailed", 0) * 1.5:
            self._profile.communication_style = "direct"
        elif type_counts.get("prefers_detailed", 0) > type_counts.get("prefers_brief", 0) * 1.5:
            self._profile.communication_style = "detailed"

        if type_counts.get("humor_positive", 0) >= 3:
            self._profile.humor_appreciation = "high"
        elif type_counts.get("humor_negative", 0) >= 3:
            self._profile.humor_appreciation = "none"

    # ── CONTEXT GENERATION ────────────────────────────────────────────────────

    def build_context_for_prompt(self) -> str:
        """Generate a context string to inject into LLM system prompts."""
        p = self._profile
        parts = []
        if p.preferred_name or p.user_name:
            parts.append(f"User name: {p.preferred_name or p.user_name}")
        if p.occupation:
            parts.append(f"Occupation: {p.occupation}")
        if p.communication_style:
            parts.append(f"Communication style: {p.communication_style}")
        if p.interests:
            parts.append(f"Interests: {', '.join(p.interests[:5])}")
        if p.goals:
            parts.append(f"Current goals: {', '.join(p.goals[:3])}")
        if p.skills:
            expert = [s for s, l in p.skills.items() if l == "expert"]
            if expert:
                parts.append(f"Expert in: {', '.join(expert[:3])}")
        return " | ".join(parts) if parts else ""

    def get_profile(self) -> UserProfile:
        return self._profile

    def get_dict(self) -> dict:
        return self._profile.to_dict()

    def get_name(self) -> str:
        return self._profile.preferred_name or self._profile.user_name or ""

    def is_complete(self) -> bool:
        p = self._profile
        return bool(p.user_name and p.interests and p.goals)

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            data = {"profile": self._profile.to_dict(), "observations": self._trait_observations[-100:]}
            with open(self._file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Profile save failed: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            if isinstance(data, dict) and "profile" in data:
                self._profile = UserProfile.from_dict(data["profile"])
                self._trait_observations = data.get("observations", [])
            else:
                self._profile = UserProfile.from_dict(data)
        except Exception as e:
            logger.warning(f"Profile load failed: {e}")

    def get_stats(self) -> dict:
        p = self._profile
        return {
            "user": p.user_name, "mbti": p.mbti_type,
            "interests": len(p.interests), "skills": len(p.skills),
            "goals": len(p.goals), "observations": len(self._trait_observations),
            "profile_complete": self.is_complete(),
        }

    def __repr__(self):
        return f"<PersonalityProfile user={self._profile.user_name} complete={self.is_complete()}>"