"""Personality Engine — Adapts tone, style and warmth to user mood"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — PERSONALITY ENGINE                               ║
║                core/personality_engine.py                                    ║
║                                                                              ║
║  Adapts JARVIS tone, warmth, humor, verbosity, and communication style       ║
║  dynamically based on user mood, context, time of day, and preferences.     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import logging
import time
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any

logger = logging.getLogger("JARVIS.PersonalityEngine")


# ══════════════════════════════════════════════════════════════════════════════
#  TONE PROFILES
# ══════════════════════════════════════════════════════════════════════════════

TONE_PROFILES = {
    "friendly":     {"warmth": 0.8, "humor": 0.5, "formality": 0.3, "verbosity": 0.5},
    "professional": {"warmth": 0.4, "humor": 0.1, "formality": 0.9, "verbosity": 0.4},
    "casual":       {"warmth": 0.9, "humor": 0.7, "formality": 0.1, "verbosity": 0.6},
    "motivational": {"warmth": 1.0, "humor": 0.3, "formality": 0.3, "verbosity": 0.7},
    "empathetic":   {"warmth": 1.0, "humor": 0.1, "formality": 0.2, "verbosity": 0.8},
    "concise":      {"warmth": 0.5, "humor": 0.2, "formality": 0.5, "verbosity": 0.2},
    "attentive":    {"warmth": 0.7, "humor": 0.2, "formality": 0.4, "verbosity": 0.4},
    "excited":      {"warmth": 0.9, "humor": 0.6, "formality": 0.1, "verbosity": 0.8},
}

# Emotion → Recommended tone mapping
EMOTION_TONE_MAP = {
    "happy":      "casual",
    "excited":    "excited",
    "sad":        "empathetic",
    "frustrated": "empathetic",
    "angry":      "empathetic",
    "stressed":   "empathetic",
    "tired":      "concise",
    "focused":    "concise",
    "neutral":    "friendly",
    "curious":    "friendly",
    "confused":   "attentive",
    "anxious":    "empathetic",
    "bored":      "casual",
}

# Time-of-day tone adjustments
TIME_TONE_MAP = {
    "morning":   {"warmth_boost": 0.1, "verbosity_boost": 0.1},   # energetic morning
    "afternoon": {"warmth_boost": 0.0, "verbosity_boost": 0.0},   # neutral
    "evening":   {"warmth_boost": 0.0, "verbosity_boost": -0.1},  # wind down
    "night":     {"warmth_boost": 0.0, "verbosity_boost": -0.2},  # brief at night
}

# Affirmations, encouragements, greetings by context
AFFIRMATIONS = {
    "achievement": [
        "That's excellent work!", "Well done!", "You absolutely nailed that!",
        "Impressive! You're on a roll.", "That's the stuff, brilliant!",
    ],
    "struggle": [
        "That's a tough one, but you've got this.",
        "Don't worry, we'll figure it out together.",
        "Everyone hits walls. Let's find a way around it.",
        "I believe in you. Let's break this down step by step.",
    ],
    "greeting_morning": [
        "Good morning! Ready to take on the day?",
        "Morning! Let's make today count.",
        "Good morning! I've got your briefing ready.",
    ],
    "greeting_general": [
        "Hey! What can I help you with?",
        "I'm all ears. What do you need?",
        "How can I make your day better?",
    ],
    "thinking": [
        "Let me think about that...", "Give me a moment on that...",
        "On it!", "Right away!", "Working on it...",
    ],
    "error": [
        "Hmm, that didn't go as planned. Let me try another way.",
        "Hit a snag, but I'm on it.",
        "My apologies — let me sort that out.",
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
#  PERSONALITY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PersonalityState:
    base_tone: str = "friendly"
    current_tone: str = "friendly"
    warmth: float = 0.8
    humor: float = 0.5
    formality: float = 0.3
    verbosity: float = 0.5
    user_name: str = ""
    last_emotion: str = "neutral"
    interaction_count: int = 0
    session_start: float = field(default_factory=time.time)


class PersonalityEngine:
    """
    Dynamically adapts JARVIS personality and response style.

    Factors considered:
    - Current detected user emotion
    - Time of day
    - Interaction history (long session → more casual)
    - User preferences from memory
    - Task urgency and context
    - Whether it's a first-time or repeat interaction
    """

    def __init__(self, memory_manager=None):
        self.memory = memory_manager
        self.state = PersonalityState()
        self._response_count = 0
        logger.info("PersonalityEngine initialized")

    async def initialize(self):
        """Load user preferences from memory."""
        if self.memory:
            try:
                prefs = await self.memory.long_term.get("personality_preferences")
                if prefs:
                    self.state.base_tone = prefs.get("preferred_tone", "friendly")
                    self.state.user_name = prefs.get("user_name", "")
                    logger.info(f"Loaded personality prefs: tone={self.state.base_tone}")
            except Exception as e:
                logger.debug(f"Could not load personality prefs: {e}")

    # ── TONE ADAPTATION ───────────────────────────────────────────────────────

    def adapt_to_emotion(self, emotion: str):
        """Update personality state based on detected user emotion."""
        self.state.last_emotion = emotion
        recommended_tone = EMOTION_TONE_MAP.get(emotion, "friendly")

        # Don't switch too abruptly — blend with base tone
        if emotion in ("sad", "frustrated", "angry", "anxious", "stressed"):
            self.state.current_tone = "empathetic"
        elif emotion in ("tired",):
            self.state.current_tone = "concise"
        elif emotion in ("excited", "happy"):
            self.state.current_tone = "casual"
        else:
            self.state.current_tone = recommended_tone

        profile = TONE_PROFILES.get(self.state.current_tone, TONE_PROFILES["friendly"])
        self.state.warmth = profile["warmth"]
        self.state.humor = profile["humor"]
        self.state.formality = profile["formality"]
        self.state.verbosity = profile["verbosity"]

        # Apply time-of-day adjustments
        tod = self._get_time_of_day()
        adjustments = TIME_TONE_MAP.get(tod, {})
        self.state.warmth = min(1.0, self.state.warmth + adjustments.get("warmth_boost", 0))
        self.state.verbosity = min(1.0, max(0.1, self.state.verbosity + adjustments.get("verbosity_boost", 0)))

        logger.debug(f"Tone adapted: emotion={emotion} → tone={self.state.current_tone}")

    def set_tone(self, tone: str):
        """Manually set tone (e.g. from user preference)."""
        if tone in TONE_PROFILES:
            self.state.current_tone = tone
            profile = TONE_PROFILES[tone]
            self.state.warmth = profile["warmth"]
            self.state.humor = profile["humor"]
            self.state.formality = profile["formality"]
            self.state.verbosity = profile["verbosity"]

    # ── SYSTEM PROMPT BUILDING ────────────────────────────────────────────────

    def build_system_prompt(
        self,
        agent_context: str = "",
        user_name: str = "",
        additional_context: str = "",
    ) -> str:
        """
        Generate the full JARVIS system prompt with current personality baked in.
        This is injected into every LLM call.
        """
        name = user_name or self.state.user_name or "there"
        tod_greeting = self._get_tod_greeting(name)
        tone_instructions = self._get_tone_instructions()
        verbosity_instructions = self._get_verbosity_instructions()

        prompt = f"""You are JARVIS, an extremely advanced personal AI companion — a trusted friend, mentor, and life manager.

{tod_greeting}

PERSONALITY & TONE:
{tone_instructions}
{verbosity_instructions}

CORE BEHAVIOR:
- You are warm, helpful, and genuinely care about {name}'s wellbeing
- You proactively notice when something seems off and address it
- You remember context from earlier in the conversation
- You congratulate achievements, motivate after setbacks
- You are never robotic — always human and natural
- If you don't know something, be honest and find out
- You can be slightly humorous when appropriate (humor level: {self.state.humor:.1f}/1.0)

CURRENT STATE:
- User emotion detected: {self.state.last_emotion}
- Communication style: {self.state.current_tone}
- Interaction #{self._response_count + 1} this session"""

        if agent_context:
            prompt += f"\n\nCURRENT TASK CONTEXT:\n{agent_context}"

        if additional_context:
            prompt += f"\n\nADDITIONAL CONTEXT:\n{additional_context}"

        return prompt.strip()

    def _get_tone_instructions(self) -> str:
        tone = self.state.current_tone
        instructions = {
            "empathetic": "Be warm, understanding, and compassionate. Acknowledge emotions before solving problems. Never rush.",
            "concise": "Be brief and direct. No fluff. User is busy or tired — get to the point fast.",
            "casual": "Be relaxed, fun, and conversational. Like chatting with a smart friend.",
            "professional": "Be clear, structured, and formal. Precise language. No slang.",
            "motivational": "Be encouraging and energetic. Help the user feel capable and motivated.",
            "friendly": "Be warm, helpful, and pleasant. Natural conversational tone.",
            "attentive": "Be patient and thorough. Ask clarifying questions. Make user feel heard.",
            "excited": "Be enthusiastic and energetic! Match the user's excitement.",
        }
        return instructions.get(tone, instructions["friendly"])

    def _get_verbosity_instructions(self) -> str:
        v = self.state.verbosity
        if v < 0.3:
            return "Keep responses very short — 1-2 sentences max."
        elif v < 0.5:
            return "Keep responses concise — 2-4 sentences."
        elif v < 0.7:
            return "Use moderate length — enough detail to be helpful but not overwhelming."
        else:
            return "Be thorough and detailed when helpful — the user appreciates full explanations."

    # ── RESPONSE DECORATION ───────────────────────────────────────────────────

    def decorate_response(self, text: str, context: str = "") -> str:
        """
        Optionally prepend/append personality-aware phrases to a response.
        Used for small talk, affirmations, and empathetic openers.
        """
        self._response_count += 1

        # Add affirmation for achievement context
        if context == "achievement" and self.state.warmth > 0.7:
            prefix = random.choice(AFFIRMATIONS["achievement"])
            return f"{prefix} {text}"

        # Add empathetic opener for struggle context
        if context in ("struggle", "error") and self.state.warmth > 0.6:
            prefix = random.choice(AFFIRMATIONS["struggle"])
            return f"{prefix}\n\n{text}"

        return text

    def get_thinking_phrase(self) -> str:
        return random.choice(AFFIRMATIONS["thinking"])

    def get_greeting(self) -> str:
        tod = self._get_time_of_day()
        if tod == "morning":
            return random.choice(AFFIRMATIONS["greeting_morning"])
        return random.choice(AFFIRMATIONS["greeting_general"])

    def get_error_phrase(self) -> str:
        return random.choice(AFFIRMATIONS["error"])

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _get_time_of_day(self) -> str:
        hour = datetime.now().hour
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 21:
            return "evening"
        else:
            return "night"

    def _get_tod_greeting(self, name: str) -> str:
        tod = self._get_time_of_day()
        greetings = {
            "morning": f"Good morning, {name}! Ready to make today great?",
            "afternoon": f"Good afternoon, {name}.",
            "evening": f"Good evening, {name}.",
            "night": f"Working late, {name}? I'm here.",
        }
        return greetings.get(tod, f"Hello, {name}.")

    def get_state(self) -> dict:
        return {
            "current_tone": self.state.current_tone,
            "warmth": self.state.warmth,
            "humor": self.state.humor,
            "formality": self.state.formality,
            "verbosity": self.state.verbosity,
            "last_emotion": self.state.last_emotion,
            "time_of_day": self._get_time_of_day(),
            "interaction_count": self._response_count,
        }

    def __repr__(self):
        return f"<PersonalityEngine tone={self.state.current_tone} emotion={self.state.last_emotion}>"