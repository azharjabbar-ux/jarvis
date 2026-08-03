"""Response Generator — Build personality-aware responses"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — RESPONSE GENERATOR                               ║
║                output/response_generator.py                                  ║
║                                                                              ║
║  Builds personality-aware, context-rich responses from raw agent output.     ║
║  Handles formatting, length control, tone injection, and multi-modal output. ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.ResponseGenerator")

# Response length targets by verbosity setting
LENGTH_TARGETS = {
    "brief":    {"min_words": 5,  "max_words": 30,  "max_sentences": 2},
    "concise":  {"min_words": 15, "max_words": 80,  "max_sentences": 4},
    "normal":   {"min_words": 30, "max_words": 200, "max_sentences": 8},
    "detailed": {"min_words": 80, "max_words": 500, "max_sentences": 20},
    "adaptive": {"min_words": 5,  "max_words": 300, "max_sentences": 12},
}

# Emotion → response opener injection
EMPATHETIC_OPENERS = {
    "sad":        ["I hear you. ", "That's tough, and I'm here for you. ", "I understand this is hard. "],
    "frustrated": ["I get it — that's really frustrating. ", "Let's figure this out together. ", "That would frustrate anyone. "],
    "stressed":   ["Take a breath — we'll handle this. ", "Let's break this down step by step. ", "I've got you. "],
    "tired":      ["I'll keep this short since you're tired. ", "Quick answer: ", "Here's the short version: "],
    "excited":    ["Love the energy! ", "Yes! Let's do this! ", ""],
    "happy":      ["", "Great! ", ""],
    "anxious":    ["No need to worry — here's what we'll do. ", "Let's take this one step at a time. "],
}

# Topic-based closing suggestions
CLOSING_SUGGESTIONS = {
    "code":       "Want me to run or test this code?",
    "research":   "Should I dig deeper into any of these points?",
    "email":      "Ready to send this, or want any changes?",
    "calendar":   "Shall I add anything else to your schedule?",
    "finance":    "Want a full spending report?",
    "health":     "Let me know if you'd like a wellness check.",
    "learning":   "Want me to quiz you on this?",
}


@dataclass
class GeneratedResponse:
    """A fully formatted JARVIS response."""
    text: str                          # Full display text
    speak_text: str = ""              # Shorter TTS version (strips markdown)
    tone: str = "friendly"
    emotion_used: str = "neutral"
    verbosity: str = "normal"
    word_count: int = 0
    has_code: bool = False
    has_list: bool = False
    actions_suggested: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "speak": self.speak_text or self.text,
            "tone": self.tone,
            "word_count": self.word_count,
            "has_code": self.has_code,
        }


class ResponseGenerator:
    """
    Transforms raw agent/LLM output into polished, personality-adapted responses.

    Pipeline:
    1. Determine verbosity from personality + emotion + urgency
    2. Inject empathetic opener if needed
    3. Format content (markdown, bullets, code blocks)
    4. Enforce length limits
    5. Add closing suggestion if appropriate
    6. Generate separate TTS-friendly text (no markdown)
    7. Return GeneratedResponse
    """

    def __init__(self, personality_engine=None, llm_router=None):
        self.personality = personality_engine
        self.llm         = llm_router
        self._stats = {"generated": 0, "reformatted": 0, "trimmed": 0}

    # ── MAIN GENERATE METHOD ──────────────────────────────────────────────────

    async def generate(
        self,
        raw_text: str,
        emotion: str    = "neutral",
        tone: str       = "friendly",
        intent: str     = "",
        agent: str      = "",
        verbosity: str  = "adaptive",
        add_opener: bool = True,
        add_closing: bool = True,
    ) -> GeneratedResponse:
        """
        Generate a polished JARVIS response from raw text.

        Args:
            raw_text:    Raw output from agent or LLM
            emotion:     Current detected user emotion
            tone:        JARVIS personality tone
            intent:      Intent that triggered this response
            agent:       Agent that produced the output
            verbosity:   Response length preference
            add_opener:  Inject empathetic opener
            add_closing: Add follow-up suggestion

        Returns:
            GeneratedResponse with display text + TTS text
        """
        self._stats["generated"] += 1

        if not raw_text:
            fallback = "Done! Let me know if you need anything else."
            return GeneratedResponse(text=fallback, speak_text=fallback, tone=tone, emotion_used=emotion)

        # Step 1: Determine effective verbosity
        effective_verbosity = self._determine_verbosity(verbosity, emotion, tone)

        # Step 2: Clean raw text
        cleaned = self._clean_raw_text(raw_text)

        # Step 3: Detect content types
        has_code  = bool(re.search(r"```[\s\S]*?```", cleaned))
        has_list  = bool(re.search(r"^\s*[-•*]\s", cleaned, re.MULTILINE))

        # Step 4: Apply length limits (preserve code blocks)
        trimmed = self._apply_length_limits(cleaned, effective_verbosity, has_code)
        if len(trimmed) < len(cleaned):
            self._stats["trimmed"] += 1

        # Step 5: Inject empathetic opener
        opener = ""
        if add_opener and emotion in EMPATHETIC_OPENERS:
            import random
            openers = EMPATHETIC_OPENERS[emotion]
            opener  = random.choice(openers) if openers else ""

        # Step 6: Add closing suggestion
        closing = ""
        if add_closing:
            category = self._categorize_intent(intent, agent)
            closing  = CLOSING_SUGGESTIONS.get(category, "")
            if closing and len(trimmed.split()) > 30:
                closing = f"\n\n*{closing}*"
            else:
                closing = ""

        # Step 7: Assemble final text
        final_text = f"{opener}{trimmed}{closing}".strip()

        # Step 8: Generate TTS-friendly version
        speak_text = self._make_speak_text(final_text, effective_verbosity)

        # Step 9: Detect suggested actions
        actions = self._detect_suggested_actions(final_text, intent)

        response = GeneratedResponse(
            text=final_text,
            speak_text=speak_text,
            tone=tone,
            emotion_used=emotion,
            verbosity=effective_verbosity,
            word_count=len(final_text.split()),
            has_code=has_code,
            has_list=has_list,
            actions_suggested=actions,
        )

        logger.debug(f"Response generated: {len(final_text)} chars | emotion={emotion} tone={tone}")
        return response

    # ── LLM REFORMATTING ──────────────────────────────────────────────────────

    async def reformat_with_llm(
        self,
        text: str,
        instruction: str,
        max_tokens: int = 300,
    ) -> str:
        """Use LLM to reformat/improve a response."""
        if not self.llm:
            return text
        self._stats["reformatted"] += 1
        try:
            prompt = f"{instruction}\n\nText to reformat:\n{text}"
            return await self.llm.complete(prompt, max_tokens=max_tokens)
        except Exception as e:
            logger.warning(f"LLM reformat failed: {e}")
            return text

    async def make_conversational(self, text: str, emotion: str = "neutral") -> str:
        """Transform robotic/bullet-point text into natural conversational speech."""
        if len(text.split()) < 20:
            return text   # Short enough already
        instruction = (
            f"Rewrite this text in a warm, conversational style for someone who is {emotion}. "
            "Remove bullet points. Write in flowing sentences. Keep it concise."
        )
        return await self.reformat_with_llm(text, instruction, max_tokens=200)

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _determine_verbosity(self, requested: str, emotion: str, tone: str) -> str:
        if requested != "adaptive":
            return requested
        # Adaptive: use emotion and tone to decide
        if emotion in ("tired", "stressed") or tone == "concise":
            return "concise"
        if tone in ("professional", "attentive"):
            return "normal"
        if tone in ("casual", "excited"):
            return "normal"
        # Use personality engine if available
        if self.personality:
            v = self.personality.state.verbosity
            if v < 0.3:   return "brief"
            if v < 0.5:   return "concise"
            if v < 0.7:   return "normal"
            return "detailed"
        return "normal"

    def _clean_raw_text(self, text: str) -> str:
        """Remove artifacts, normalize whitespace, fix encoding."""
        # Remove excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove trailing/leading whitespace
        text = text.strip()
        # Fix common LLM artifacts
        text = re.sub(r"^(Answer:|Response:|JARVIS:|Output:)\s*", "", text, flags=re.IGNORECASE)
        # Remove repeated words (simple dedup)
        text = re.sub(r"\b(\w+)\s+\1\b", r"\1", text)
        return text

    def _apply_length_limits(self, text: str, verbosity: str, has_code: bool) -> str:
        """Trim text to verbosity limits, preserving code blocks."""
        limits = LENGTH_TARGETS.get(verbosity, LENGTH_TARGETS["normal"])
        max_words = limits["max_words"]

        if has_code:
            max_words = max(max_words, 500)   # Don't trim code

        words = text.split()
        if len(words) <= max_words:
            return text

        # Find good truncation point (sentence boundary)
        truncated = " ".join(words[:max_words])
        last_period = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))
        if last_period > len(truncated) * 0.7:
            truncated = truncated[:last_period + 1]

        return truncated

    def _make_speak_text(self, text: str, verbosity: str) -> str:
        """Generate TTS-optimized text — strip markdown, limit length."""
        # Remove code blocks entirely for TTS
        speak = re.sub(r"```[\s\S]*?```", "[code snippet]", text)
        # Remove markdown formatting
        speak = re.sub(r"\*\*(.*?)\*\*", r"\1", speak)   # bold
        speak = re.sub(r"\*(.*?)\*",     r"\1", speak)   # italic
        speak = re.sub(r"`([^`]+)`",     r"\1", speak)   # inline code
        speak = re.sub(r"#{1,6}\s+",    "",     speak)   # headers
        speak = re.sub(r"^\s*[-•*]\s+", "",     speak, flags=re.MULTILINE)  # bullets → plain
        speak = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", speak)  # links → text
        speak = re.sub(r"\n+", " ", speak)
        speak = speak.strip()

        # Limit TTS length for long responses
        max_speak_words = {"brief": 30, "concise": 60, "normal": 100, "detailed": 150}.get(verbosity, 100)
        words = speak.split()
        if len(words) > max_speak_words:
            speak = " ".join(words[:max_speak_words])
            # Find sentence boundary
            last_end = max(speak.rfind("."), speak.rfind("!"), speak.rfind("?"))
            if last_end > len(speak) * 0.6:
                speak = speak[:last_end + 1]
            speak += " I'll display the full response for you."

        return speak

    def _categorize_intent(self, intent: str, agent: str) -> str:
        """Map intent/agent to a CLOSING_SUGGESTIONS category."""
        mapping = {
            "coding": "code", "code": "code",
            "research": "research", "email": "email",
            "calendar": "calendar", "finance": "finance",
            "health": "health", "learning": "learning",
        }
        for key, cat in mapping.items():
            if key in intent.lower() or key in agent.lower():
                return cat
        return ""

    def _detect_suggested_actions(self, text: str, intent: str) -> List[str]:
        """Extract implicit action suggestions from text."""
        actions = []
        text_lower = text.lower()
        if "send" in text_lower and "email" in text_lower:
            actions.append("send_email")
        if "schedule" in text_lower or "calendar" in text_lower:
            actions.append("add_calendar_event")
        if "download" in text_lower:
            actions.append("download_file")
        if "run" in text_lower and ("code" in text_lower or "script" in text_lower):
            actions.append("run_code")
        return actions

    # ── QUICK FORMATTERS ──────────────────────────────────────────────────────

    def format_list(self, items: List[str], intro: str = "") -> str:
        """Format a list with natural language flow."""
        if not items:
            return intro
        if len(items) == 1:
            return f"{intro} {items[0]}" if intro else items[0]
        if len(items) == 2:
            return f"{intro} {items[0]} and {items[1]}" if intro else f"{items[0]} and {items[1]}"
        bullets = "\n".join([f"• {item}" for item in items])
        return f"{intro}\n{bullets}" if intro else bullets

    def format_data_table(self, data: List[Dict], columns: List[str]) -> str:
        """Format structured data into a readable table."""
        if not data:
            return "No data available."
        header = " | ".join(columns)
        sep    = "-" * len(header)
        rows   = []
        for row in data:
            rows.append(" | ".join(str(row.get(col, "")) for col in columns))
        return f"{header}\n{sep}\n" + "\n".join(rows)

    def get_stats(self) -> dict:
        return self._stats

    def __repr__(self):
        return f"<ResponseGenerator generated={self._stats['generated']}>"