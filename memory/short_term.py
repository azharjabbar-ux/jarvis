"""Short-Term Memory — Current session context (50 turns)"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — SHORT TERM MEMORY                                ║
║                memory/short_term.py                                          ║
║                                                                              ║
║  Current session context — conversation turns, active KV store,             ║
║  emotion state, rolling window with TTL expiry.                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.ShortTermMemory")


@dataclass
class ConversationTurn:
    role: str                          # user | assistant | system
    content: str
    emotion: str = "neutral"
    source: str = "text"              # text | voice
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_llm_message(self) -> dict:
        return {"role": self.role, "content": self.content}

    def age_seconds(self) -> float:
        return time.time() - self.timestamp


@dataclass
class KVEntry:
    key: str
    value: Any
    created_at: float = field(default_factory=time.time)
    ttl: Optional[float] = None       # seconds; None = no expiry

    def is_expired(self) -> bool:
        if self.ttl is None:
            return False
        return (time.time() - self.created_at) > self.ttl


class ShortTermMemory:
    """
    Fast in-memory store for current session.

    Features:
    - Rolling conversation history (deque, configurable max)
    - Arbitrary key-value store with optional TTL
    - Emotion & intent history for last N turns
    - Thread-safe async access
    - Export to LLM message format
    - Session stats
    """

    def __init__(self, max_turns: int = 50):
        self.max_turns   = max_turns
        self._turns: deque = deque(maxlen=max_turns)
        self._kv: Dict[str, KVEntry] = {}
        self._emotion_history: List[str] = []
        self._intent_history:  List[str] = []
        self._lock = asyncio.Lock()
        self._session_start = time.time()
        self._stats = {"turns_added": 0, "kv_sets": 0, "kv_gets": 0}
        logger.debug("ShortTermMemory initialized")

    # ── CONVERSATION TURNS ────────────────────────────────────────────────────

    async def add_turn(
        self,
        user: str = "",
        assistant: str = "",
        emotion: str = "neutral",
        source: str = "text",
        metadata: Dict[str, Any] = None,
    ):
        """Add a user+assistant turn pair."""
        async with self._lock:
            if user:
                self._turns.append(ConversationTurn(
                    role="user", content=user, emotion=emotion,
                    source=source, metadata=metadata or {}
                ))
                self._stats["turns_added"] += 1
                self._emotion_history.append(emotion)
                if len(self._emotion_history) > 20:
                    self._emotion_history.pop(0)

            if assistant:
                self._turns.append(ConversationTurn(
                    role="assistant", content=assistant,
                    metadata=metadata or {}
                ))
                self._stats["turns_added"] += 1

    async def add_user(self, content: str, emotion: str = "neutral", source: str = "text"):
        async with self._lock:
            self._turns.append(ConversationTurn(role="user", content=content,
                                                 emotion=emotion, source=source))
            self._stats["turns_added"] += 1
            self._emotion_history.append(emotion)

    async def add_assistant(self, content: str):
        async with self._lock:
            self._turns.append(ConversationTurn(role="assistant", content=content))
            self._stats["turns_added"] += 1

    async def add_system(self, content: str):
        async with self._lock:
            self._turns.append(ConversationTurn(role="system", content=content))

    def get_turns(self, last_n: int = None) -> List[ConversationTurn]:
        turns = list(self._turns)
        return turns[-last_n:] if last_n else turns

    def get_for_llm(self, last_n: int = 20, include_system: bool = False) -> List[dict]:
        """Return conversation history in OpenAI/Claude message format."""
        return [
            t.to_llm_message() for t in self.get_turns(last_n)
            if t.role != "system" or include_system
        ]

    def get_last_user_message(self) -> str:
        for turn in reversed(list(self._turns)):
            if turn.role == "user":
                return turn.content
        return ""

    def get_last_assistant_message(self) -> str:
        for turn in reversed(list(self._turns)):
            if turn.role == "assistant":
                return turn.content
        return ""

    def clear_turns(self):
        self._turns.clear()
        logger.info("Conversation turns cleared")

    # ── KEY-VALUE STORE ───────────────────────────────────────────────────────

    async def set(self, key: str, value: Any, ttl: Optional[float] = None):
        """Store a value. Optional TTL in seconds."""
        async with self._lock:
            self._kv[key] = KVEntry(key=key, value=value, ttl=ttl)
            self._stats["kv_sets"] += 1

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value. Returns default if expired or missing."""
        entry = self._kv.get(key)
        if entry is None:
            return default
        if entry.is_expired():
            del self._kv[key]
            return default
        self._stats["kv_gets"] += 1
        return entry.value

    async def delete(self, key: str):
        async with self._lock:
            self._kv.pop(key, None)

    async def clear_expired(self):
        """Remove all expired KV entries."""
        async with self._lock:
            expired = [k for k, v in self._kv.items() if v.is_expired()]
            for k in expired:
                del self._kv[k]
            if expired:
                logger.debug(f"Cleared {len(expired)} expired KV entries")

    # ── EMOTION / INTENT TRACKING ─────────────────────────────────────────────

    def get_dominant_emotion(self) -> str:
        """Return the most frequent emotion in recent history."""
        if not self._emotion_history:
            return "neutral"
        from collections import Counter
        return Counter(self._emotion_history[-10:]).most_common(1)[0][0]

    def get_emotion_trend(self) -> str:
        """Simple trend: improving / worsening / stable."""
        if len(self._emotion_history) < 3:
            return "stable"
        positive = {"happy", "excited", "curious", "motivated"}
        negative = {"sad", "frustrated", "stressed", "tired", "angry"}
        recent   = self._emotion_history[-3:]
        pos_score = sum(1 for e in recent if e in positive)
        neg_score = sum(1 for e in recent if e in negative)
        if pos_score > neg_score:
            return "improving"
        elif neg_score > pos_score:
            return "worsening"
        return "stable"

    def add_intent(self, intent: str):
        self._intent_history.append(intent)
        if len(self._intent_history) > 20:
            self._intent_history.pop(0)

    def get_last_intent(self) -> str:
        return self._intent_history[-1] if self._intent_history else ""

    # ── STATS & EXPORT ────────────────────────────────────────────────────────

    def get_session_summary(self) -> dict:
        age_min = int((time.time() - self._session_start) / 60)
        return {
            "turns": len(self._turns),
            "kv_keys": len(self._kv),
            "session_age_min": age_min,
            "dominant_emotion": self.get_dominant_emotion(),
            "emotion_trend": self.get_emotion_trend(),
            "last_intent": self.get_last_intent(),
            **self._stats,
        }

    def export_turns(self) -> List[dict]:
        return [
            {"role": t.role, "content": t.content, "emotion": t.emotion,
             "timestamp": t.timestamp}
            for t in self._turns
        ]

    def __len__(self):
        return len(self._turns)

    def __repr__(self):
        return f"<ShortTermMemory turns={len(self._turns)} kv={len(self._kv)}>"