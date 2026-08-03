"""Context Manager — Tracks conversation and session context"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — CONTEXT MANAGER                                  ║
║                core/context_manager.py                                       ║
║                                                                              ║
║  Tracks full conversation context, active screen state, user mood,           ║
║  ongoing task context, and injects relevant memory into every LLM call.     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.ContextManager")


# ══════════════════════════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Turn:
    """A single conversation turn (user + assistant)."""
    role: str                               # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    emotion: str = "neutral"
    source: str = "text"                   # text | voice | system
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_llm_message(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class ScreenContext:
    """Current state of the user's screen."""
    active_app: str = ""
    window_title: str = ""
    visible_text: str = ""
    detected_elements: List[str] = field(default_factory=list)
    url: str = ""                          # if browser active
    timestamp: float = field(default_factory=time.time)

    def to_summary(self) -> str:
        parts = []
        if self.active_app:
            parts.append(f"App: {self.active_app}")
        if self.window_title:
            parts.append(f"Window: {self.window_title}")
        if self.url:
            parts.append(f"URL: {self.url}")
        return " | ".join(parts) if parts else "Unknown screen"


@dataclass
class SessionContext:
    """Full session-level context tracked across all turns."""
    session_id: str
    started_at: float = field(default_factory=time.time)
    user_name: str = ""
    current_emotion: str = "neutral"
    current_intent: str = ""
    current_agent: str = ""
    active_task_ids: List[str] = field(default_factory=list)
    screen: ScreenContext = field(default_factory=ScreenContext)
    user_goal: str = ""                     # What user is trying to accomplish
    last_input_source: str = "text"
    interaction_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════════
#  CONTEXT MANAGER
# ══════════════════════════════════════════════════════════════════════════════

class ContextManager:
    """
    Manages full conversation and environmental context for JARVIS.

    Responsibilities:
    - Maintain rolling conversation history (max_turns)
    - Track current session state (emotion, intent, active agent)
    - Store and retrieve screen context
    - Build context windows for LLM prompts
    - Detect topic shifts and reset context accordingly
    - Summarize long contexts to stay within token limits
    """

    def __init__(self, max_turns: int = 50, max_context_tokens: int = 6000):
        self.max_turns = max_turns
        self.max_context_tokens = max_context_tokens
        self._turns: deque = deque(maxlen=max_turns)
        self._session: Optional[SessionContext] = None
        self._kv: Dict[str, Any] = {}      # Arbitrary key-value store
        self._topic_history: List[str] = []
        self._lock = asyncio.Lock()
        logger.info("ContextManager initialized")

    # ── SESSION ───────────────────────────────────────────────────────────────

    async def start_session(self, session_id: str, user_name: str = ""):
        async with self._lock:
            self._session = SessionContext(session_id=session_id, user_name=user_name)
            self._turns.clear()
            self._kv.clear()
        logger.info(f"Session started: {session_id} | user={user_name}")

    def get_session(self) -> Optional[SessionContext]:
        return self._session

    # ── TURN MANAGEMENT ───────────────────────────────────────────────────────

    async def add_user_turn(
        self,
        content: str,
        emotion: str = "neutral",
        source: str = "text",
        metadata: Dict[str, Any] = None,
    ):
        async with self._lock:
            turn = Turn(role="user", content=content, emotion=emotion,
                        source=source, metadata=metadata or {})
            self._turns.append(turn)
            if self._session:
                self._session.current_emotion = emotion
                self._session.last_input_source = source
                self._session.interaction_count += 1

    async def add_assistant_turn(
        self,
        content: str,
        metadata: Dict[str, Any] = None,
    ):
        async with self._lock:
            turn = Turn(role="assistant", content=content, metadata=metadata or {})
            self._turns.append(turn)

    async def add_system_turn(self, content: str):
        async with self._lock:
            turn = Turn(role="system", content=content)
            self._turns.append(turn)

    def get_turns(self, last_n: int = None) -> List[Turn]:
        turns = list(self._turns)
        if last_n:
            turns = turns[-last_n:]
        return turns

    def get_history_for_llm(
        self,
        last_n: int = 20,
        include_system: bool = False,
    ) -> List[dict]:
        """Return turns in OpenAI/Claude message format for LLM calls."""
        turns = self.get_turns(last_n)
        messages = []
        for turn in turns:
            if turn.role == "system" and not include_system:
                continue
            messages.append(turn.to_llm_message())
        return messages

    def clear_history(self):
        self._turns.clear()
        logger.info("Conversation history cleared")

    # ── SCREEN CONTEXT ────────────────────────────────────────────────────────

    async def update_screen(self, screen: ScreenContext):
        async with self._lock:
            if self._session:
                self._session.screen = screen

    def get_screen(self) -> Optional[ScreenContext]:
        if self._session:
            return self._session.screen
        return None

    def get_screen_summary(self) -> str:
        s = self.get_screen()
        return s.to_summary() if s else ""

    # ── KEY-VALUE STORE ───────────────────────────────────────────────────────

    async def set(self, key: str, value: Any):
        async with self._lock:
            self._kv[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._kv.get(key, default)

    def delete(self, key: str):
        self._kv.pop(key, None)

    # ── INTENT & AGENT ────────────────────────────────────────────────────────

    async def set_current_intent(self, intent: str):
        async with self._lock:
            if self._session:
                self._session.current_intent = intent
                self._topic_history.append(intent)

    async def set_current_agent(self, agent: str):
        async with self._lock:
            if self._session:
                self._session.current_agent = agent

    async def set_user_goal(self, goal: str):
        async with self._lock:
            if self._session:
                self._session.user_goal = goal

    def get_current_intent(self) -> str:
        return self._session.current_intent if self._session else ""

    def get_current_emotion(self) -> str:
        return self._session.current_emotion if self._session else "neutral"

    def get_user_goal(self) -> str:
        return self._session.user_goal if self._session else ""

    # ── TOPIC SHIFT DETECTION ─────────────────────────────────────────────────

    def detect_topic_shift(self, new_intent: str) -> bool:
        """Returns True if the user seems to have changed topics."""
        if len(self._topic_history) < 2:
            return False
        last = self._topic_history[-1]
        # Simple check — real implementation uses embedding similarity
        return last != new_intent and new_intent not in ("clarify", "follow_up", "confirm")

    # ── CONTEXT WINDOW BUILDER ────────────────────────────────────────────────

    def build_context_block(self, include_screen: bool = True) -> str:
        """
        Build a context string to inject into LLM system prompts.
        Contains: emotion, intent, screen state, user goal, interaction count.
        """
        parts = []
        if self._session:
            s = self._session
            if s.user_name:
                parts.append(f"User: {s.user_name}")
            if s.current_emotion and s.current_emotion != "neutral":
                parts.append(f"Detected mood: {s.current_emotion}")
            if s.current_intent:
                parts.append(f"Current intent: {s.current_intent}")
            if s.user_goal:
                parts.append(f"User goal: {s.user_goal}")
            if s.current_agent:
                parts.append(f"Active agent: {s.current_agent}")
            if include_screen and s.screen.active_app:
                parts.append(f"Screen: {s.screen.to_summary()}")
        return " | ".join(parts)

    # ── STATS ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            "turns": len(self._turns),
            "kv_keys": len(self._kv),
            "session_active": self._session is not None,
            "interaction_count": self._session.interaction_count if self._session else 0,
            "current_emotion": self.get_current_emotion(),
            "current_intent": self.get_current_intent(),
        }

    def __repr__(self):
        return f"<ContextManager turns={len(self._turns)} session={self._session is not None}>"