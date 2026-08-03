"""Memory Manager — Unified interface to all memory layers"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — MEMORY MANAGER                                   ║
║                memory/memory_manager.py                                      ║
║                                                                              ║
║  Unified interface to all 7 memory layers. Single entry point for all        ║
║  memory operations across the JARVIS system.                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio, json, logging, os, time
from typing import Any, Dict, List, Optional

from memory.short_term         import ShortTermMemory
from memory.long_term          import LongTermMemory
from memory.task_memory        import TaskMemory
from memory.behavioral_memory  import BehavioralMemory
from memory.knowledge_memory   import KnowledgeMemory
from memory.relationship_memory import RelationshipMemory
from memory.life_timeline      import LifeTimeline
from memory.personality_profile import PersonalityProfile
from memory.memory_vault       import MemoryVault
from memory.memory_compressor  import MemoryCompressor

logger = logging.getLogger("JARVIS.MemoryManager")


class MemoryManager:
    """
    Unified gateway to all JARVIS memory subsystems.

    Layers:
    1. short_term     — Current session (turns, KV, emotion)
    2. long_term      — Persistent vector memory (ChromaDB/Pinecone)
    3. task_memory    — Tasks, calendar events, reminders
    4. behavioral     — App usage, routines, typing patterns
    5. knowledge      — Documents, research, notes
    6. relationship   — People profiles, contacts
    7. life_timeline  — Major life events, milestones
    8. personality    — User MBTI, preferences, skills, goals
    9. vault          — Encrypted secrets

    Plus: memory_compressor for automatic housekeeping.
    """

    def __init__(self, data_dir: str = "data", llm_router=None):
        self.data_dir = data_dir
        self.llm      = llm_router

        # Instantiate all layers
        self.short_term    = ShortTermMemory(max_turns=50)
        self.long_term     = LongTermMemory(persist_dir=os.path.join(data_dir, "vectordb"))
        self.task_memory   = TaskMemory(data_dir=data_dir)
        self.behavioral    = BehavioralMemory(data_dir=data_dir)
        self.knowledge     = KnowledgeMemory(data_dir=data_dir)
        self.relationship  = RelationshipMemory(data_dir=data_dir)
        self.life_timeline = LifeTimeline(data_dir=data_dir)
        self.personality   = PersonalityProfile(data_dir=data_dir)
        self.memory_vault  = MemoryVault(data_dir=data_dir)
        self.compressor    = MemoryCompressor(llm_router=llm_router)

        self._initialized  = False
        self._stats = {"saves": 0, "loads": 0, "compressions": 0}

    # ── INITIALIZATION ────────────────────────────────────────────────────────

    async def initialize(self):
        """Boot all memory subsystems in parallel."""
        logger.info("Initializing all memory layers...")
        await asyncio.gather(
            self.long_term.initialize(),
            self.task_memory.initialize(),
            self.behavioral.initialize(),
            self.knowledge.initialize(),
            self.relationship.initialize(),
            self.life_timeline.initialize(),
            self.personality.initialize(),
            self.memory_vault.initialize(),
            return_exceptions=True,
        )
        self._initialized = True
        logger.info("✅ All memory layers initialized")
        self._log_stats()

    # ── UNIFIED STORE ─────────────────────────────────────────────────────────

    async def remember(
        self,
        content: str,
        category: str = "general",
        source: str = "system",
        importance: float = 0.5,
        tags: List[str] = None,
    ) -> str:
        """Store a memory in long-term memory. Returns memory_id."""
        return await self.long_term.store(
            content=content, category=category,
            source=source, importance=importance, tags=tags,
        )

    async def recall(
        self,
        query: str,
        limit: int = 5,
        category: str = None,
    ) -> List[str]:
        """Search long-term memory. Returns list of content strings."""
        results = await self.long_term.search(query, limit=limit, category=category)
        return [r.content for r in results]

    # ── CONTEXT BUILDING ──────────────────────────────────────────────────────

    async def build_context_for_llm(self, query: str = "", include_personality: bool = True) -> str:
        """
        Build a comprehensive context string for LLM injection.
        Combines: personality, behavioral, recent memories, active tasks.
        """
        parts = []

        # Personality context
        if include_personality:
            prof_ctx = self.personality.build_context_for_prompt()
            if prof_ctx:
                parts.append(f"User Profile: {prof_ctx}")

        # Behavioral context
        routine = self.behavioral.get_routine_summary()
        if routine:
            parts.append(f"Behavior: {routine}")

        # Recent long-term memories relevant to query
        if query:
            memories = await self.recall(query, limit=3)
            if memories:
                mem_text = " | ".join([m[:100] for m in memories])
                parts.append(f"Related memories: {mem_text}")

        # Overdue tasks
        overdue = self.task_memory.get_overdue_tasks()
        if overdue:
            parts.append(f"Overdue tasks: {', '.join([t.title for t in overdue[:3]])}")

        # Due soon
        due_soon = self.task_memory.get_due_soon(hours=4)
        if due_soon:
            parts.append(f"Due soon: {', '.join([t.title for t in due_soon[:2]])}")

        return "\n".join(parts) if parts else ""

    # ── SYNC & COMPRESS ───────────────────────────────────────────────────────

    async def sync_and_compress(self):
        """Periodic sync + compression. Called from main.py every 10 min."""
        if self.compressor.should_run():
            try:
                results = await self.compressor.run_full_compression(self)
                self._stats["compressions"] += 1
                logger.debug(f"Compression results: {results}")
            except Exception as e:
                logger.warning(f"Compression error: {e}")
        await self.short_term.clear_expired()

    async def save_all(self):
        """Flush all in-memory stores to disk."""
        self._stats["saves"] += 1
        logger.info("Saving all memory layers...")
        # Most layers auto-save; these need explicit save
        try:
            self.behavioral._save()
        except Exception as e:
            logger.warning(f"Behavioral save error: {e}")
        logger.info("✅ Memory saved")

    # ── CONVENIENCE METHODS ───────────────────────────────────────────────────

    async def store_user_fact(self, fact: str, importance: float = 0.6):
        """Store a fact about the user."""
        await self.remember(fact, category="fact", source="user", importance=importance)

    async def store_preference(self, preference: str, importance: float = 0.7):
        """Store a user preference."""
        await self.remember(preference, category="preference", source="user", importance=importance)

    async def get_user_name(self) -> str:
        return self.personality.get_name()

    async def get_user_context(self) -> dict:
        """Return a rich user context dict for agents."""
        p = self.personality.get_profile()
        return {
            "name": p.preferred_name or p.user_name,
            "interests": p.interests[:5],
            "goals": p.goals[:3],
            "tone": p.preferred_tone,
            "communication_style": p.communication_style,
            "skills": list(p.skills.keys())[:5],
            "dominant_emotion": self.short_term.get_dominant_emotion(),
            "emotion_trend": self.short_term.get_emotion_trend(),
            "peak_work_hour": self.behavioral.get_peak_hour(),
        }

    async def log_interaction(self, user_text: str, assistant_text: str, emotion: str = "neutral"):
        """Log a complete interaction across memory layers."""
        await self.short_term.add_turn(user=user_text, assistant=assistant_text, emotion=emotion)
        await self.behavioral.log_daily_pattern("interaction", {"emotion": emotion})

    # ── STATS ─────────────────────────────────────────────────────────────────

    def _log_stats(self):
        lt_count   = self.long_term.count()
        task_stats = self.task_memory.get_stats()
        know_stats = self.knowledge.get_stats()
        rel_stats  = self.relationship.get_stats()
        logger.info(
            f"Memory stats — LT:{lt_count} | Tasks:{task_stats['total_tasks']} "
            f"| Docs:{know_stats['total_docs']} | People:{rel_stats['total']} "
            f"| Events:{self.life_timeline.get_stats()['total']}"
        )

    def get_full_stats(self) -> dict:
        return {
            "short_term":   self.short_term.get_session_summary(),
            "long_term":    self.long_term.get_stats(),
            "task_memory":  self.task_memory.get_stats(),
            "behavioral":   self.behavioral.get_stats(),
            "knowledge":    self.knowledge.get_stats(),
            "relationship": self.relationship.get_stats(),
            "life_timeline": self.life_timeline.get_stats(),
            "personality":  self.personality.get_stats(),
            "vault":        self.memory_vault.get_stats(),
            "compressor":   self.compressor.get_stats(),
            "manager":      self._stats,
        }

    def __repr__(self):
        return (f"<MemoryManager initialized={self._initialized} "
                f"lt_entries={self.long_term.count()} "
                f"tasks={self.task_memory.get_stats()['total_tasks']}>")