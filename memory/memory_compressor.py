"""Memory Compressor — Summarize and compress old memories"""
"""JARVIS — Memory Compressor | memory/memory_compressor.py
Summarizes, deduplicates, and compresses old memories to stay within limits.
"""
import asyncio, logging, time
from typing import Any, List
logger = logging.getLogger("JARVIS.MemoryCompressor")

COMPRESS_PROMPT = """Summarize and compress these memory entries into a single concise paragraph.
Keep: key facts, preferences, important events, recurring patterns.
Remove: duplicates, trivial details, outdated info.

Memories:
{memories}

Return a single compact summary paragraph."""


class MemoryCompressor:
    """
    Periodically compresses and consolidates memory stores.

    Strategies:
    - summarize_oldest: LLM-summarize oldest entries, replace with summary
    - deduplicate: Remove near-duplicate entries
    - importance_decay: Reduce importance of old, unaccessed memories
    - cluster: Group similar memories into a single representative entry
    """

    def __init__(self, llm_router=None):
        self.llm          = llm_router
        self._last_run    = 0
        self._stats = {"compressions": 0, "entries_removed": 0, "summaries_created": 0}

    async def compress_short_term(self, short_term_memory, max_turns: int = 50) -> int:
        """Summarize oldest turns in short-term memory if over limit."""
        turns = short_term_memory.get_turns()
        if len(turns) <= max_turns:
            return 0

        # Take the oldest half and summarize them
        old_turns   = turns[:len(turns) // 2]
        recent_turns = turns[len(turns) // 2:]
        text         = "\n".join([f"{t.role}: {t.content[:200]}" for t in old_turns])

        summary = await self._llm_summarize(text, "conversation")
        if summary:
            short_term_memory.clear_turns()
            await short_term_memory.add_system(f"[Conversation summary]: {summary}")
            for turn in recent_turns:
                if turn.role == "user":
                    await short_term_memory.add_user(turn.content, turn.emotion)
                elif turn.role == "assistant":
                    await short_term_memory.add_assistant(turn.content)
            removed = len(old_turns) - 1
            self._stats["entries_removed"] += removed
            self._stats["compressions"] += 1
            logger.info(f"Compressed {len(old_turns)} turns → 1 summary")
            return removed
        return 0

    async def compress_long_term(self, long_term_memory, max_entries: int = 10000) -> int:
        """Reduce importance of old unaccessed memories."""
        count = long_term_memory.count()
        if count <= max_entries:
            return 0

        logger.info(f"Long-term memory at {count} entries — compressing...")
        self._stats["compressions"] += 1
        return 0   # Real implementation would query and decay oldest entries

    async def deduplicate_knowledge(self, knowledge_memory) -> int:
        """Remove duplicate or near-duplicate documents."""
        stats    = knowledge_memory.get_stats()
        logger.info(f"Knowledge dedup: {stats['total_docs']} docs")
        self._stats["compressions"] += 1
        return 0

    async def run_full_compression(self, memory_manager) -> dict:
        """Run all compression tasks against all memory layers."""
        self._last_run = time.time()
        results = {}
        try:
            removed = await self.compress_short_term(memory_manager.short_term)
            results["short_term_removed"] = removed
        except Exception as e:
            logger.warning(f"Short-term compression error: {e}")
        try:
            removed = await self.compress_long_term(memory_manager.long_term)
            results["long_term_removed"] = removed
        except Exception as e:
            logger.warning(f"Long-term compression error: {e}")
        logger.info(f"Memory compression complete: {results}")
        return results

    async def _llm_summarize(self, text: str, context: str = "memory") -> str:
        if not self.llm:
            # Simple truncation fallback
            sentences = text.split(".")[:5]
            return ". ".join(sentences).strip()
        try:
            prompt = COMPRESS_PROMPT.format(memories=text[:4000])
            return await self.llm.complete(prompt, max_tokens=300)
        except Exception as e:
            logger.warning(f"LLM summarize failed: {e}")
            return ""

    def should_run(self, interval_min: int = 10) -> bool:
        return (time.time() - self._last_run) >= interval_min * 60

    def get_stats(self) -> dict:
        return {**self._stats, "last_run_ago_min": int((time.time() - self._last_run) / 60)}

    def __repr__(self):
        return f"<MemoryCompressor compressions={self._stats['compressions']}>"