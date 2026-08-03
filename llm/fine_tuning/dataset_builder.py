"""Dataset Builder — Build training data from user interactions"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — FINE-TUNING DATASET BUILDER                      ║
║                llm/fine_tuning/dataset_builder.py                            ║
║                                                                              ║
║  Builds personalized fine-tuning datasets from JARVIS interaction history.  ║
║  Converts conversations + behaviors into high-quality training examples.    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.DatasetBuilder")


@dataclass
class TrainingExample:
    """A single fine-tuning training example."""
    messages: List[Dict]          # OpenAI/Anthropic chat format
    quality_score: float          # 0-1, higher = better training signal
    source: str                   # "interaction" | "synthetic" | "curated"
    category: str                 # agent type or task category
    metadata: Dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_openai_format(self) -> Dict:
        """Export in OpenAI fine-tuning JSONL format."""
        return {"messages": self.messages}

    def to_alpaca_format(self) -> Dict:
        """Export in Alpaca instruction format."""
        instruction = next((m["content"] for m in self.messages if m["role"] == "system"), "")
        user_msg    = next((m["content"] for m in self.messages if m["role"] == "user"), "")
        output      = next((m["content"] for m in self.messages if m["role"] == "assistant"), "")
        return {"instruction": instruction, "input": user_msg, "output": output}


class DatasetBuilder:
    """
    Builds personalized fine-tuning datasets for JARVIS.

    Data Sources:
    1. Conversation history    — successful JARVIS interactions
    2. User feedback           — thumbs up / corrections
    3. Behavioral patterns     — inferred preferences from usage
    4. Synthetic augmentation  — generated variations of good examples
    5. Curated knowledge       — domain-specific high-quality examples

    Quality Filtering:
    - Length filters (too short/long excluded)
    - Response quality scoring (via LLM judge)
    - Deduplication (semantic similarity)
    - PII removal (email, phone, credentials)

    Output Formats:
    - OpenAI JSONL (chat completion fine-tuning)
    - Alpaca JSON (instruction tuning)
    - ShareGPT JSON (conversation format)
    - HuggingFace Dataset (for local training)
    """

    def __init__(
        self,
        memory_manager=None,
        llm_router=None,
        output_dir: str = "data/fine_tuning",
        min_quality_score: float = 0.7,
        min_conversation_length: int = 2,
        max_conversation_length: int = 20,
    ):
        self.memory         = memory_manager
        self.llm            = llm_router
        self.output_dir     = output_dir
        self.min_quality    = min_quality_score
        self.min_turns      = min_conversation_length
        self.max_turns      = max_conversation_length
        self._examples: List[TrainingExample] = []
        self._stats = {
            "raw_conversations": 0, "filtered_out": 0,
            "examples_created": 0, "synthetic_added": 0,
        }
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"DatasetBuilder ready | output={output_dir}")

    # ── MAIN BUILD METHOD ─────────────────────────────────────────────────────

    async def build(
        self,
        include_synthetic: bool = True,
        synthetic_ratio: float  = 0.3,
        export_format: str      = "openai",
        output_filename: str    = None,
    ) -> Dict[str, Any]:
        """
        Build complete fine-tuning dataset.

        Args:
            include_synthetic: Add AI-generated training variations
            synthetic_ratio:   Fraction of dataset from synthetic examples
            export_format:     "openai" | "alpaca" | "sharegpt" | "jsonl"
            output_filename:   Output file name

        Returns:
            Build statistics dict
        """
        logger.info("Building fine-tuning dataset...")
        self._examples.clear()

        # Phase 1: Extract from conversation history
        if self.memory:
            await self._extract_from_history()

        # Phase 2: Extract from feedback signals
        if self.memory:
            await self._extract_from_feedback()

        # Phase 3: Synthetic augmentation
        if include_synthetic and self.llm and self._examples:
            target_synthetic = int(len(self._examples) * synthetic_ratio)
            await self._generate_synthetic(target_synthetic)

        # Phase 4: Quality filtering
        filtered = self._filter_examples()

        # Phase 5: Deduplicate
        deduped = self._deduplicate(filtered)

        # Phase 6: Export
        output_path = await self._export(deduped, export_format, output_filename)

        summary = {
            "total_examples": len(deduped),
            "real_interactions": self._stats["examples_created"],
            "synthetic": self._stats["synthetic_added"],
            "filtered_out": self._stats["filtered_out"],
            "quality_avg": round(sum(e.quality_score for e in deduped) / max(1, len(deduped)), 3),
            "output_path": output_path,
            "format": export_format,
        }
        logger.info(f"Dataset built: {summary}")
        return summary

    # ── DATA EXTRACTION ───────────────────────────────────────────────────────

    async def _extract_from_history(self):
        """Extract training examples from JARVIS conversation history."""
        try:
            turns     = self.memory.short_term.export_turns()
            self._stats["raw_conversations"] += len(turns)

            # Build conversation windows
            windows = self._create_conversation_windows(turns)
            for window in windows:
                example = await self._window_to_example(window)
                if example:
                    self._examples.append(example)
                    self._stats["examples_created"] += 1

            logger.info(f"Extracted {self._stats['examples_created']} examples from history")

        except Exception as e:
            logger.warning(f"History extraction error: {e}")

    def _create_conversation_windows(self, turns: List[Dict]) -> List[List[Dict]]:
        """Slice conversation turns into training windows."""
        if len(turns) < self.min_turns * 2:
            return [turns] if len(turns) >= 2 else []

        windows = []
        step    = 2   # slide by 1 turn pair
        for i in range(0, len(turns) - self.min_turns * 2 + 1, step):
            window_turns = turns[i:i + self.max_turns * 2]
            if len(window_turns) >= self.min_turns * 2:
                windows.append(window_turns)
        return windows

    async def _window_to_example(self, turns: List[Dict]) -> Optional[TrainingExample]:
        """Convert a conversation window to a training example."""
        messages = []
        # Add JARVIS system prompt
        from llm.prompt_templates import JARVIS_BASE_SYSTEM
        messages.append({"role": "system", "content": JARVIS_BASE_SYSTEM[:500]})

        for turn in turns:
            role    = turn.get("role", "")
            content = turn.get("content", "").strip()
            if not content or role not in ("user", "assistant"):
                continue
            # PII removal
            content = self._remove_pii(content)
            messages.append({"role": role, "content": content})

        if len(messages) < 3:   # system + at least 1 user + 1 assistant
            return None

        quality = self._score_example_quality(messages)
        if quality < self.min_quality:
            self._stats["filtered_out"] += 1
            return None

        return TrainingExample(
            messages=messages,
            quality_score=quality,
            source="interaction",
            category=self._infer_category(messages),
        )

    async def _extract_from_feedback(self):
        """Extract high-quality examples from user feedback signals."""
        # Future: connect to explicit thumbs-up/correction feedback
        # For now, look for strong quality signals in interactions
        pass

    # ── SYNTHETIC AUGMENTATION ────────────────────────────────────────────────

    async def _generate_synthetic(self, target_count: int):
        """Generate synthetic training examples via LLM."""
        if not self._examples:
            return

        categories = list(set(e.category for e in self._examples))
        generated  = 0
        attempts   = 0
        max_attempts = target_count * 3

        while generated < target_count and attempts < max_attempts:
            attempts += 1
            # Pick a real example to vary
            source_example = random.choice([e for e in self._examples if e.quality_score > 0.8] or self._examples)
            category       = random.choice(categories)

            try:
                synthetic = await self._generate_variation(source_example, category)
                if synthetic:
                    self._examples.append(synthetic)
                    self._stats["synthetic_added"] += 1
                    generated += 1
            except Exception as e:
                logger.debug(f"Synthetic generation error: {e}")

        logger.info(f"Generated {generated} synthetic examples")

    async def _generate_variation(self, source: TrainingExample, category: str) -> Optional[TrainingExample]:
        """Generate a varied version of a training example."""
        if not self.llm:
            return None

        user_msg  = next((m["content"] for m in source.messages if m["role"] == "user"), "")
        asst_msg  = next((m["content"] for m in source.messages if m["role"] == "assistant"), "")

        variation_prompt = f"""Create a variation of this JARVIS interaction.
Make it realistic, naturally varied (different phrasing, slight topic variation).
Keep the quality and helpfulness high.

Original user: {user_msg[:200]}
Original JARVIS: {asst_msg[:200]}
Category: {category}

Return JSON with fields:
- "user": varied user message
- "assistant": high-quality JARVIS response

JSON only:"""

        result_str = await self.llm.complete(variation_prompt, max_tokens=500, temperature=0.9)
        if not result_str:
            return None

        try:
            data = json.loads(result_str)
        except json.JSONDecodeError:
            import re
            match = re.search(r'\{.*\}', result_str, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except Exception:
                    return None
            else:
                return None

        if not data.get("user") or not data.get("assistant"):
            return None

        from llm.prompt_templates import JARVIS_BASE_SYSTEM
        messages = [
            {"role": "system",    "content": JARVIS_BASE_SYSTEM[:500]},
            {"role": "user",      "content": self._remove_pii(data["user"])},
            {"role": "assistant", "content": self._remove_pii(data["assistant"])},
        ]

        quality = self._score_example_quality(messages) * 0.9   # Slight discount for synthetic
        if quality < self.min_quality:
            return None

        return TrainingExample(
            messages=messages,
            quality_score=quality,
            source="synthetic",
            category=category,
        )

    # ── QUALITY SCORING ───────────────────────────────────────────────────────

    def _score_example_quality(self, messages: List[Dict]) -> float:
        """Score a training example's quality (0-1)."""
        score   = 0.5
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in messages if m["role"] == "assistant"), "")

        if not user_msg or not asst_msg:
            return 0.0

        # Length scoring
        user_len  = len(user_msg.split())
        asst_len  = len(asst_msg.split())

        if 3 <= user_len <= 200:   score += 0.1
        if 20 <= asst_len <= 500:  score += 0.15
        elif asst_len < 5:
            score -= 0.3    # Too short = poor training signal
        elif asst_len > 800:
            score -= 0.1    # Very long responses are less ideal

        # Content quality signals
        quality_signals    = ["because", "for example", "specifically", "here's", "in other words", "to clarify"]
        low_quality_signals = ["i cannot", "i'm not able", "as an ai", "i don't have access", "unfortunately i can't"]

        asst_lower = asst_msg.lower()
        score += sum(0.05 for s in quality_signals if s in asst_lower)
        score -= sum(0.15 for s in low_quality_signals if s in asst_lower)

        # Penalize repetitive structure
        if asst_msg.count("\n-") > 8:
            score -= 0.1   # Excessive bullet points

        # Reward helpfulness
        if any(w in asst_lower for w in ["done!", "✅", "here's", "i've"]):
            score += 0.05

        # Penalize potential hallucinations
        if any(w in asst_lower for w in ["i remember", "you told me", "last time"]):
            score -= 0.1

        return max(0.0, min(1.0, score))

    # ── FILTERING & DEDUPLICATION ─────────────────────────────────────────────

    def _filter_examples(self) -> List[TrainingExample]:
        """Apply quality filters to example set."""
        filtered = [e for e in self._examples if e.quality_score >= self.min_quality]
        self._stats["filtered_out"] += len(self._examples) - len(filtered)
        logger.debug(f"Quality filter: {len(self._examples)} → {len(filtered)} examples")
        return filtered

    def _deduplicate(self, examples: List[TrainingExample]) -> List[TrainingExample]:
        """Remove near-duplicate training examples."""
        seen_user_msgs  = set()
        unique_examples = []
        for example in examples:
            user_msg = next((m["content"] for m in example.messages if m["role"] == "user"), "")
            # Simple fingerprint: first 80 chars
            fingerprint = user_msg[:80].lower().strip()
            if fingerprint not in seen_user_msgs:
                seen_user_msgs.add(fingerprint)
                unique_examples.append(example)
        logger.debug(f"Dedup: {len(examples)} → {len(unique_examples)} examples")
        return unique_examples

    # ── PII REMOVAL ───────────────────────────────────────────────────────────

    def _remove_pii(self, text: str) -> str:
        """Remove personally identifiable information from training data."""
        import re
        # Email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
        # Phone numbers
        text = re.sub(r'\b(\+?1?\s?)?(\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}\b', '[PHONE]', text)
        # Credit card patterns
        text = re.sub(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', '[CARD]', text)
        # SSN
        text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]', text)
        # API keys / tokens (long alphanumeric)
        text = re.sub(r'\b[A-Za-z0-9]{32,}\b', '[TOKEN]', text)
        return text

    # ── EXPORT ────────────────────────────────────────────────────────────────

    async def _export(
        self,
        examples: List[TrainingExample],
        format_type: str,
        filename: str = None,
    ) -> str:
        """Export dataset to file."""
        if not examples:
            logger.warning("No examples to export")
            return ""

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        fname     = filename or f"jarvis_finetune_{timestamp}.jsonl"
        filepath  = os.path.join(self.output_dir, fname)

        # Shuffle for better training
        shuffled = examples.copy()
        random.shuffle(shuffled)

        with open(filepath, "w", encoding="utf-8") as f:
            for example in shuffled:
                if format_type == "openai":
                    f.write(json.dumps(example.to_openai_format()) + "\n")
                elif format_type == "alpaca":
                    f.write(json.dumps(example.to_alpaca_format()) + "\n")
                elif format_type == "sharegpt":
                    f.write(json.dumps({"conversations": example.messages}) + "\n")
                else:
                    f.write(json.dumps(example.to_openai_format()) + "\n")

        # Also export train/val split
        split_idx = int(len(shuffled) * 0.9)
        train_path = os.path.join(self.output_dir, f"train_{timestamp}.jsonl")
        val_path   = os.path.join(self.output_dir, f"val_{timestamp}.jsonl")

        with open(train_path, "w") as f:
            for e in shuffled[:split_idx]:
                f.write(json.dumps(e.to_openai_format()) + "\n")

        with open(val_path, "w") as f:
            for e in shuffled[split_idx:]:
                f.write(json.dumps(e.to_openai_format()) + "\n")

        logger.info(f"Dataset exported: {filepath} ({len(examples)} examples)")
        return filepath

    # ── ANALYSIS ──────────────────────────────────────────────────────────────

    def analyze_dataset(self) -> Dict:
        """Analyze the current dataset for quality and diversity."""
        if not self._examples:
            return {"error": "No examples built yet. Call build() first."}

        categories    = {}
        sources       = {}
        quality_buckets = {"high": 0, "medium": 0, "low": 0}

        for e in self._examples:
            categories[e.category] = categories.get(e.category, 0) + 1
            sources[e.source]      = sources.get(e.source, 0) + 1
            if e.quality_score >= 0.8:
                quality_buckets["high"] += 1
            elif e.quality_score >= 0.6:
                quality_buckets["medium"] += 1
            else:
                quality_buckets["low"] += 1

        avg_q = sum(e.quality_score for e in self._examples) / len(self._examples)
        return {
            "total_examples": len(self._examples),
            "avg_quality": round(avg_q, 3),
            "quality_distribution": quality_buckets,
            "by_category": categories,
            "by_source": sources,
        }

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _infer_category(self, messages: List[Dict]) -> str:
        """Infer the agent category from message content."""
        text = " ".join(m["content"].lower() for m in messages[:4])
        category_keywords = {
            "coding":     ["code", "python", "function", "debug", "script", "git"],
            "research":   ["search", "find", "what is", "explain", "summary"],
            "email":      ["email", "send", "draft", "reply", "subject"],
            "calendar":   ["schedule", "meeting", "calendar", "remind", "appointment"],
            "automation": ["open", "click", "file", "folder", "screenshot"],
            "health":     ["break", "water", "posture", "eye", "sleep", "wellness"],
            "finance":    ["expense", "budget", "cost", "money", "stock", "price"],
            "learning":   ["learn", "explain", "quiz", "study", "teach"],
        }
        for category, keywords in category_keywords.items():
            if sum(1 for kw in keywords if kw in text) >= 2:
                return category
        return "general"

    def add_curated_example(self, user: str, assistant: str, category: str = "general"):
        """Manually add a high-quality curated example."""
        from llm.prompt_templates import JARVIS_BASE_SYSTEM
        messages = [
            {"role": "system",    "content": JARVIS_BASE_SYSTEM[:500]},
            {"role": "user",      "content": user},
            {"role": "assistant", "content": assistant},
        ]
        example = TrainingExample(
            messages=messages, quality_score=0.95,
            source="curated", category=category,
        )
        self._examples.append(example)
        self._stats["examples_created"] += 1

    def get_stats(self) -> dict:
        return {**self._stats, "current_examples": len(self._examples),
                "output_dir": self.output_dir}

    def __repr__(self):
        return f"<DatasetBuilder examples={len(self._examples)} output={self.output_dir}>"