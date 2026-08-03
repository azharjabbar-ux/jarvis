"""Flashcard Engine — Spaced repetition (SM-2 algorithm)"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — FLASHCARD ENGINE                                 ║
║                learning/flashcard_engine.py                                  ║
║                                                                              ║
║  Spaced repetition flashcard system using SM-2 algorithm. Auto-generate     ║
║  cards from any content, track retention, and schedule optimal reviews.     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.FlashcardEngine")


@dataclass
class Flashcard:
    """A single flashcard with SM-2 scheduling metadata."""
    card_id: str
    front: str                  # Question / term
    back: str                   # Answer / definition
    deck: str
    topic: str = ""
    tags: List[str] = field(default_factory=list)
    difficulty: int = 1         # user-set: 1 easy, 3 hard
    # SM-2 algorithm fields
    ease_factor: float = 2.5    # starts at 2.5, modified by performance
    interval_days: float = 1.0  # days until next review
    repetitions: int = 0        # consecutive correct answers
    due_date: float = field(default_factory=time.time)   # Unix timestamp
    last_reviewed: Optional[float] = None
    total_reviews: int = 0
    correct_reviews: int = 0
    created_at: float = field(default_factory=time.time)
    # Rich content
    image_path: str = ""
    audio_path: str = ""
    code: str = ""
    hint: str = ""
    source: str = ""            # where this card came from

    @property
    def is_due(self) -> bool:
        return time.time() >= self.due_date

    @property
    def retention_rate(self) -> float:
        return self.correct_reviews / max(1, self.total_reviews)

    @property
    def days_until_due(self) -> float:
        return max(0, (self.due_date - time.time()) / 86400)

    def to_dict(self) -> dict:
        return {
            "id": self.card_id, "front": self.front, "back": self.back,
            "deck": self.deck, "topic": self.topic, "tags": self.tags,
            "ease": round(self.ease_factor, 2), "interval": round(self.interval_days, 1),
            "repetitions": self.repetitions, "is_due": self.is_due,
            "due_in_days": round(self.days_until_due, 1),
            "retention": round(self.retention_rate, 2),
            "total_reviews": self.total_reviews,
        }


class FlashcardEngine:
    """
    Spaced repetition flashcard system using the SM-2 algorithm.

    SM-2 Algorithm:
    - Rate each card 0-5 (Again=0, Hard=1, Good=2, Easy=4, Perfect=5)
    - Interval grows exponentially based on ease factor
    - Ease factor adjusts based on performance
    - New interval = old_interval × ease_factor (if grade ≥ 3)
    - Cards rated < 3 restart (interval = 1 day)

    Features:
    - Auto-generate cards from text, code, or conversations
    - Multiple decks with separate review queues
    - Rich cards (code, images, audio)
    - Progress stats and retention curves
    - Export/import in Anki format
    - Daily review session management
    - LLM-generated hints on demand
    """

    SM2_GRADES = {
        "again": 0, "hard": 1, "good": 2, "easy": 4, "perfect": 5
    }

    def __init__(self, llm_router=None, memory_manager=None, data_dir: str = "data"):
        self.llm    = llm_router
        self.memory = memory_manager
        self._cards: Dict[str, Flashcard] = {}
        self._decks: Dict[str, List[str]] = {}   # deck → [card_ids]
        self._file  = os.path.join(data_dir, "learning", "flashcards.json")
        self._review_log: List[Dict] = []
        self._stats = {"cards_created": 0, "reviews": 0, "decks_created": 0,
                       "total_correct": 0, "streak_days": 0}
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load()

    # ── CARD CREATION ─────────────────────────────────────────────────────────

    def add_card(self, front: str, back: str, deck: str, topic: str = "",
                  tags: List[str] = None, hint: str = "", code: str = "",
                  source: str = "") -> Flashcard:
        """Add a single flashcard."""
        card = Flashcard(
            card_id=str(uuid.uuid4())[:12],
            front=front, back=back, deck=deck, topic=topic,
            tags=tags or [], hint=hint, code=code, source=source,
        )
        self._cards[card.card_id] = card
        if deck not in self._decks:
            self._decks[deck] = []
            self._stats["decks_created"] += 1
        self._decks[deck].append(card.card_id)
        self._stats["cards_created"] += 1
        self._save()
        return card

    def add_cards_bulk(self, cards: List[Tuple[str, str]], deck: str,
                        topic: str = "") -> List[Flashcard]:
        """Add multiple (front, back) pairs to a deck."""
        created = [self.add_card(front, back, deck, topic) for front, back in cards]
        return created

    async def generate_from_text(
        self, content: str, deck: str, topic: str = "",
        count: int = 15, card_types: str = "mixed"
    ) -> List[Flashcard]:
        """
        Auto-generate flashcards from any text content.

        card_types: "definition" | "qna" | "code" | "mixed"
        """
        if not self.llm:
            return []

        type_instruction = {
            "definition": "Focus on term definitions and key concepts",
            "qna":        "Create question-answer pairs from the content",
            "code":       "Focus on syntax, functions, and code patterns",
            "mixed":      "Mix definitions, questions, and practical applications",
        }.get(card_types, "")

        prompt = f"""Generate {count} high-quality flashcards from this content.
Topic: {topic or 'General'}
{type_instruction}

Content:
{content[:4000]}

Return ONLY a JSON array (no markdown):
[
  {{
    "front": "question or term (concise)",
    "back": "answer or definition (clear, brief)",
    "hint": "optional hint for hard cards",
    "tags": ["tag1"]
  }}
]

Rules:
- Front should be a focused question or key term
- Back should be the minimal correct answer (not an essay)
- Mix difficulty levels
- Avoid redundant cards"""

        result = await self.llm.complete(prompt, max_tokens=2000, temperature=0.6)
        cards_created = []

        try:
            match = re.search(r'\[[\s\S]*\]', result) if (re := __import__("re")) else None
            raw   = json.loads(match.group() if match else result)
            for item in raw:
                if item.get("front") and item.get("back"):
                    card = self.add_card(
                        front=item["front"], back=item["back"],
                        deck=deck, topic=topic,
                        hint=item.get("hint", ""),
                        tags=item.get("tags", []),
                        source="auto_generated",
                    )
                    cards_created.append(card)
        except Exception as e:
            logger.warning(f"Card generation parse error: {e}")

        logger.info(f"Generated {len(cards_created)} cards for deck: {deck}")
        return cards_created

    async def generate_from_topic(self, topic: str, deck: str,
                                   count: int = 20, level: str = "intermediate") -> List[Flashcard]:
        """Generate flashcards for a topic from JARVIS knowledge."""
        if not self.llm:
            return []
        prompt = f"Create {count} {level}-level flashcards for the topic: {topic}"
        return await self.generate_from_text(prompt, deck, topic, count)

    # ── SM-2 REVIEW ───────────────────────────────────────────────────────────

    def review_card(self, card_id: str, grade: int) -> Dict:
        """
        Review a card with a performance grade.

        Args:
            card_id: Card to review
            grade: 0=Again, 1=Hard, 2=Good, 3=Easy, 4=Perfect (0-4)
                   Also accepts strings: "again", "hard", "good", "easy", "perfect"

        Returns:
            {card, next_review, message}
        """
        if isinstance(grade, str):
            grade = self.SM2_GRADES.get(grade.lower(), 2)

        card = self._cards.get(card_id)
        if not card:
            return {"error": f"Card not found: {card_id}"}

        # SM-2 algorithm
        card.total_reviews  += 1
        card.last_reviewed   = time.time()
        self._stats["reviews"] += 1

        if grade >= 3:   # Correct
            card.correct_reviews += 1
            self._stats["total_correct"] += 1
            if card.repetitions == 0:
                card.interval_days = 1.0
            elif card.repetitions == 1:
                card.interval_days = 6.0
            else:
                card.interval_days *= card.ease_factor
            card.repetitions += 1
        else:            # Incorrect — reset
            card.repetitions   = 0
            card.interval_days = 1.0

        # Update ease factor: EF' = EF + (0.1 - (5-grade) * (0.08 + (5-grade) * 0.02))
        delta              = 0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)
        card.ease_factor   = max(1.3, card.ease_factor + delta)

        # Schedule next review
        card.due_date = time.time() + card.interval_days * 86400

        # Log review
        self._review_log.append({
            "card_id": card_id, "grade": grade, "ts": time.time(),
            "interval": card.interval_days, "ease": card.ease_factor,
        })
        if len(self._review_log) > 5000:
            self._review_log = self._review_log[-4000:]

        self._save()

        next_review_str = f"in {card.interval_days:.0f} day(s)" if card.interval_days >= 1 else "tomorrow"
        grade_label = {0: "Again 🔴", 1: "Hard 🟠", 2: "Good 🟡", 3: "Easy 🟢", 4: "Perfect ⭐"}.get(grade, "")

        return {
            "card": card.to_dict(),
            "grade": grade_label,
            "interval_days": round(card.interval_days, 1),
            "next_review": next_review_str,
            "ease_factor": round(card.ease_factor, 2),
        }

    # ── REVIEW SESSION ────────────────────────────────────────────────────────

    def get_due_cards(self, deck: str = None, limit: int = 30) -> List[Flashcard]:
        """Get all cards due for review, optionally filtered by deck."""
        if deck:
            card_ids = self._decks.get(deck, [])
            cards    = [self._cards[cid] for cid in card_ids if cid in self._cards]
        else:
            cards    = list(self._cards.values())

        due = [c for c in cards if c.is_due]
        # Sort: lowest retention first, then by overdue-ness
        due.sort(key=lambda c: (c.retention_rate, -c.due_date))
        return due[:limit]

    def get_daily_review_count(self) -> Dict:
        """How many cards are due today."""
        now  = time.time()
        eod  = now + (24 - datetime.now().hour) * 3600
        due  = sum(1 for c in self._cards.values() if c.due_date <= now)
        coming = sum(1 for c in self._cards.values() if now < c.due_date <= eod)
        return {"due_now": due, "due_today": due + coming, "total_cards": len(self._cards)}

    def get_deck_progress(self, deck: str) -> Dict:
        card_ids = self._decks.get(deck, [])
        cards    = [self._cards[cid] for cid in card_ids if cid in self._cards]
        if not cards:
            return {"deck": deck, "cards": 0}
        learned  = sum(1 for c in cards if c.repetitions >= 2)
        mastered = sum(1 for c in cards if c.interval_days >= 21)
        avg_ret  = sum(c.retention_rate for c in cards) / len(cards)
        return {
            "deck": deck, "total_cards": len(cards),
            "learned": learned, "mastered": mastered,
            "due_now": sum(1 for c in cards if c.is_due),
            "avg_retention": round(avg_ret, 2),
        }

    # ── ANKI EXPORT ───────────────────────────────────────────────────────────

    def export_anki(self, deck: str, output_path: str) -> str:
        """Export deck in Anki-compatible tab-separated format."""
        card_ids = self._decks.get(deck, [])
        cards    = [self._cards[cid] for cid in card_ids if cid in self._cards]
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("#separator:tab\n#html:false\n")
            for card in cards:
                front = card.front.replace("\t", " ")
                back  = card.back.replace("\t", " ")
                tags  = " ".join(card.tags)
                f.write(f"{front}\t{back}\t{tags}\n")
        logger.info(f"Exported {len(cards)} cards to {output_path}")
        return output_path

    def import_anki(self, filepath: str, deck: str) -> int:
        """Import cards from Anki tab-separated file."""
        count = 0
        try:
            with open(filepath, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("#") or not line.strip():
                        continue
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        self.add_card(parts[0], parts[1], deck,
                                      tags=parts[2].split() if len(parts) > 2 else [])
                        count += 1
        except Exception as e:
            logger.error(f"Anki import error: {e}")
        return count

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "cards": {k: v.to_dict() for k, v in self._cards.items()},
                "decks": self._decks,
                "stats": self._stats,
            }
            # Also save full card data needed for loading
            full_cards = {}
            for cid, card in self._cards.items():
                full_cards[cid] = {
                    **card.to_dict(),
                    "ease": card.ease_factor, "interval": card.interval_days,
                    "repetitions": card.repetitions, "due_date": card.due_date,
                    "correct_reviews": card.correct_reviews, "created_at": card.created_at,
                    "hint": card.hint, "code": card.code, "source": card.source,
                }
            data["cards"] = full_cards
            with open(self._file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Flashcard save error: {e}")

    def _load(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            for cid, cd in data.get("cards", {}).items():
                card = Flashcard(
                    card_id=cd.get("id", cid),
                    front=cd.get("front", ""),
                    back=cd.get("back", ""),
                    deck=cd.get("deck", ""),
                    topic=cd.get("topic", ""),
                    tags=cd.get("tags", []),
                    ease_factor=float(cd.get("ease", 2.5)),
                    interval_days=float(cd.get("interval", 1.0)),
                    repetitions=int(cd.get("repetitions", 0)),
                    due_date=float(cd.get("due_date", time.time())),
                    total_reviews=int(cd.get("total_reviews", 0)),
                    correct_reviews=int(cd.get("correct_reviews", 0)),
                    hint=cd.get("hint", ""),
                    code=cd.get("code", ""),
                    source=cd.get("source", ""),
                )
                self._cards[cid] = card
            self._decks = data.get("decks", {})
            self._stats.update(data.get("stats", {}))
            logger.info(f"Loaded {len(self._cards)} flashcards across {len(self._decks)} decks")
        except Exception as e:
            logger.warning(f"Flashcard load error: {e}")

    def list_decks(self) -> List[Dict]:
        return [self.get_deck_progress(d) for d in self._decks]

    def get_stats(self) -> dict:
        return {**self._stats, "total_cards": len(self._cards), "total_decks": len(self._decks)}

    def __repr__(self):
        return f"<FlashcardEngine cards={len(self._cards)} decks={len(self._decks)}>"