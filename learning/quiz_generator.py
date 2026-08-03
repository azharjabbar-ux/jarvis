"""Quiz Generator — Generate personalized quizzes"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — QUIZ GENERATOR                                   ║
║                learning/quiz_generator.py                                    ║
║                                                                              ║
║  Generates adaptive quizzes from any topic. Tracks performance, adjusts     ║
║  difficulty, provides explanations, and builds personalized question banks. ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.QuizGenerator")


@dataclass
class Question:
    question_id: str
    text: str
    question_type: str           # mcq | true_false | short | fill_blank | code
    difficulty: int              # 1-5
    topic: str
    domain: str
    correct_answer: str
    options: List[str] = field(default_factory=list)   # for MCQ
    explanation: str = ""
    hints: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    times_asked: int = 0
    times_correct: int = 0
    created_at: float = field(default_factory=time.time)

    @property
    def accuracy_rate(self) -> float:
        return self.times_correct / max(1, self.times_asked)

    def to_dict(self) -> dict:
        return {
            "id": self.question_id, "text": self.text,
            "type": self.question_type, "difficulty": self.difficulty,
            "topic": self.topic, "domain": self.domain,
            "options": self.options, "correct": self.correct_answer,
            "explanation": self.explanation, "hints": self.hints,
            "accuracy": round(self.accuracy_rate, 2), "times_asked": self.times_asked,
        }


@dataclass
class QuizSession:
    session_id: str
    topic: str
    domain: str
    questions: List[Question] = field(default_factory=list)
    answers: List[Dict] = field(default_factory=list)
    current_index: int = 0
    score: int = 0
    started_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    difficulty_target: int = 3
    adaptive: bool = True

    @property
    def total_questions(self) -> int:
        return len(self.questions)

    @property
    def is_complete(self) -> bool:
        return self.current_index >= self.total_questions

    @property
    def accuracy_pct(self) -> float:
        if not self.answers:
            return 0.0
        correct = sum(1 for a in self.answers if a.get("correct", False))
        return round(correct / len(self.answers) * 100, 1)

    def summary(self) -> Dict:
        return {
            "session_id": self.session_id, "topic": self.topic,
            "score": self.score, "total": self.total_questions,
            "accuracy_pct": self.accuracy_pct,
            "duration_sec": round((self.completed_at or time.time()) - self.started_at),
        }


class QuizGenerator:
    """
    Adaptive quiz generation and management system.

    Features:
    - LLM-powered question generation for any topic
    - 5 question types: MCQ, T/F, short answer, fill-in-blank, code
    - Adaptive difficulty (adjusts based on performance)
    - Persistent question bank with performance tracking
    - Spaced repetition: prioritize weak areas
    - Detailed explanations and hints
    - Score and performance analytics
    - Import from text / PDF content
    """

    def __init__(self, llm_router=None, memory_manager=None, data_dir: str = "data"):
        self.llm    = llm_router
        self.memory = memory_manager
        self._question_bank: Dict[str, Question] = {}
        self._sessions: Dict[str, QuizSession]   = {}
        self._file  = os.path.join(data_dir, "learning", "question_bank.json")
        self._stats = {"quizzes_taken": 0, "questions_answered": 0,
                       "questions_generated": 0, "correct_answers": 0}
        os.makedirs(os.path.dirname(self._file), exist_ok=True)
        self._load_bank()

    # ── QUIZ CREATION ─────────────────────────────────────────────────────────

    async def create_quiz(
        self,
        topic: str,
        domain: str = "general",
        question_count: int = 10,
        difficulty: int = 3,
        question_types: List[str] = None,
        adaptive: bool = True,
        content: str = "",
    ) -> QuizSession:
        """
        Create a new quiz session.

        Args:
            topic:          Subject to quiz on
            domain:         Domain (python, ml, web, etc.)
            question_count: Number of questions
            difficulty:     Target difficulty 1-5
            question_types: ["mcq", "true_false", "short", "fill_blank", "code"]
            adaptive:       Adjust difficulty based on performance
            content:        Source text to generate questions from

        Returns:
            QuizSession ready to use
        """
        question_types = question_types or ["mcq", "true_false", "short"]

        # Try to pull from existing bank first
        bank_questions = self._get_from_bank(topic, domain, difficulty, question_count // 2)

        # Generate new questions for the remainder
        needed       = question_count - len(bank_questions)
        new_questions = []
        if needed > 0 and self.llm:
            new_questions = await self._generate_questions(
                topic, domain, needed, difficulty, question_types, content
            )
            # Add to bank
            for q in new_questions:
                self._question_bank[q.question_id] = q
            self._stats["questions_generated"] += len(new_questions)
            self._save_bank()

        all_questions = bank_questions + new_questions
        if not all_questions:
            logger.warning(f"No questions available for topic: {topic}")

        session = QuizSession(
            session_id=str(uuid.uuid4())[:8],
            topic=topic, domain=domain,
            questions=all_questions[:question_count],
            difficulty_target=difficulty, adaptive=adaptive,
        )
        self._sessions[session.session_id] = session
        self._stats["quizzes_taken"] += 1
        logger.info(f"Quiz created: {topic} ({len(session.questions)} questions, difficulty={difficulty})")
        return session

    # ── QUESTION GENERATION ───────────────────────────────────────────────────

    async def _generate_questions(
        self, topic: str, domain: str, count: int,
        difficulty: int, types: List[str], content: str = ""
    ) -> List[Question]:
        """Generate questions using LLM."""
        content_section = f"\n\nBase questions on this content:\n{content[:3000]}" if content else ""
        difficulty_desc = {1: "very basic", 2: "beginner", 3: "intermediate",
                           4: "advanced", 5: "expert"}[difficulty]
        types_str       = ", ".join(types)

        prompt = f"""Generate {count} quiz questions about {topic} ({domain}).
Difficulty: {difficulty_desc} (level {difficulty}/5)
Question types to include: {types_str}
{content_section}

Return ONLY valid JSON array (no markdown):
[
  {{
    "text": "question text",
    "type": "mcq|true_false|short|fill_blank|code",
    "difficulty": {difficulty},
    "correct": "correct answer",
    "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
    "explanation": "why this is correct",
    "hints": ["hint 1", "hint 2"],
    "topic": "{topic}",
    "tags": ["tag1", "tag2"]
  }}
]

Rules:
- MCQ: 4 options, label A) B) C) D), correct = "A) ..."
- True/False: options = ["True", "False"]  
- Short: no options needed, correct = expected answer
- Fill blank: use ___ in question, correct = the word
- Code: Python/JS question with code snippet
- Explanations must be educational and clear
- All {count} questions must be unique"""

        result = await self.llm.complete(prompt, max_tokens=2000, temperature=0.7)

        questions = []
        try:
            # Extract JSON array
            match = re.search(r'\[[\s\S]*\]', result)
            if not match:
                logger.warning("No JSON array found in quiz generation response")
                return []
            raw_list = json.loads(match.group())
            for item in raw_list:
                q = Question(
                    question_id=str(uuid.uuid4())[:12],
                    text=item.get("text", ""),
                    question_type=item.get("type", "mcq"),
                    difficulty=int(item.get("difficulty", difficulty)),
                    topic=item.get("topic", topic),
                    domain=domain,
                    correct_answer=item.get("correct", ""),
                    options=item.get("options", []),
                    explanation=item.get("explanation", ""),
                    hints=item.get("hints", []),
                    tags=item.get("tags", []),
                )
                if q.text and q.correct_answer:
                    questions.append(q)
        except Exception as e:
            logger.warning(f"Question parse error: {e}")

        return questions

    # ── QUIZ ANSWERING ────────────────────────────────────────────────────────

    async def answer_question(
        self,
        session_id: str,
        answer: str,
        time_taken_sec: float = 0.0,
    ) -> Dict:
        """
        Submit an answer to the current question.

        Returns:
            {correct, score, explanation, next_question or None}
        """
        session = self._sessions.get(session_id)
        if not session or session.is_complete:
            return {"error": "Session not found or already complete"}

        current_q = session.questions[session.current_index]
        is_correct = self._check_answer(answer, current_q)

        # Update stats
        current_q.times_asked += 1
        if is_correct:
            current_q.times_correct += 1
            session.score += self._compute_points(current_q.difficulty, time_taken_sec)
        self._stats["questions_answered"] += 1
        if is_correct:
            self._stats["correct_answers"] += 1

        # Record answer
        session.answers.append({
            "question_id": current_q.question_id,
            "question_text": current_q.text,
            "user_answer": answer,
            "correct_answer": current_q.correct_answer,
            "correct": is_correct,
            "time_sec": time_taken_sec,
            "difficulty": current_q.difficulty,
        })

        # Adaptive difficulty
        if session.adaptive and len(session.answers) >= 3:
            recent_acc = sum(1 for a in session.answers[-3:] if a["correct"]) / 3
            if recent_acc >= 0.9 and session.difficulty_target < 5:
                session.difficulty_target = min(5, session.difficulty_target + 1)
            elif recent_acc <= 0.4 and session.difficulty_target > 1:
                session.difficulty_target = max(1, session.difficulty_target - 1)

        session.current_index += 1

        result = {
            "correct": is_correct,
            "score": session.score,
            "explanation": current_q.explanation,
            "correct_answer": current_q.correct_answer,
            "is_complete": session.is_complete,
            "progress": f"{session.current_index}/{session.total_questions}",
        }

        if session.is_complete:
            session.completed_at = time.time()
            result["summary"] = session.summary()
            result["weak_areas"] = self._identify_weak_areas(session)
            self._save_bank()
        else:
            result["next_question"] = session.questions[session.current_index].to_dict()

        return result

    def _check_answer(self, user_answer: str, question: Question) -> bool:
        """Check if user answer is correct."""
        user  = user_answer.lower().strip()
        correct = question.correct_answer.lower().strip()

        if question.question_type == "mcq":
            # Check option letter or full option text
            return user == correct or user.startswith(correct[0]) or correct in user
        elif question.question_type == "true_false":
            return user.startswith(correct[0])   # t/f match
        elif question.question_type in ("short", "fill_blank"):
            # Fuzzy matching: check if key words match
            correct_words = set(correct.split())
            user_words    = set(user.split())
            overlap       = len(correct_words & user_words)
            return overlap >= max(1, len(correct_words) * 0.6)
        else:
            return user == correct

    def _compute_points(self, difficulty: int, time_sec: float) -> int:
        """Score question: base points × difficulty, bonus for speed."""
        base  = difficulty * 10
        bonus = max(0, 10 - int(time_sec))   # speed bonus (up to 10 extra)
        return base + bonus

    def _identify_weak_areas(self, session: QuizSession) -> List[str]:
        """Identify topics where user struggled."""
        topic_acc: Dict[str, List[bool]] = {}
        for answer in session.answers:
            topic = answer.get("question_text", "")[:30]
            topic_acc.setdefault(topic, []).append(answer["correct"])
        return [t for t, results in topic_acc.items()
                if sum(results) / len(results) < 0.5]

    # ── QUESTION BANK ─────────────────────────────────────────────────────────

    def _get_from_bank(self, topic: str, domain: str,
                        difficulty: int, limit: int) -> List[Question]:
        """Get relevant questions from existing bank."""
        matching = [
            q for q in self._question_bank.values()
            if (topic.lower() in q.topic.lower() or q.domain == domain)
            and abs(q.difficulty - difficulty) <= 1
        ]
        # Prioritize questions with low accuracy (need more practice)
        matching.sort(key=lambda q: q.accuracy_rate)
        return matching[:limit]

    def get_session(self, session_id: str) -> Optional[QuizSession]:
        return self._sessions.get(session_id)

    def get_current_question(self, session_id: str) -> Optional[Dict]:
        session = self._sessions.get(session_id)
        if session and not session.is_complete:
            return session.questions[session.current_index].to_dict()
        return None

    def get_hint(self, session_id: str) -> Optional[str]:
        """Get a hint for the current question."""
        session = self._sessions.get(session_id)
        if not session:
            return None
        current = session.questions[session.current_index]
        return current.hints[0] if current.hints else f"Think about {current.tags[0] if current.tags else current.topic}..."

    def get_bank_stats(self) -> Dict:
        by_type = {}
        by_diff = {}
        for q in self._question_bank.values():
            by_type[q.question_type] = by_type.get(q.question_type, 0) + 1
            by_diff[q.difficulty]    = by_diff.get(q.difficulty, 0) + 1
        return {"total_questions": len(self._question_bank),
                "by_type": by_type, "by_difficulty": by_diff}

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_bank(self):
        try:
            data = {k: v.to_dict() for k, v in self._question_bank.items()}
            with open(self._file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Bank save error: {e}")

    def _load_bank(self):
        if not os.path.exists(self._file):
            return
        try:
            with open(self._file) as f:
                data = json.load(f)
            for qid, qd in data.items():
                q = Question(
                    question_id=qd.get("id", qid),
                    text=qd.get("text", ""),
                    question_type=qd.get("type", "mcq"),
                    difficulty=qd.get("difficulty", 3),
                    topic=qd.get("topic", ""),
                    domain=qd.get("domain", ""),
                    correct_answer=qd.get("correct", ""),
                    options=qd.get("options", []),
                    explanation=qd.get("explanation", ""),
                    hints=qd.get("hints", []),
                    times_asked=qd.get("times_asked", 0),
                    times_correct=int(qd.get("accuracy", 0) * qd.get("times_asked", 1)),
                )
                self._question_bank[q.question_id] = q
            logger.info(f"Loaded {len(self._question_bank)} questions from bank")
        except Exception as e:
            logger.warning(f"Bank load error: {e}")

    def get_stats(self) -> dict:
        return {**self._stats, "bank_size": len(self._question_bank),
                "active_sessions": len(self._sessions)}

    def __repr__(self):
        return f"<QuizGenerator bank={len(self._question_bank)} sessions={len(self._sessions)}>"