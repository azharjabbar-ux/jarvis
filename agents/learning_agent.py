"""Learning Agent — Adaptive tutoring, quizzes, flashcards"""
"""JARVIS — Learning Agent | agents/learning_agent.py
Personalized tutoring: explains topics, generates quizzes and flashcards,
and builds study plans. Uses the LLM when available, with static fallbacks.
"""
import logging
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.LearningAgent")


class LearningAgent(BaseAgent):
    name = "learning"
    description = "Adaptive tutoring — explanations, quizzes, flashcards, study plans"
    supported_actions = ["learn_topic", "quiz_me", "study_plan", "flashcards", "explain"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._topics_covered = []

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "learn_topic": self._teach,
            "explain":     self._teach,
            "quiz_me":     self._quiz,
            "study_plan":  self._study_plan,
            "flashcards":  self._flashcards,
        }
        handler = dispatch.get(action)
        if not handler:
            raise NotImplementedError(action)
        return await handler(payload)

    def _topic(self, payload: Dict) -> str:
        return (payload.get("topic")
                or payload.get("query")
                or payload.get("text")
                or "").strip()

    async def _teach(self, payload: Dict) -> Dict:
        topic = self._topic(payload)
        if not topic:
            return self.fail("What would you like to learn about?")
        self._topics_covered.append(topic)
        text = await self.llm_complete(
            prompt=f"Teach me about: {topic}. Explain clearly and concisely for a motivated beginner, "
                   f"with a simple analogy and one concrete example.",
            system="You are JARVIS, a patient, engaging tutor. Keep explanations tight and memorable.",
            max_tokens=700,
        )
        if not text:
            text = (f"Here's the short version of **{topic}**: I'd normally give you a full breakdown, "
                    f"but my language model isn't connected right now. Once it is, ask me again and I'll "
                    f"walk you through it with examples.")
        return self.ok(text=text, data={"topic": topic})

    async def _quiz(self, payload: Dict) -> Dict:
        topic = self._topic(payload) or (self._topics_covered[-1] if self._topics_covered else "")
        if not topic:
            return self.fail("What topic should I quiz you on?")
        text = await self.llm_complete(
            prompt=f"Create a 5-question quiz on '{topic}'. Mix multiple-choice and short-answer. "
                   f"Number the questions. Put an ANSWER KEY at the very end under a clear heading.",
            system="You are JARVIS, an encouraging quiz master. Make questions progressively harder.",
            max_tokens=800,
        )
        if not text:
            text = f"I'd love to quiz you on {topic}, but my language model isn't connected yet."
        return self.ok(text=text, data={"topic": topic})

    async def _flashcards(self, payload: Dict) -> Dict:
        topic = self._topic(payload) or (self._topics_covered[-1] if self._topics_covered else "")
        if not topic:
            return self.fail("What topic should I make flashcards for?")
        text = await self.llm_complete(
            prompt=f"Make 8 study flashcards for '{topic}' as 'Q: ... / A: ...' pairs, one per line.",
            system="You are JARVIS building concise, high-yield flashcards.",
            max_tokens=600,
        )
        if not text:
            text = f"I'll generate flashcards for {topic} once my language model is connected."
        return self.ok(text=text, data={"topic": topic})

    async def _study_plan(self, payload: Dict) -> Dict:
        topic = self._topic(payload)
        if not topic:
            return self.fail("What do you want to build a study plan for?")
        text = await self.llm_complete(
            prompt=f"Build a practical 7-day study plan to learn '{topic}'. Give each day a focus, "
                   f"a short task list, and a milestone. Keep it realistic (~1 hour/day).",
            system="You are JARVIS, a study coach. Be specific and motivating.",
            max_tokens=800,
        )
        if not text:
            text = (f"A 7-day plan for {topic}: I'll draft a full day-by-day schedule once my language "
                    f"model is connected. In the meantime: start with fundamentals, practice daily, "
                    f"and review what you learned the day before.")
        return self.ok(text=text, data={"topic": topic})
