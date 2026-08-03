"""Intent Detector — Classifies user input into structured intents"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — INTENT DETECTOR                                  ║
║                core/intent_detector.py                                       ║
║                                                                              ║
║  Classifies user input into structured intents with agent routing,           ║
║  entity extraction, confidence scoring, and context awareness.               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import re
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.IntentDetector")


# ══════════════════════════════════════════════════════════════════════════════
#  INTENT REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

# Maps intent_name → (agent, keywords/patterns, priority)
INTENT_REGISTRY = {
    # ── CODING ────────────────────────────────────────────────────────────────
    "code_write":        ("coding",     ["write", "create", "build", "generate", "code", "script", "function", "class"], 2),
    "code_debug":        ("coding",     ["debug", "fix", "error", "bug", "traceback", "exception", "broken"], 2),
    "code_explain":      ("coding",     ["explain", "what does", "how does", "understand", "walk me through"], 3),
    "code_review":       ("coding",     ["review", "check", "improve", "refactor", "optimize", "clean"], 3),
    "code_test":         ("coding",     ["test", "unit test", "pytest", "coverage", "tdd"], 3),
    "code_github":       ("coding",     ["github", "git", "commit", "push", "pull request", "branch", "merge"], 3),

    # ── AUTOMATION ────────────────────────────────────────────────────────────
    "pc_open_app":       ("automation", ["open", "launch", "start", "run"], 2),
    "pc_close_app":      ("automation", ["close", "quit", "kill", "exit", "terminate"], 2),
    "pc_screenshot":     ("automation", ["screenshot", "capture screen", "screen capture", "snap"], 2),
    "pc_volume":         ("automation", ["volume", "louder", "quieter", "mute", "unmute", "sound"], 2),
    "pc_brightness":     ("automation", ["brightness", "dim", "bright", "screen brightness"], 2),
    "file_create":       ("automation", ["create file", "new file", "make a file", "new document"], 2),
    "file_delete":       ("automation", ["delete", "remove", "trash", "get rid of"], 2),
    "file_move":         ("automation", ["move", "copy", "rename", "transfer"], 2),
    "file_search":       ("automation", ["find file", "search file", "locate", "where is"], 2),
    "system_shutdown":   ("automation", ["shutdown", "turn off", "power off", "sleep", "hibernate"], 1),
    "system_restart":    ("automation", ["restart", "reboot", "reset"], 1),
    "clipboard_paste":   ("automation", ["paste", "clipboard", "copy that"], 3),
    "macro_record":      ("automation", ["record macro", "record actions", "automate this"], 3),
    "terminal_run":      ("automation", ["run command", "terminal", "cmd", "bash", "shell", "execute"], 2),

    # ── EMAIL ─────────────────────────────────────────────────────────────────
    "email_read":        ("email",      ["read email", "check email", "any emails", "inbox", "messages"], 2),
    "email_send":        ("email",      ["send email", "email to", "write email", "compose"], 2),
    "email_reply":       ("email",      ["reply", "respond to email", "answer email"], 2),
    "email_delete":      ("email",      ["delete email", "archive", "clean inbox"], 3),
    "email_schedule":    ("email",      ["schedule email", "send later", "delay email"], 3),

    # ── CALENDAR ──────────────────────────────────────────────────────────────
    "calendar_view":     ("calendar",   ["what's on my calendar", "schedule", "agenda", "appointments", "meetings today"], 2),
    "calendar_add":      ("calendar",   ["schedule", "add event", "create meeting", "book", "appointment"], 2),
    "calendar_remind":   ("calendar",   ["remind me", "set reminder", "don't let me forget", "alert me"], 2),
    "calendar_cancel":   ("calendar",   ["cancel meeting", "delete event", "remove appointment"], 2),
    "plan_session":      ("calendar",   ["plan my day", "plan study", "plan work", "organize my time"], 3),

    # ── RESEARCH ──────────────────────────────────────────────────────────────
    "research_topic":    ("research",   ["research", "find info", "look up", "what is", "tell me about", "explain"], 3),
    "summarize_doc":     ("research",   ["summarize", "summary", "tldr", "key points", "main ideas"], 3),
    "find_news":         ("research",   ["news", "latest", "current events", "what happened", "today's news"], 2),
    "fact_check":        ("research",   ["is it true", "fact check", "verify", "is that correct"], 2),
    "search_web":        ("research",   ["search", "google", "look online", "find on web"], 2),

    # ── HEALTH ────────────────────────────────────────────────────────────────
    "health_check":      ("health",     ["how am i doing", "wellness", "health status", "my health"], 4),
    "take_break":        ("health",     ["take a break", "break time", "rest", "pause work"], 2),
    "water_reminder":    ("health",     ["water", "hydration", "drink water"], 3),
    "posture_check":     ("health",     ["posture", "sit up", "back pain"], 3),

    # ── FINANCE ───────────────────────────────────────────────────────────────
    "finance_track":     ("finance",    ["track expense", "spent", "bought", "cost me", "paid for"], 2),
    "finance_budget":    ("finance",    ["budget", "spending limit", "am i over", "how much left"], 2),
    "finance_report":    ("finance",    ["finance report", "spending summary", "monthly expenses"], 3),
    "finance_stock":     ("finance",    ["stock price", "shares", "market", "portfolio"], 2),

    # ── LEARNING ──────────────────────────────────────────────────────────────
    "learn_topic":       ("learning",   ["teach me", "learn", "how do i", "tutorial", "explain how"], 3),
    "quiz_me":           ("learning",   ["quiz me", "test me", "question me", "flashcard"], 2),
    "study_plan":        ("learning",   ["study plan", "learning path", "what should i learn"], 3),

    # ── CREATIVE ──────────────────────────────────────────────────────────────
    "generate_image":    ("creative",   ["generate image", "create image", "draw", "picture of", "visualize"], 2),
    "write_content":     ("creative",   ["write a blog", "write a story", "write a poem", "draft", "compose"], 3),
    "diagram":           ("creative",   ["diagram", "flowchart", "chart", "visualize architecture"], 3),
    "summarize_video":   ("creative",   ["summarize video", "youtube summary", "video summary"], 2),

    # ── SOCIAL ────────────────────────────────────────────────────────────────
    "social_post":       ("social",     ["post on twitter", "tweet", "linkedin post", "social media post"], 3),
    "social_message":    ("social",     ["send message", "whatsapp", "telegram", "dm", "direct message"], 2),

    # ── SMART HOME ────────────────────────────────────────────────────────────
    "home_lights":       ("device",     ["lights", "turn on lights", "lamp", "dim the lights"], 2),
    "home_temperature":  ("device",     ["temperature", "thermostat", "ac", "heating", "fan"], 2),
    "home_music":        ("device",     ["play music", "spotify", "pause music", "next song", "shuffle"], 2),

    # ── SECURITY ──────────────────────────────────────────────────────────────
    "lock_screen":       ("security",   ["lock", "lock screen", "privacy mode", "secure"], 2),
    "vault_open":        ("security",   ["password", "vault", "credentials", "login info"], 2),

    # ── DEVOPS ────────────────────────────────────────────────────────────────
    "devops_deploy":     ("devops",     ["deploy", "push to prod", "release", "publish"], 2),
    "devops_logs":       ("devops",     ["check logs", "server logs", "error logs", "tail log"], 2),
    "devops_monitor":    ("devops",     ["server status", "uptime", "monitor", "is it down"], 2),

    # ── WEB ───────────────────────────────────────────────────────────────────
    "web_open":          ("web",        ["go to", "open website", "navigate to", "visit"], 2),
    "web_fill_form":     ("web",        ["fill form", "submit form", "enter data"], 3),
    "web_download":      ("web",        ["download", "save from web", "get this file"], 2),
    "web_scrape":        ("web",        ["scrape", "extract from website", "pull data"], 3),

    # ── SMALL TALK / META ─────────────────────────────────────────────────────
    "greeting":          ("system",     ["hello", "hi", "hey", "good morning", "good evening", "howdy"], 5),
    "how_are_you":       ("system",     ["how are you", "how's it going", "you good", "what's up"], 5),
    "thank_you":         ("system",     ["thank you", "thanks", "cheers", "appreciate it"], 5),
    "joke":              ("system",     ["tell me a joke", "make me laugh", "funny", "joke"], 5),
    "jarvis_status":     ("system",     ["status", "system status", "how are you doing", "are you ok"], 4),
    "stop":              ("system",     ["stop", "cancel", "abort", "never mind", "forget it"], 1),
    "help":              ("system",     ["help", "what can you do", "capabilities", "commands"], 4),
}


# ══════════════════════════════════════════════════════════════════════════════
#  DETECTED INTENT
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DetectedIntent:
    intent: str
    agent: str
    confidence: float
    entities: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    timestamp: float = field(default_factory=time.time)
    fallback: bool = False

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "agent": self.agent,
            "confidence": round(self.confidence, 3),
            "entities": self.entities,
            "fallback": self.fallback,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  INTENT DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class IntentDetector:
    """
    Multi-strategy intent classifier.

    Strategy 1: Keyword/pattern matching (fast, no model required)
    Strategy 2: LLM-based classification (for ambiguous inputs)
    Strategy 3: Context-aware re-ranking (uses previous intent history)

    Returns DetectedIntent with agent routing, entities, and confidence.
    """

    def __init__(self, llm_router=None, context_manager=None):
        self.llm = llm_router
        self.ctx = context_manager
        self._intent_history: List[str] = []
        self._compiled = self._compile_patterns()
        logger.info(f"IntentDetector loaded {len(INTENT_REGISTRY)} intents")

    def _compile_patterns(self) -> Dict[str, List[re.Pattern]]:
        """Pre-compile regex patterns for performance."""
        compiled = {}
        for intent, (agent, keywords, priority) in INTENT_REGISTRY.items():
            patterns = []
            for kw in keywords:
                patterns.append(re.compile(r'\b' + re.escape(kw) + r'\b', re.IGNORECASE))
            compiled[intent] = patterns
        return compiled

    # ── MAIN DETECTION ────────────────────────────────────────────────────────

    async def detect(self, text: str, context: str = "") -> DetectedIntent:
        """
        Detect intent from user input text.
        Returns the best matching DetectedIntent.
        """
        text_lower = text.lower().strip()

        # Strategy 1: Keyword matching
        candidates = self._keyword_match(text_lower)

        if candidates:
            best_intent, best_agent, confidence = candidates[0]
            entities = self._extract_entities(text, best_intent)
            result = DetectedIntent(
                intent=best_intent,
                agent=best_agent,
                confidence=confidence,
                entities=entities,
                raw_text=text,
            )
            self._intent_history.append(best_intent)
            if len(self._intent_history) > 20:
                self._intent_history.pop(0)
            logger.debug(f"Intent: [{best_intent}] agent=[{best_agent}] conf={confidence:.2f}")
            return result

        # Strategy 2: LLM fallback for ambiguous inputs
        if self.llm:
            return await self._llm_classify(text, context)

        # Strategy 3: Fallback to general research
        logger.debug(f"No intent matched — falling back to research agent")
        return DetectedIntent(
            intent="research_topic",
            agent="research",
            confidence=0.3,
            entities={"query": text},
            raw_text=text,
            fallback=True,
        )

    def _keyword_match(self, text: str) -> List[Tuple[str, str, float]]:
        """Score all intents by keyword matches. Returns sorted (intent, agent, score) list."""
        scores = []
        for intent, patterns in self._compiled.items():
            agent, keywords, priority = INTENT_REGISTRY[intent]
            match_count = 0
            for pattern in patterns:
                if pattern.search(text):
                    match_count += 1
            if match_count > 0:
                # Score: more matches = higher confidence, lower priority = higher rank
                confidence = min(0.99, 0.5 + (match_count / len(patterns)) * 0.5)
                # Context boost: if same agent as last intent, slight boost
                if self._intent_history and INTENT_REGISTRY[intent][0] == \
                        INTENT_REGISTRY.get(self._intent_history[-1], ("",))[0]:
                    confidence = min(0.99, confidence + 0.05)
                scores.append((intent, agent, confidence))

        # Sort by confidence desc, then priority asc
        scores.sort(key=lambda x: (-x[2], INTENT_REGISTRY[x[0]][2]))
        return scores

    async def _llm_classify(self, text: str, context: str) -> DetectedIntent:
        """Use LLM to classify intent when keyword matching fails."""
        agent_list = list(set(v[0] for v in INTENT_REGISTRY.values()))
        prompt = f"""Classify this user message into one of these agents: {agent_list}
User said: "{text}"
Context: {context}
Respond with JSON only: {{"intent": "...", "agent": "...", "confidence": 0.0-1.0, "entities": {{}}}}"""
        try:
            response = await self.llm.complete(prompt, max_tokens=100)
            import json
            data = json.loads(response.strip())
            return DetectedIntent(
                intent=data.get("intent", "research_topic"),
                agent=data.get("agent", "research"),
                confidence=float(data.get("confidence", 0.5)),
                entities=data.get("entities", {}),
                raw_text=text,
            )
        except Exception as e:
            logger.warning(f"LLM classification failed: {e}")
            return DetectedIntent(intent="research_topic", agent="research",
                                  confidence=0.3, raw_text=text, fallback=True)

    # ── ENTITY EXTRACTION ─────────────────────────────────────────────────────

    def _extract_entities(self, text: str, intent: str) -> Dict[str, Any]:
        """Extract key entities based on intent type."""
        entities = {}
        agent = INTENT_REGISTRY.get(intent, ("",))[0]

        # App name extraction
        if agent == "automation" and "app" in intent:
            app_patterns = [
                r"open\s+(\w+)", r"launch\s+(\w+)", r"close\s+(\w+)", r"start\s+(\w+)"
            ]
            for p in app_patterns:
                m = re.search(p, text, re.IGNORECASE)
                if m:
                    entities["app_name"] = m.group(1)
                    break

        # File path extraction
        if agent == "automation" and "file" in intent:
            path_match = re.search(r'["\']([^"\']+)["\']|(\S+\.\w{2,5})', text)
            if path_match:
                entities["file_path"] = path_match.group(1) or path_match.group(2)

        # Email address extraction
        if agent == "email":
            email_match = re.findall(r'[\w.+-]+@[\w-]+\.\w+', text)
            if email_match:
                entities["email_address"] = email_match[0]

        # Date/time extraction
        time_patterns = [
            (r"tomorrow", "tomorrow"),
            (r"today", "today"),
            (r"at (\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", "time"),
            (r"in (\d+) (minutes?|hours?|days?)", "relative_time"),
        ]
        for pattern, key in time_patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                entities[key] = m.group(0)

        # Number extraction
        number_match = re.search(r'\b(\d+(?:\.\d+)?)\s*(%|dollars?|\$|€|£)?', text)
        if number_match:
            entities["amount"] = number_match.group(1)
            if number_match.group(2):
                entities["unit"] = number_match.group(2)

        # Quoted content
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
        if quoted:
            entities["quoted"] = [q[0] or q[1] for q in quoted]

        # General query (whatever's left)
        entities["query"] = text

        return entities

    # ── MULTI-INTENT ──────────────────────────────────────────────────────────

    async def detect_all(self, text: str, top_k: int = 3) -> List[DetectedIntent]:
        """Detect top-k intents for ambiguous inputs that may need multiple agents."""
        text_lower = text.lower()
        candidates = self._keyword_match(text_lower)[:top_k]
        results = []
        for intent, agent, confidence in candidates:
            entities = self._extract_entities(text, intent)
            results.append(DetectedIntent(
                intent=intent, agent=agent,
                confidence=confidence, entities=entities, raw_text=text
            ))
        return results

    def get_agent_for_intent(self, intent: str) -> str:
        return INTENT_REGISTRY.get(intent, ("system",))[0]

    def get_last_intent(self) -> Optional[str]:
        return self._intent_history[-1] if self._intent_history else None

    def get_stats(self) -> dict:
        return {
            "total_intents": len(INTENT_REGISTRY),
            "history_length": len(self._intent_history),
            "last_intent": self.get_last_intent(),
        }