"""Master Brain — Central Orchestrator for all agents and decisions"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — MASTER BRAIN                                     ║
║                core/master_brain.py                                          ║
║                                                                              ║
║  Central orchestrator for all JARVIS agents, memory, LLM calls, events,     ║
║  decisions, and response generation. The single source of truth for all      ║
║  reasoning and execution flow.                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.MasterBrain")


# ══════════════════════════════════════════════════════════════════════════════
#  RESPONSE OBJECT
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class JarvisResponse:
    """Structured response from JARVIS master brain."""
    text: str                                       # Display text
    speak: str = ""                                 # TTS text (may differ from display)
    tone: str = "friendly"
    actions: List[Dict[str, Any]] = field(default_factory=list)
    agent_used: str = ""
    intent: str = ""
    confidence: float = 1.0
    requires_confirmation: bool = False
    confirmation_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    response_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "speak": self.speak or self.text,
            "tone": self.tone,
            "actions": self.actions,
            "agent_used": self.agent_used,
            "intent": self.intent,
            "requires_confirmation": self.requires_confirmation,
        }

    def get(self, key, default=None):
        """Dict-style access so callers can treat the response like a dict
        (main.py and the UI use response.get('text'), .get('speak'), etc.)."""
        return self.to_dict().get(key, default)

    def __getitem__(self, key):
        """Subscript access (response['speak']) — some call sites index directly."""
        return self.to_dict()[key]

    def __contains__(self, key):
        return key in self.to_dict()


# ══════════════════════════════════════════════════════════════════════════════
#  MASTER BRAIN
# ══════════════════════════════════════════════════════════════════════════════

class MasterBrain:
    """
    JARVIS Master Brain — Central Orchestrator.

    Processing pipeline for every user input:
    1. Pre-process & update context
    2. Detect intent via IntentDetector
    3. Adapt personality to current emotion
    4. Build decision plan via DecisionEngine
    5. Check permissions via PermissionGate
    6. Execute via appropriate agent(s)
    7. Generate response via LLM with personality
    8. Update memory
    9. Publish result events
    10. Return JarvisResponse
    """

    def __init__(
        self,
        agents: Dict[str, Any] = None,
        memory=None,
        event_bus=None,
        task_queue=None,
        personality=None,
        permission_gate=None,
        llm_router=None,
        intent_detector=None,
        decision_engine=None,
        context_manager=None,
    ):
        self.agents = agents or {}
        self.memory = memory
        self.event_bus = event_bus
        self.task_queue = task_queue
        self.personality = personality
        self.permission_gate = permission_gate
        self.llm = llm_router
        self.intent_detector = intent_detector
        self.decision_engine = decision_engine
        self.context = context_manager

        self._initialized = False
        self._processing_lock = asyncio.Lock()
        self._pending_confirmations: Dict[str, dict] = {}
        self._stats = {
            "requests": 0,
            "successful": 0,
            "failed": 0,
            "confirmations_pending": 0,
            "agent_calls": 0,
        }
        logger.info(f"MasterBrain created with {len(self.agents)} agents")

    # ── INITIALIZATION ────────────────────────────────────────────────────────

    async def initialize(self):
        """Initialize all sub-components that MasterBrain owns."""
        if self._initialized:
            return

        # Import here to avoid circular imports
        from core.intent_detector import IntentDetector
        from core.decision_engine import DecisionEngine
        from core.context_manager import ContextManager

        if not self.intent_detector:
            self.intent_detector = IntentDetector(llm_router=self.llm)

        if not self.decision_engine:
            self.decision_engine = DecisionEngine(
                master_brain=self, memory_manager=self.memory
            )

        if not self.context:
            self.context = ContextManager()

        # Subscribe to relevant events
        if self.event_bus:
            self.event_bus.subscribe("agent.*", self._on_agent_event, "MasterBrain")
            self.event_bus.subscribe("user.emotion", self._on_emotion_event, "MasterBrain")
            self.event_bus.subscribe("system.*", self._on_system_event, "MasterBrain")
            self.event_bus.subscribe("user.confirmation", self._on_confirmation_event, "MasterBrain")

        # Start context session
        if self.context:
            session_id = str(uuid.uuid4())
            await self.context.start_session(session_id)

        self._initialized = True
        logger.info("MasterBrain fully initialized")

    # ── MAIN PROCESS ENTRY POINT ──────────────────────────────────────────────

    async def process(
        self,
        input_text: str,
        source: str = "text",
        emotion: str = "neutral",
        screen_context: Any = None,
        metadata: Dict[str, Any] = None,
    ) -> JarvisResponse:
        """
        Main entry point for all user input.
        Called by main.py for every voice command or text input.
        """
        self._stats["requests"] += 1
        request_id = str(uuid.uuid4())
        logger.info(f"Processing [{source}]: '{input_text[:80]}...' emotion={emotion}")

        # Publish input event
        if self.event_bus:
            await self.event_bus.publish("user.input", {
                "text": input_text, "source": source,
                "emotion": emotion, "request_id": request_id,
            }, source="MasterBrain", priority=2)

        try:
            # ── STEP 1: Update Context ────────────────────────────────────────
            if self.context:
                await self.context.add_user_turn(
                    content=input_text, emotion=emotion, source=source
                )
                if screen_context:
                    await self.context.update_screen(screen_context)

            # ── STEP 2: Adapt Personality ─────────────────────────────────────
            if self.personality:
                self.personality.adapt_to_emotion(emotion)

            # ── STEP 3: Check for pending confirmation ────────────────────────
            if input_text.lower().strip() in ("yes", "yeah", "yep", "sure", "ok", "go ahead", "proceed"):
                conf_response = await self._handle_confirmation(input_text, confirmed=True)
                if conf_response:
                    return conf_response

            if input_text.lower().strip() in ("no", "nope", "cancel", "stop", "abort", "don't"):
                conf_response = await self._handle_confirmation(input_text, confirmed=False)
                if conf_response:
                    return conf_response

            # ── STEP 4: Detect Intent ─────────────────────────────────────────
            ctx_summary = self.context.build_context_block() if self.context else ""
            detected = await self.intent_detector.detect(input_text, ctx_summary)
            logger.info(f"Intent: [{detected.intent}] → agent=[{detected.agent}] conf={detected.confidence:.2f}")

            if self.context:
                await self.context.set_current_intent(detected.intent)
                await self.context.set_current_agent(detected.agent)

            # ── STEP 5: Handle System Intents Directly ────────────────────────
            system_response = await self._handle_system_intent(detected.intent, input_text, emotion)
            if system_response:
                await self._finalize_response(system_response, input_text)
                return system_response

            # ── STEP 6: Build Decision Plan ───────────────────────────────────
            plan = await self.decision_engine.decide(
                intent=detected.intent,
                agent=detected.agent,
                entities=detected.entities,
                context={"emotion": emotion, "source": source},
                user_text=input_text,
            )

            # ── STEP 7: Handle Confirmation Required ──────────────────────────
            if plan.requires_confirmation:
                self._stats["confirmations_pending"] += 1
                self._pending_confirmations[request_id] = {
                    "plan": plan,
                    "request_id": request_id,
                    "original_text": input_text,
                }
                response = JarvisResponse(
                    text=plan.confirmation_message,
                    speak=plan.confirmation_message,
                    tone="attentive",
                    requires_confirmation=True,
                    confirmation_message=plan.confirmation_message,
                    intent=detected.intent,
                    agent_used=detected.agent,
                )
                await self._finalize_response(response, input_text)
                return response

            # ── STEP 8: Check Permissions ─────────────────────────────────────
            if self.permission_gate and plan.requires_auth:
                auth_ok = await self.permission_gate.check({
                    "type": detected.intent,
                    "agent": detected.agent,
                    "risk": plan.risk_level,
                })
                if not auth_ok:
                    return JarvisResponse(
                        text="I need authentication to do that. Please verify your identity.",
                        speak="I need authentication to do that.",
                        tone="professional",
                        intent=detected.intent,
                    )

            # ── STEP 9: Execute Plan ──────────────────────────────────────────
            execution_results = await self._execute_plan(plan, detected, input_text, emotion)

            # ── STEP 10: Generate Final Response ──────────────────────────────
            response = await self._generate_response(
                plan=plan,
                detected=detected,
                results=execution_results,
                input_text=input_text,
                emotion=emotion,
            )

            # ── STEP 11: Finalize (memory + events) ───────────────────────────
            await self._finalize_response(response, input_text)
            self._stats["successful"] += 1
            return response

        except Exception as e:
            logger.error(f"MasterBrain processing error: {e}", exc_info=True)
            self._stats["failed"] += 1
            error_msg = self.personality.get_error_phrase() if self.personality else "I ran into an issue. Let me try again."
            return JarvisResponse(
                text=error_msg,
                speak=error_msg,
                tone="empathetic",
            )

    # ── SYSTEM INTENT HANDLER ─────────────────────────────────────────────────

    async def _handle_system_intent(
        self, intent: str, text: str, emotion: str
    ) -> Optional[JarvisResponse]:
        """Handle built-in JARVIS intents directly without agent routing."""

        if intent == "greeting":
            greeting = self.personality.get_greeting() if self.personality else "Hello! How can I help?"
            return JarvisResponse(text=greeting, speak=greeting, tone="warm", intent=intent)

        if intent == "how_are_you":
            msg = (
                "I'm running perfectly, all systems green! "
                f"I've processed {self._stats['requests']} requests this session. How are you doing?"
            )
            return JarvisResponse(text=msg, speak=msg, tone="friendly", intent=intent)

        if intent == "thank_you":
            msg = "Always happy to help! That's what I'm here for."
            return JarvisResponse(text=msg, speak=msg, tone="warm", intent=intent)

        if intent == "joke":
            jokes = [
                "Why do programmers prefer dark mode? Because light attracts bugs!",
                "I tried to make a joke about AI but it kept hallucinating the punchline.",
                "My memory is perfect — I just choose not to remember embarrassing things. For your sake.",
            ]
            import random
            joke = random.choice(jokes)
            return JarvisResponse(text=joke, speak=joke, tone="casual", intent=intent)

        if intent == "jarvis_status":
            status = await self._get_status_report()
            return JarvisResponse(text=status, speak="All systems are operational.", tone="professional", intent=intent)

        if intent == "stop":
            msg = "Understood. Stopping. Let me know when you need me."
            return JarvisResponse(text=msg, speak=msg, tone="concise", intent=intent)

        if intent == "help":
            help_text = self._get_help_text()
            return JarvisResponse(text=help_text, speak="I can help with coding, research, PC control, emails, calendar, health tracking, and much more. Just ask!", tone="friendly", intent=intent)

        return None

    # ── PLAN EXECUTION ────────────────────────────────────────────────────────

    async def _execute_plan(self, plan, detected, input_text: str, emotion: str) -> List[Any]:
        """Execute all subtasks in the decision plan."""
        results = []

        if not plan.subtasks:
            # Direct LLM response — no agent needed
            result = await self._llm_direct_response(input_text, emotion)
            return [result]

        # Sequential execution (respecting dependencies)
        completed = {}
        for subtask in plan.subtasks:
            # Wait for dependencies
            if subtask.depends_on:
                for dep_step in subtask.depends_on:
                    if dep_step not in completed:
                        logger.warning(f"Dependency step {dep_step} not completed")

            agent = self.agents.get(subtask.agent)
            if not agent:
                logger.warning(f"Agent [{subtask.agent}] not found")
                subtask.status = "failed"
                subtask.result = {"error": f"Agent {subtask.agent} not available"}
                results.append(subtask.result)
                continue

            try:
                self._stats["agent_calls"] += 1
                logger.info(f"Executing subtask: agent={subtask.agent} action={subtask.action}")

                # Run via task queue for timeout + retry support
                result = await self.task_queue.submit_and_wait(
                    agent.execute,
                    subtask.action,
                    subtask.payload,
                    name=f"{subtask.agent}.{subtask.action}",
                    timeout=subtask.timeout,
                    source="MasterBrain",
                ) if self.task_queue else await agent.execute(subtask.action, subtask.payload)

                subtask.result = result
                subtask.status = "done"
                completed[subtask.step] = result
                results.append(result)

                # Publish agent completion event
                if self.event_bus:
                    await self.event_bus.publish(
                        f"agent.{subtask.agent}.done",
                        {"action": subtask.action, "result": result},
                        source="MasterBrain",
                    )

            except Exception as e:
                logger.error(f"Subtask failed [{subtask.agent}.{subtask.action}]: {e}")
                subtask.status = "failed"
                subtask.result = {"error": str(e)}
                results.append({"error": str(e)})

        return results

    async def _llm_direct_response(self, text: str, emotion: str) -> Dict[str, Any]:
        """Get direct LLM response for conversational inputs."""
        if not self.llm:
            return {"text": "I understand. How can I help further?"}
        try:
            system_prompt = self.personality.build_system_prompt() if self.personality else "You are JARVIS, a helpful AI assistant."
            history = self.context.get_history_for_llm(last_n=10) if self.context else []
            response_text = await self.llm.complete(
                prompt=text,
                system=system_prompt,
                history=history,
                max_tokens=500,
            )
            return {"text": response_text}
        except Exception as e:
            logger.error(f"LLM direct response error: {e}")
            return {"text": "I'm thinking... could you rephrase that?"}

    # ── RESPONSE GENERATION ───────────────────────────────────────────────────

    async def _generate_response(
        self, plan, detected, results: List[Any], input_text: str, emotion: str
    ) -> JarvisResponse:
        """Build the final JarvisResponse from agent results."""

        # Collect result text
        result_texts = []
        actions = []
        for r in results:
            if isinstance(r, dict):
                if r.get("text"):
                    result_texts.append(r["text"])
                if r.get("message"):
                    result_texts.append(r["message"])
                if r.get("actions"):
                    actions.extend(r["actions"])
                if r.get("error"):
                    result_texts.append(f"⚠️ {r['error']}")

        raw_text = " ".join(result_texts) if result_texts else ""

        # If no agent output, use LLM to synthesize
        if not raw_text:
            llm_result = await self._llm_direct_response(input_text, emotion)
            raw_text = llm_result.get("text", "Done.")

        # Personality decoration
        tone = self.personality.state.current_tone if self.personality else "friendly"
        if self.personality:
            final_text = self.personality.decorate_response(raw_text)
        else:
            final_text = raw_text

        return JarvisResponse(
            text=final_text,
            speak=final_text,
            tone=tone,
            actions=actions,
            agent_used=detected.agent if detected else "",
            intent=detected.intent if detected else "",
            confidence=detected.confidence if detected else 1.0,
        )

    # ── CONFIRMATION HANDLER ──────────────────────────────────────────────────

    async def _handle_confirmation(self, text: str, confirmed: bool) -> Optional[JarvisResponse]:
        """Handle yes/no to a pending confirmation."""
        if not self._pending_confirmations:
            return None

        # Get most recent pending confirmation
        request_id, pending = list(self._pending_confirmations.items())[-1]
        del self._pending_confirmations[request_id]

        if not confirmed:
            msg = "Okay, I've cancelled that. Let me know if you change your mind."
            return JarvisResponse(text=msg, speak=msg, tone="friendly")

        # Execute the plan that was waiting for confirmation
        plan = pending["plan"]
        results = await self._execute_plan(
            plan,
            type('obj', (object,), {"intent": plan.metadata.get("intent", ""), "agent": plan.subtasks[0].agent if plan.subtasks else "system", "entities": {}, "confidence": 1.0})(),
            pending["original_text"],
            "neutral",
        )
        response = await self._generate_response(plan, None, results, pending["original_text"], "neutral")
        return response

    # ── FINALIZE ──────────────────────────────────────────────────────────────

    async def _finalize_response(self, response: JarvisResponse, user_input: str):
        """Post-process: update memory, publish events, store conversation turn."""
        try:
            # Store in conversation context
            if self.context:
                await self.context.add_assistant_turn(response.text)

            # Store in short-term memory
            if self.memory:
                await self.memory.short_term.add_turn(
                    user=user_input,
                    assistant=response.text,
                )

            # Publish response event
            if self.event_bus:
                await self.event_bus.publish("jarvis.response", {
                    "text": response.text,
                    "intent": response.intent,
                    "agent": response.agent_used,
                    "response_id": response.response_id,
                }, source="MasterBrain", priority=3)

        except Exception as e:
            logger.debug(f"Finalize error (non-critical): {e}")

    # ── EVENT HANDLERS ────────────────────────────────────────────────────────

    async def _on_agent_event(self, event):
        logger.debug(f"Agent event: {event.topic} | {event.data.get('action', '')}")

    async def _on_emotion_event(self, event):
        emotion = event.data.get("emotion", "neutral")
        if self.personality:
            self.personality.adapt_to_emotion(emotion)
        logger.debug(f"Emotion updated: {emotion}")

    async def _on_system_event(self, event):
        logger.debug(f"System event: {event.topic}")

    async def _on_confirmation_event(self, event):
        confirmed = event.data.get("confirmed", False)
        await self._handle_confirmation("yes" if confirmed else "no", confirmed)

    async def handle_event(self, event):
        """Generic event handler called by event_loop_runner in main.py."""
        if event.topic.startswith("user.input"):
            pass  # Already handled via process()
        elif event.topic == "user.emotion":
            await self._on_emotion_event(event)
        elif event.topic.startswith("agent."):
            await self._on_agent_event(event)

    # ── STATUS & HELP ─────────────────────────────────────────────────────────

    async def _get_status_report(self) -> str:
        agent_status = ", ".join(f"{k}=✅" for k in self.agents.keys())
        return (
            f"All systems operational.\n"
            f"Agents online: {len(self.agents)}\n"
            f"Requests processed: {self._stats['requests']}\n"
            f"Success rate: {(self._stats['successful'] / max(1, self._stats['requests']) * 100):.1f}%\n"
            f"Active agents: {agent_status}"
        )

    def _get_help_text(self) -> str:
        return """Here's what I can do for you:

🖥️ PC Control — open apps, manage files, control system settings, run terminals
📧 Email — read, write, send, schedule, and triage emails
📅 Calendar — schedule meetings, set reminders, plan your day
🔍 Research — search the web, summarize documents, find news
💻 Coding — write, debug, explain, test, and push code to GitHub
🎨 Creative — generate images, write content, create diagrams
💰 Finance — track expenses, manage budget, read invoices
📚 Learning — personalized tutoring, quizzes, flashcards
💓 Health — break reminders, posture alerts, wellness tracking
🔒 Security — encrypted vault, authentication, threat detection
🌐 Web — browser automation, form filling, web scraping
📱 Device — phone sync, smart home, wearable data

Just say or type what you need — I'll figure it out!"""

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "agents": list(self.agents.keys()),
            "pending_confirmations": len(self._pending_confirmations),
        }

    def __repr__(self):
        return f"<MasterBrain agents={len(self.agents)} requests={self._stats['requests']}>"