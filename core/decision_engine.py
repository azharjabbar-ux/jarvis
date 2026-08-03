"""Decision Engine — Autonomous multi-step decision making"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — DECISION ENGINE                                  ║
║                core/decision_engine.py                                       ║
║                                                                              ║
║  Autonomous multi-step decision making. Breaks complex requests into         ║
║  sub-tasks, selects strategies, manages agent orchestration sequences,       ║
║  and evaluates outcomes to decide next actions.                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.DecisionEngine")


class DecisionType(Enum):
    SINGLE_AGENT  = "single_agent"    # One agent handles it
    MULTI_AGENT   = "multi_agent"     # Multiple agents, sequential
    PARALLEL      = "parallel"        # Multiple agents, concurrent
    CLARIFY       = "clarify"         # Need more info from user
    CONFIRM       = "confirm"         # Need user confirmation before acting
    REJECT        = "reject"          # Cannot or should not execute
    DEFER         = "defer"           # Schedule for later


@dataclass
class SubTask:
    """A single step in a multi-step decision plan."""
    step: int
    agent: str
    action: str
    payload: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[int] = field(default_factory=list)   # step indices
    timeout: float = 30.0
    optional: bool = False
    result: Any = None
    status: str = "pending"


@dataclass
class DecisionPlan:
    """A complete execution plan for fulfilling a user request."""
    plan_id: str
    decision_type: DecisionType
    subtasks: List[SubTask] = field(default_factory=list)
    requires_confirmation: bool = False
    confirmation_message: str = ""
    requires_auth: bool = False
    estimated_duration: float = 0.0
    risk_level: str = "low"           # low | medium | high
    reasoning: str = ""
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ── DANGEROUS ACTION DEFINITIONS ──────────────────────────────────────────────

HIGH_RISK_ACTIONS = {
    "file_delete", "system_shutdown", "system_restart",
    "terminal_run", "file_move", "devops_deploy",
    "email_send", "vault_open",
}

MEDIUM_RISK_ACTIONS = {
    "pc_open_app", "web_fill_form", "social_post",
    "file_create", "clipboard_paste",
}

# Multi-step intent compositions — maps complex intents to agent sequences
MULTI_STEP_RECIPES = {
    "code_and_push": [
        SubTask(1, "coding", "code_write", {}),
        SubTask(2, "coding", "code_review", {}, depends_on=[1]),
        SubTask(3, "coding", "code_github", {}, depends_on=[2]),
    ],
    "research_and_report": [
        SubTask(1, "research", "search_web", {}),
        SubTask(2, "research", "summarize_doc", {}, depends_on=[1]),
        SubTask(3, "creative", "write_content", {}, depends_on=[2]),
    ],
    "email_with_research": [
        SubTask(1, "research", "research_topic", {}),
        SubTask(2, "email", "email_send", {}, depends_on=[1]),
    ],
    "plan_and_schedule": [
        SubTask(1, "research", "research_topic", {}),
        SubTask(2, "calendar", "plan_session", {}, depends_on=[1]),
        SubTask(3, "calendar", "calendar_add", {}, depends_on=[2]),
    ],
}


class DecisionEngine:
    """
    Autonomous decision engine for JARVIS.

    Given a detected intent + context, it:
    1. Assesses risk level
    2. Determines single vs multi-agent execution
    3. Builds a step-by-step execution plan
    4. Flags actions that need confirmation or auth
    5. Evaluates plan outcomes and decides on follow-ups
    """

    def __init__(self, master_brain=None, memory_manager=None):
        self.master_brain = master_brain
        self.memory = memory_manager
        self._active_plans: Dict[str, DecisionPlan] = {}
        self._plan_history: List[DecisionPlan] = []
        self._stats = {"plans_created": 0, "plans_executed": 0, "confirmations_requested": 0}
        logger.info("DecisionEngine initialized")

    # ── MAIN DECISION FLOW ────────────────────────────────────────────────────

    async def decide(
        self,
        intent: str,
        agent: str,
        entities: Dict[str, Any],
        context: Dict[str, Any] = None,
        user_text: str = "",
    ) -> DecisionPlan:
        """
        Core method: Given intent + entities, produce a DecisionPlan.

        Args:
            intent:    Detected intent string
            agent:     Target agent name
            entities:  Extracted entities from intent detector
            context:   Current session context
            user_text: Raw user input for complex decisions

        Returns:
            DecisionPlan with all steps, risk assessment, and flags
        """
        import uuid
        plan_id = str(uuid.uuid4())
        context = context or {}

        logger.info(f"Deciding for intent=[{intent}] agent=[{agent}]")

        # Step 1: Risk assessment
        risk = self._assess_risk(intent, entities)

        # Step 2: Check if we need confirmation
        needs_confirm, confirm_msg = self._check_confirmation_required(intent, risk, entities)

        # Step 3: Check if we need auth
        needs_auth = self._check_auth_required(intent, risk)

        # Step 4: Build execution plan
        decision_type, subtasks = await self._build_subtasks(intent, agent, entities, user_text)

        # Step 5: Estimate duration
        estimated = self._estimate_duration(subtasks)

        plan = DecisionPlan(
            plan_id=plan_id,
            decision_type=decision_type,
            subtasks=subtasks,
            requires_confirmation=needs_confirm,
            confirmation_message=confirm_msg,
            requires_auth=needs_auth,
            estimated_duration=estimated,
            risk_level=risk,
            reasoning=self._build_reasoning(intent, agent, risk, decision_type),
            metadata={"intent": intent, "agent": agent, "user_text": user_text},
        )

        self._active_plans[plan_id] = plan
        self._plan_history.append(plan)
        self._stats["plans_created"] += 1
        if needs_confirm:
            self._stats["confirmations_requested"] += 1

        logger.info(f"Plan created: type={decision_type.value} risk={risk} steps={len(subtasks)} confirm={needs_confirm}")
        return plan

    # ── RISK ASSESSMENT ───────────────────────────────────────────────────────

    def _assess_risk(self, intent: str, entities: Dict[str, Any]) -> str:
        if intent in HIGH_RISK_ACTIONS:
            return "high"
        if intent in MEDIUM_RISK_ACTIONS:
            return "medium"

        # Check for dangerous keywords in entities
        query = str(entities.get("query", "")).lower()
        if any(w in query for w in ["delete all", "format", "rm -rf", "wipe", "factory reset"]):
            return "high"
        if any(w in query for w in ["install", "download", "execute", "admin"]):
            return "medium"

        return "low"

    def _check_confirmation_required(
        self, intent: str, risk: str, entities: Dict[str, Any]
    ) -> Tuple[bool, str]:
        if risk == "high":
            action_name = intent.replace("_", " ")
            return True, f"I'm about to {action_name}. This could be irreversible. Do you want to proceed?"
        if risk == "medium" and intent in ("email_send", "social_post", "devops_deploy"):
            return True, f"Ready to {intent.replace('_', ' ')}. Shall I go ahead?"
        return False, ""

    def _check_auth_required(self, intent: str, risk: str) -> bool:
        auth_required = {"vault_open", "system_shutdown", "system_restart", "devops_deploy", "terminal_run"}
        return intent in auth_required or risk == "high"

    # ── SUBTASK BUILDING ──────────────────────────────────────────────────────

    async def _build_subtasks(
        self, intent: str, agent: str, entities: Dict[str, Any], user_text: str
    ) -> Tuple[DecisionType, List[SubTask]]:
        """Determine if single or multi-agent, build subtask list."""

        # Check if this is a known multi-step recipe
        for recipe_name, recipe_steps in MULTI_STEP_RECIPES.items():
            if self._matches_recipe(intent, user_text, recipe_name):
                steps = []
                for step in recipe_steps:
                    s = SubTask(
                        step=step.step,
                        agent=step.agent,
                        action=step.action,
                        payload={**entities},
                        depends_on=step.depends_on,
                    )
                    steps.append(s)
                return DecisionType.MULTI_AGENT, steps

        # Check if user asked for parallel operations
        if self._is_parallel_request(user_text):
            subtasks = await self._build_parallel_tasks(intent, agent, entities, user_text)
            if len(subtasks) > 1:
                return DecisionType.PARALLEL, subtasks

        # Check for ambiguity requiring clarification
        if self._needs_clarification(intent, entities, user_text):
            return DecisionType.CLARIFY, []

        # Default: single agent, single task
        subtask = SubTask(
            step=1,
            agent=agent,
            action=intent,
            payload=entities,
            timeout=30.0,
        )
        return DecisionType.SINGLE_AGENT, [subtask]

    def _matches_recipe(self, intent: str, user_text: str, recipe: str) -> bool:
        recipe_keywords = {
            "code_and_push": ["and push", "commit and", "push to github", "deploy code"],
            "research_and_report": ["and write", "find and write", "research and create"],
            "email_with_research": ["research and email", "find out and email"],
            "plan_and_schedule": ["plan and schedule", "plan my", "organize and schedule"],
        }
        keywords = recipe_keywords.get(recipe, [])
        return any(kw in user_text.lower() for kw in keywords)

    def _is_parallel_request(self, text: str) -> bool:
        parallel_indicators = ["and also", "at the same time", "simultaneously", "while also", "both"]
        return any(ind in text.lower() for ind in parallel_indicators)

    async def _build_parallel_tasks(
        self, intent: str, agent: str, entities: Dict[str, Any], text: str
    ) -> List[SubTask]:
        """Try to split a compound request into parallel subtasks."""
        # Simplified: just return single task for now
        # Full implementation would use LLM to decompose
        return [SubTask(step=1, agent=agent, action=intent, payload=entities)]

    def _needs_clarification(self, intent: str, entities: Dict[str, Any], text: str) -> bool:
        """Detect if the intent is too vague to execute."""
        vague_intents = {"research_topic", "code_write", "write_content"}
        if intent in vague_intents and len(text.split()) < 4:
            return True
        # Email send without recipient
        if intent == "email_send" and "email_address" not in entities:
            return True
        return False

    # ── OUTCOME EVALUATION ────────────────────────────────────────────────────

    async def evaluate_outcome(
        self,
        plan: DecisionPlan,
        results: List[Any],
    ) -> Dict[str, Any]:
        """
        After plan execution, evaluate results and decide on follow-ups.
        Returns: {"success": bool, "follow_up": str, "message": str}
        """
        all_success = all(s.status == "done" for s in plan.subtasks)
        failed = [s for s in plan.subtasks if s.status == "failed"]

        if all_success:
            return {
                "success": True,
                "follow_up": None,
                "message": self._success_message(plan),
            }
        elif failed:
            return {
                "success": False,
                "follow_up": "retry" if len(failed) < len(plan.subtasks) else "abandon",
                "message": f"Steps {[s.step for s in failed]} failed. Want me to retry?",
                "failed_steps": [s.action for s in failed],
            }
        return {"success": False, "follow_up": None, "message": "Plan incomplete."}

    def _success_message(self, plan: DecisionPlan) -> str:
        if plan.decision_type == DecisionType.SINGLE_AGENT:
            return "Done!"
        return f"All {len(plan.subtasks)} steps completed successfully."

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    def _estimate_duration(self, subtasks: List[SubTask]) -> float:
        """Rough duration estimate in seconds."""
        base = {
            "research": 5.0, "coding": 10.0, "automation": 3.0,
            "email": 4.0, "calendar": 2.0, "creative": 15.0,
            "web": 8.0, "devops": 12.0, "system": 2.0,
        }
        total = sum(base.get(s.agent, 5.0) for s in subtasks)
        return total

    def _build_reasoning(self, intent: str, agent: str, risk: str, dtype: DecisionType) -> str:
        return (
            f"Intent '{intent}' routed to [{agent}] agent. "
            f"Risk level: {risk}. Execution: {dtype.value}."
        )

    def get_plan(self, plan_id: str) -> Optional[DecisionPlan]:
        return self._active_plans.get(plan_id)

    def get_stats(self) -> dict:
        return {**self._stats, "active_plans": len(self._active_plans)}

    def __repr__(self):
        return f"<DecisionEngine plans={self._stats['plans_created']} active={len(self._active_plans)}>"