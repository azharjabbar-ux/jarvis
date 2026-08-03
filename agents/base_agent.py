"""Base Agent — Abstract class all agents inherit from"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — BASE AGENT                                       ║
║                agents/base_agent.py                                          ║
║                                                                              ║
║  Abstract base class all JARVIS agents inherit from.                         ║
║  Provides lifecycle, execution, logging, LLM access, memory hooks.           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.BaseAgent")


@dataclass
class AgentResult:
    """Standardized result from any agent execution."""
    success: bool
    text: str = ""
    message: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    actions: List[Dict] = field(default_factory=list)
    error: str = ""
    agent: str = ""
    action: str = ""
    duration: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "text": self.text or self.message,
            "data": self.data,
            "actions": self.actions,
            "error": self.error,
            "agent": self.agent,
            "action": self.action,
            "duration": round(self.duration, 3),
        }


class BaseAgent(ABC):
    """
    Abstract base for all JARVIS agents.

    Every agent:
    - Has a name, description, and list of supported actions
    - Implements initialize(), execute(), shutdown()
    - Gets access to memory_manager and permission_gate
    - Tracks stats: calls, successes, failures, avg duration
    - Supports async execution with timeout
    - Can call LLM for reasoning steps
    - Publishes events via event_bus if available
    """

    name: str = "base"
    description: str = "Base agent"
    supported_actions: List[str] = []

    def __init__(self, memory_manager=None, permission_gate=None, event_bus=None, llm_router=None):
        self.memory = memory_manager
        self.permission_gate = permission_gate
        self.event_bus = event_bus
        self.llm = llm_router
        self._initialized = False
        self._stats = {"calls": 0, "successes": 0, "failures": 0, "total_duration": 0.0}
        self.logger = logging.getLogger(f"JARVIS.Agent.{self.__class__.__name__}")

    # ── LIFECYCLE ─────────────────────────────────────────────────────────────

    async def initialize(self):
        """Called on JARVIS startup. Override for setup tasks."""
        self._initialized = True
        self.logger.debug(f"Agent [{self.name}] initialized")

    async def shutdown(self):
        """Called on JARVIS shutdown. Override for cleanup."""
        self.logger.debug(f"Agent [{self.name}] shutdown | stats={self._stats}")

    # ── EXECUTION ENTRY POINT ─────────────────────────────────────────────────

    async def execute(self, action: str, payload: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Public execute method — wraps _run() with timing, error handling, stats.
        Called by MasterBrain for all agent tasks.
        """
        payload = payload or {}
        start = time.time()
        self._stats["calls"] += 1
        self.logger.info(f"[{self.name}] executing action=[{action}]")

        try:
            result = await self._run(action, payload)
            if not isinstance(result, dict):
                result = AgentResult(success=True, text=str(result), agent=self.name, action=action).to_dict()

            duration = time.time() - start
            result["duration"] = round(duration, 3)
            result["agent"] = self.name
            result["action"] = action
            self._stats["successes"] += 1
            self._stats["total_duration"] += duration

            if self.event_bus:
                await self.event_bus.publish(
                    f"agent.{self.name}.done",
                    {"action": action, "success": True, "duration": duration},
                    source=self.name,
                )
            return result

        except NotImplementedError:
            self.logger.warning(f"[{self.name}] action [{action}] not implemented")
            self._stats["failures"] += 1
            return AgentResult(
                success=False,
                error=f"Action '{action}' not supported by {self.name} agent.",
                agent=self.name, action=action,
            ).to_dict()

        except Exception as e:
            self.logger.error(f"[{self.name}] error in [{action}]: {e}", exc_info=True)
            self._stats["failures"] += 1
            if self.event_bus:
                await self.event_bus.publish(
                    f"agent.{self.name}.error",
                    {"action": action, "error": str(e)},
                    source=self.name,
                )
            return AgentResult(
                success=False,
                error=str(e),
                agent=self.name, action=action,
            ).to_dict()

    @abstractmethod
    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Override this in each agent with actual logic."""
        raise NotImplementedError

    # ── LLM HELPER ────────────────────────────────────────────────────────────

    async def llm_complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1000,
        temperature: float = 0.7,
    ) -> str:
        """Call LLM and return text response. Falls back gracefully."""
        if not self.llm:
            self.logger.warning(f"[{self.name}] LLM not available")
            return ""
        try:
            return await self.llm.complete(
                prompt=prompt, system=system,
                max_tokens=max_tokens, temperature=temperature,
            )
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            return ""

    # ── MEMORY HELPERS ────────────────────────────────────────────────────────

    async def remember(self, key: str, value: Any):
        """Store something in long-term memory."""
        if self.memory:
            try:
                await self.memory.long_term.store(key, value, source=self.name)
            except Exception as e:
                self.logger.debug(f"Memory store failed: {e}")

    async def recall(self, query: str, limit: int = 5) -> List[Any]:
        """Retrieve from long-term memory."""
        if self.memory:
            try:
                return await self.memory.long_term.search(query, limit=limit)
            except Exception as e:
                self.logger.debug(f"Memory recall failed: {e}")
        return []

    # ── PERMISSION CHECK ──────────────────────────────────────────────────────

    async def check_permission(self, action: str, risk: str = "low") -> bool:
        if not self.permission_gate:
            return True
        return await self.permission_gate.check({"type": action, "agent": self.name, "risk": risk})

    # ── STATS & STATUS ────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        calls = self._stats["calls"]
        avg = self._stats["total_duration"] / max(1, calls)
        return {
            "agent": self.name,
            "calls": calls,
            "successes": self._stats["successes"],
            "failures": self._stats["failures"],
            "avg_duration_sec": round(avg, 3),
            "success_rate": round(self._stats["successes"] / max(1, calls), 3),
        }

    def supports(self, action: str) -> bool:
        return action in self.supported_actions

    def ok(self, text: str = "", data: dict = None, actions: list = None) -> dict:
        """Helper to return a success result."""
        return AgentResult(success=True, text=text, data=data or {}, actions=actions or [], agent=self.name).to_dict()

    def fail(self, error: str) -> dict:
        """Helper to return a failure result."""
        return AgentResult(success=False, error=error, agent=self.name).to_dict()

    def __repr__(self):
        return f"<{self.__class__.__name__} calls={self._stats['calls']}>"