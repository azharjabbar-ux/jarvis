"""LLM Router — Smart routing between local and cloud LLMs"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — LLM ROUTER                                       ║
║                llm/llm_router.py                                             ║
║                                                                              ║
║  Intelligent routing between local and cloud LLMs based on task             ║
║  complexity, privacy mode, cost budget, latency targets, and availability.  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger("JARVIS.LLMRouter")


# ── ROUTING RULES ─────────────────────────────────────────────────────────────

# Tasks that should always use local LLM (privacy-sensitive)
LOCAL_ONLY_TASKS = {
    "password_analysis", "personal_data", "private_notes",
    "financial_secrets", "health_records", "vault_operations",
}

# Tasks requiring large model capability
CLOUD_PREFERRED_TASKS = {
    "complex_reasoning", "code_generation", "research_synthesis",
    "creative_writing", "long_form", "multimodal", "fine_analysis",
}

# Fast tasks that don't need cloud
LOCAL_SUFFICIENT_TASKS = {
    "intent_classification", "quick_answer", "sentiment",
    "entity_extraction", "short_completion", "greeting",
    "simple_fact", "weather_summary", "task_add",
}

# Token count thresholds for routing decisions
LOCAL_MAX_TOKENS_THRESHOLD   = 2048    # prompts shorter → local ok
CLOUD_COMPLEXITY_THRESHOLD   = 0.65   # complexity score → prefer cloud
RESPONSE_TIME_BUDGET_SEC     = 3.0    # desired max latency


@dataclass
class RoutingDecision:
    """Record of an LLM routing decision."""
    backend: str                # "local" | "cloud"
    provider: str               # model provider name
    model: str                  # specific model used
    reason: str                 # why this backend was chosen
    estimated_latency: float    # expected response time
    cost_estimate: float        # estimated cost in USD
    timestamp: float = field(default_factory=time.time)
    fallback_used: bool = False


@dataclass
class LLMRequest:
    """A request to the LLM router."""
    prompt: str
    system: str = ""
    history: List[Dict] = field(default_factory=list)
    task_type: str = "general"
    agent: str = ""
    max_tokens: int = 1000
    temperature: float = 0.7
    require_local: bool = False      # force local for privacy
    require_cloud: bool = False      # force cloud for quality
    stream: bool = False
    stop: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMRouter:
    """
    Intelligent LLM routing engine.

    Routing strategy considers:
    1. Privacy mode       — force local if active
    2. Task requirements  — some tasks need cloud capability
    3. Token budget       — short prompts can use local
    4. Complexity score   — complex → cloud, simple → local
    5. Cost budget        — stay within monthly spend limit
    6. Availability       — fall back if primary unavailable
    7. Latency target     — meet response time SLA
    8. Model capability   — vision/multimodal needs specific models

    Fallback chain:
    Cloud[primary] → Cloud[secondary] → Local → Hardcoded response
    """

    def __init__(
        self,
        local_llm=None,
        cloud_llm=None,
        privacy_mode=None,
        prefer_local: bool = False,
        monthly_cost_limit: float = 20.0,
        min_quality_for_cloud: float = 0.5,
    ):
        self.local            = local_llm
        self.cloud            = cloud_llm
        self.privacy_mode     = privacy_mode
        self.prefer_local     = prefer_local
        self.monthly_limit    = monthly_cost_limit
        self.quality_threshold = min_quality_for_cloud
        self._decision_log: List[RoutingDecision] = []
        self._stats = {
            "local_calls": 0, "cloud_calls": 0,
            "fallbacks": 0, "errors": 0,
            "total_calls": 0, "total_cost": 0.0,
        }
        logger.info(f"LLMRouter initialized | prefer_local={prefer_local} budget=${monthly_cost_limit:.2f}/mo")

    # ── MAIN INTERFACE ────────────────────────────────────────────────────────

    async def complete(
        self,
        prompt: str,
        system: str = "",
        history: List[Dict] = None,
        task_type: str = "general",
        agent: str = "",
        max_tokens: int = 1000,
        temperature: float = 0.7,
        require_local: bool = False,
        require_cloud: bool = False,
    ) -> str:
        """Route and execute an LLM completion."""
        req = LLMRequest(
            prompt=prompt, system=system,
            history=history or [], task_type=task_type,
            agent=agent, max_tokens=max_tokens,
            temperature=temperature, require_local=require_local,
            require_cloud=require_cloud,
        )
        return await self._route_and_execute(req)

    async def stream(
        self,
        prompt: str,
        system: str = "",
        history: List[Dict] = None,
        task_type: str = "general",
        max_tokens: int = 1000,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        """Route and stream an LLM completion."""
        req = LLMRequest(
            prompt=prompt, system=system,
            history=history or [], task_type=task_type,
            max_tokens=max_tokens, temperature=temperature,
            stream=True,
        )
        decision = self._make_routing_decision(req)
        self._log_decision(decision, req)

        backend = self.cloud if decision.backend == "cloud" else self.local
        if backend and backend.is_available():
            async for chunk in backend.stream(
                prompt, system, history, max_tokens, temperature
            ):
                yield chunk
        else:
            result = await self._route_and_execute(req)
            yield result

    # ── ROUTING LOGIC ─────────────────────────────────────────────────────────

    async def _route_and_execute(self, req: LLMRequest) -> str:
        """Determine best backend and execute with fallback."""
        self._stats["total_calls"] += 1
        decision = self._make_routing_decision(req)
        self._log_decision(decision, req)

        # Primary execution
        result = await self._execute(req, decision.backend)
        if result:
            return result

        # Fallback
        fallback = "local" if decision.backend == "cloud" else "cloud"
        logger.warning(f"Primary ({decision.backend}) failed — trying {fallback}")
        self._stats["fallbacks"] += 1
        decision.fallback_used = True
        result = await self._execute(req, fallback)
        if result:
            return result

        # Last resort: hardcoded
        self._stats["errors"] += 1
        logger.error("Both LLM backends failed")
        return "I'm having trouble connecting to my language model right now. Please try again in a moment."

    def _make_routing_decision(self, req: LLMRequest) -> RoutingDecision:
        """Core routing logic — returns best backend decision."""

        # ── Forced overrides ──────────────────────────────────────────────────
        if req.require_local:
            return RoutingDecision("local", self._local_provider(),
                                   self._local_model(), "forced local", 1.5, 0.0)

        if req.require_cloud:
            return RoutingDecision("cloud", self._cloud_provider(),
                                   self._cloud_model(), "forced cloud", 2.5,
                                   self._estimate_cost(req, "cloud"))

        # ── Privacy mode → always local ───────────────────────────────────────
        if self._is_privacy_active():
            return RoutingDecision("local", self._local_provider(),
                                   self._local_model(), "privacy mode active", 1.5, 0.0)

        # ── Sensitive task → always local ─────────────────────────────────────
        if req.task_type in LOCAL_ONLY_TASKS:
            return RoutingDecision("local", self._local_provider(),
                                   self._local_model(), f"sensitive task: {req.task_type}", 1.5, 0.0)

        # ── No cloud available → local ────────────────────────────────────────
        if not self.cloud or not self.cloud.is_available():
            return RoutingDecision("local", self._local_provider(),
                                   self._local_model(), "cloud unavailable", 1.5, 0.0)

        # ── No local available → cloud ────────────────────────────────────────
        if not self.local or not self.local.is_available():
            return RoutingDecision("cloud", self._cloud_provider(),
                                   self._cloud_model(), "local unavailable", 2.5,
                                   self._estimate_cost(req, "cloud"))

        # ── Cost budget exceeded → local ──────────────────────────────────────
        monthly_spent = self._get_monthly_cost()
        if monthly_spent >= self.monthly_limit:
            return RoutingDecision("local", self._local_provider(),
                                   self._local_model(), f"budget limit ${self.monthly_limit:.2f}", 1.5, 0.0)

        # ── Simple tasks → local sufficient ──────────────────────────────────
        if req.task_type in LOCAL_SUFFICIENT_TASKS:
            if self.prefer_local or self.local.is_available():
                return RoutingDecision("local", self._local_provider(),
                                       self._local_model(), f"simple task: {req.task_type}", 1.5, 0.0)

        # ── Complex/quality tasks → cloud preferred ────────────────────────────
        if req.task_type in CLOUD_PREFERRED_TASKS:
            return RoutingDecision("cloud", self._cloud_provider(),
                                   self._cloud_model(), f"complex task: {req.task_type}", 2.5,
                                   self._estimate_cost(req, "cloud"))

        # ── Complexity scoring ─────────────────────────────────────────────────
        complexity = self._compute_complexity(req)

        if complexity >= CLOUD_COMPLEXITY_THRESHOLD:
            return RoutingDecision("cloud", self._cloud_provider(),
                                   self._cloud_model(),
                                   f"complexity={complexity:.2f} ≥ {CLOUD_COMPLEXITY_THRESHOLD}", 2.5,
                                   self._estimate_cost(req, "cloud"))

        # ── Short prompt → local is fine ─────────────────────────────────────
        token_estimate = len(req.prompt.split()) + len(" ".join(
            m.get("content", "") for m in req.history
        ).split())
        if token_estimate < LOCAL_MAX_TOKENS_THRESHOLD:
            if self.prefer_local:
                return RoutingDecision("local", self._local_provider(),
                                       self._local_model(), f"short prompt + prefer_local", 1.5, 0.0)

        # ── Default: cloud for best quality ──────────────────────────────────
        reason = "default: cloud for quality"
        if self.prefer_local:
            return RoutingDecision("local", self._local_provider(),
                                   self._local_model(), "prefer_local setting", 1.5, 0.0)

        return RoutingDecision("cloud", self._cloud_provider(), self._cloud_model(),
                               reason, 2.5, self._estimate_cost(req, "cloud"))

    def _compute_complexity(self, req: LLMRequest) -> float:
        """Score task complexity from 0 (trivial) to 1 (expert level)."""
        score = 0.0
        words = len(req.prompt.split())

        # Length-based
        if words > 500:   score += 0.3
        elif words > 200: score += 0.15
        elif words > 50:  score += 0.05

        # Content-based
        complexity_signals = [
            "analyze", "compare", "synthesize", "evaluate", "explain why",
            "step by step", "in depth", "comprehensive", "detailed analysis",
            "code", "algorithm", "architecture", "design pattern",
        ]
        text_lower = req.prompt.lower()
        matches = sum(1 for s in complexity_signals if s in text_lower)
        score += min(0.4, matches * 0.08)

        # History depth
        if len(req.history) > 10:
            score += 0.15
        elif len(req.history) > 4:
            score += 0.05

        # Agent type
        agent_complexity = {
            "coding": 0.3, "research": 0.25, "legal": 0.3,
            "email": 0.1, "calendar": 0.05, "health": 0.1,
        }
        score += agent_complexity.get(req.agent, 0.1)

        # High max_tokens → complex output expected
        if req.max_tokens > 2000: score += 0.2
        elif req.max_tokens > 1000: score += 0.1

        return min(1.0, score)

    # ── EXECUTION ─────────────────────────────────────────────────────────────

    async def _execute(self, req: LLMRequest, backend: str) -> str:
        """Execute on specified backend."""
        if backend == "cloud" and self.cloud and self.cloud.is_available():
            self._stats["cloud_calls"] += 1
            result = await self.cloud.complete(
                req.prompt, req.system, req.history,
                req.max_tokens, req.temperature, req.stop or None,
            )
            self._stats["total_cost"] += self.cloud._stats.get("total_cost_usd", 0)
            return result

        if backend == "local" and self.local and self.local.is_available():
            self._stats["local_calls"] += 1
            return await self.local.complete(
                req.prompt, req.system, req.history,
                req.max_tokens, req.temperature, req.stop or None,
            )

        return ""

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _is_privacy_active(self) -> bool:
        return self.privacy_mode is not None and self.privacy_mode.is_active()

    def _cloud_provider(self) -> str:
        return getattr(self.cloud, "provider", "cloud") if self.cloud else "none"

    def _cloud_model(self) -> str:
        return getattr(self.cloud, "model", "unknown") if self.cloud else "none"

    def _local_provider(self) -> str:
        return getattr(self.local, "backend", "local") if self.local else "none"

    def _local_model(self) -> str:
        return getattr(self.local, "model", "unknown") if self.local else "none"

    def _estimate_cost(self, req: LLMRequest, backend: str) -> float:
        if backend != "cloud" or not self.cloud:
            return 0.0
        tokens_in  = len(req.prompt.split()) + sum(len(m.get("content","").split()) for m in req.history)
        tokens_out = req.max_tokens
        from llm.cloud_llm import MODEL_PRICING
        pricing    = MODEL_PRICING.get(self._cloud_model(), {"input": 3.0, "output": 15.0})
        return round((tokens_in / 1_000_000) * pricing["input"] + (tokens_out / 1_000_000) * pricing["output"], 6)

    def _get_monthly_cost(self) -> float:
        return self._stats.get("total_cost", 0.0)

    def _log_decision(self, decision: RoutingDecision, req: LLMRequest):
        self._decision_log.append(decision)
        if len(self._decision_log) > 500:
            self._decision_log = self._decision_log[-400:]
        logger.debug(f"Route → {decision.backend}/{decision.model} | reason: {decision.reason}")

    # ── RUNTIME CONTROL ───────────────────────────────────────────────────────

    def set_prefer_local(self, prefer: bool):
        self.prefer_local = prefer
        logger.info(f"prefer_local = {prefer}")

    def set_budget(self, monthly_limit: float):
        self.monthly_limit = monthly_limit
        logger.info(f"Monthly LLM budget = ${monthly_limit:.2f}")

    def force_backend(self, backend: str):
        """Force all calls to a specific backend (for testing)."""
        if backend == "local":
            self.prefer_local = True
        elif backend == "cloud":
            self.prefer_local = False

    # ── ANALYTICS ─────────────────────────────────────────────────────────────

    def get_routing_analytics(self) -> Dict:
        if not self._decision_log:
            return {"decisions": 0}
        total = len(self._decision_log)
        cloud_pct = sum(1 for d in self._decision_log if d.backend == "cloud") / total * 100
        reasons   = {}
        for d in self._decision_log:
            key = d.reason.split(":")[0].strip()
            reasons[key] = reasons.get(key, 0) + 1
        return {
            "total_decisions": total,
            "cloud_pct": round(cloud_pct, 1),
            "local_pct": round(100 - cloud_pct, 1),
            "top_reasons": sorted(reasons.items(), key=lambda x: -x[1])[:5],
            "fallback_rate": round(sum(1 for d in self._decision_log if d.fallback_used) / max(1, total) * 100, 1),
        }

    def get_stats(self) -> dict:
        total = max(1, self._stats["total_calls"])
        return {
            **self._stats,
            "local_pct":    round(self._stats["local_calls"] / total * 100, 1),
            "cloud_pct":    round(self._stats["cloud_calls"] / total * 100, 1),
            "fallback_rate": round(self._stats["fallbacks"] / total * 100, 1),
            "total_cost_formatted": f"${self._stats['total_cost']:.4f}",
            "prefer_local": self.prefer_local,
            "budget_remaining": f"${max(0, self.monthly_limit - self._stats['total_cost']):.2f}",
        }

    def __repr__(self):
        return (f"<LLMRouter local={self._local_model()} cloud={self._cloud_model()} "
                f"calls={self._stats['total_calls']} prefer_local={self.prefer_local}>")