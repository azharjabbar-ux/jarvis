"""Agent LLM Bridge — Standardized agent↔LLM interface"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — AGENT ↔ LLM BRIDGE                               ║
║                llm/agent_llm_bridge.py                                       ║
║                                                                              ║
║  Standardized interface between all JARVIS agents and the LLM layer.        ║
║  Handles prompt construction, context injection, response parsing,           ║
║  tool use, structured outputs, and agent-specific model selection.           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Type

logger = logging.getLogger("JARVIS.AgentLLMBridge")


# ── TOOL DEFINITION ───────────────────────────────────────────────────────────

@dataclass
class ToolDefinition:
    """A tool that an LLM can call."""
    name: str
    description: str
    parameters: Dict[str, Any]             # JSON Schema
    handler: Callable                       # async function to call
    requires_confirmation: bool = False

    def to_anthropic_tool(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_openai_tool(self) -> Dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ── AGENT RESPONSE ────────────────────────────────────────────────────────────

@dataclass
class AgentLLMResponse:
    """Structured response from an agent LLM call."""
    text: str                              # Final text to display/speak
    thinking: str = ""                    # Chain-of-thought (hidden from user)
    tool_calls: List[Dict] = field(default_factory=list)   # Tools called
    tool_results: List[Dict] = field(default_factory=list) # Tool results
    structured_data: Optional[Dict] = None   # Parsed structured output
    confidence: float = 1.0
    model_used: str = ""
    tokens_used: int = 0
    latency_sec: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_tool_call(self) -> bool:
        return len(self.tool_calls) > 0


# ── AGENT LLM BRIDGE ──────────────────────────────────────────────────────────

class AgentLLMBridge:
    """
    Unified interface between JARVIS agents and the LLM infrastructure.

    Responsibilities:
    1. Build agent-aware system prompts (agent role + user context + memory)
    2. Manage conversation history per agent
    3. Handle tool/function calling (Anthropic tool_use, OpenAI functions)
    4. Parse structured outputs (JSON mode)
    5. Inject few-shot examples for specific tasks
    6. Route to appropriate model per agent
    7. Handle streaming responses
    8. Track per-agent usage stats
    """

    def __init__(self, llm_router=None, memory=None, prompt_builder=None):
        self.router     = llm_router
        self.memory     = memory
        self.prompts    = prompt_builder
        self._tools: Dict[str, ToolDefinition] = {}
        self._agent_histories: Dict[str, List[Dict]] = {}
        self._agent_stats: Dict[str, Dict] = {}
        self._max_history_turns = 20
        logger.info("AgentLLMBridge initialized")

    # ── MAIN CALL METHOD ──────────────────────────────────────────────────────

    async def call(
        self,
        agent: str,
        prompt: str,
        task_type: str = "general",
        emotion: str = "neutral",
        use_tools: bool = False,
        tools: List[ToolDefinition] = None,
        expect_json: bool = False,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        include_memory: bool = True,
        stream: bool = False,
        images: List = None,
    ) -> AgentLLMResponse:
        """
        Make an LLM call on behalf of an agent.

        Args:
            agent:          Agent name (e.g., "coding", "research")
            prompt:         The user's request / task
            task_type:      Task category for routing and prompts
            emotion:        User's current emotion (for tone adaptation)
            use_tools:      Enable function/tool calling
            tools:          List of available tools
            expect_json:    Parse response as JSON
            max_tokens:     Maximum response length
            temperature:    Sampling temperature
            include_memory: Inject relevant memories into context
            stream:         Stream response tokens
            images:         Images for multimodal calls

        Returns:
            AgentLLMResponse with text, tool calls, and metadata
        """
        start = time.time()
        self._init_agent_stats(agent)

        # Build system prompt
        system = await self._build_system_prompt(agent, emotion, include_memory, prompt)

        # Get conversation history
        history = self._get_history(agent)

        # Build enhanced prompt
        enhanced_prompt = await self._enhance_prompt(agent, prompt, task_type, expect_json)

        # Vision call if images provided
        if images and hasattr(self.router, 'multimodal'):
            return await self._multimodal_call(agent, enhanced_prompt, system, images, max_tokens)

        # Tool-enabled call
        if use_tools and tools:
            return await self._tool_call(agent, enhanced_prompt, system, history, tools, max_tokens, temperature)

        # Standard call
        if stream:
            return self._stream_call(agent, enhanced_prompt, system, history, max_tokens, temperature)

        result = await self.router.complete(
            prompt=enhanced_prompt,
            system=system,
            history=history,
            task_type=task_type,
            agent=agent,
            max_tokens=max_tokens,
            temperature=temperature,
        ) if self.router else ""

        # Parse JSON if requested
        structured = None
        if expect_json:
            structured = self._parse_json(result)
            if structured:
                result = self._json_to_text(structured)

        # Update history
        self._update_history(agent, prompt, result)

        # Update stats
        elapsed = time.time() - start
        self._agent_stats[agent]["calls"] += 1
        self._agent_stats[agent]["total_time"] += elapsed

        return AgentLLMResponse(
            text=result,
            structured_data=structured,
            model_used=self._get_model_name(),
            latency_sec=round(elapsed, 2),
        )

    async def stream_call(
        self,
        agent: str,
        prompt: str,
        task_type: str = "general",
        emotion: str = "neutral",
        max_tokens: int = 1000,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        """Stream an agent LLM call."""
        system  = await self._build_system_prompt(agent, emotion, True, prompt)
        history = self._get_history(agent)

        if self.router:
            full_response = ""
            async for chunk in self.router.stream(
                prompt, system, history, task_type, max_tokens, temperature
            ):
                full_response += chunk
                yield chunk
            self._update_history(agent, prompt, full_response)

    # ── TOOL CALLING ──────────────────────────────────────────────────────────

    async def _tool_call(
        self,
        agent: str,
        prompt: str,
        system: str,
        history: List[Dict],
        tools: List[ToolDefinition],
        max_tokens: int,
        temperature: float,
    ) -> AgentLLMResponse:
        """Execute an LLM call with tool use (Anthropic function calling)."""
        tool_calls   = []
        tool_results = []

        # Try Anthropic tool use first
        if self.router and self.router.cloud and self.router.cloud.provider == "anthropic":
            try:
                import anthropic
                client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
                messages = list(history) + [{"role": "user", "content": prompt}]
                anthr_tools = [t.to_anthropic_tool() for t in tools]

                response = await client.messages.create(
                    model=self.router.cloud.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=messages,
                    tools=anthr_tools,
                )

                # Process tool use blocks
                for block in response.content:
                    if block.type == "tool_use":
                        tool_def = next((t for t in tools if t.name == block.name), None)
                        if tool_def:
                            tool_calls.append({"name": block.name, "input": block.input})
                            try:
                                result = await tool_def.handler(**block.input)
                                tool_results.append({"tool": block.name, "result": result})
                            except Exception as e:
                                tool_results.append({"tool": block.name, "error": str(e)})

                # Get final response after tool results
                if tool_results:
                    final_messages = messages + [
                        {"role": "assistant", "content": response.content},
                        {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": response.content[0].id,
                             "content": json.dumps(tool_results[0]["result"])}
                        ]},
                    ]
                    final = await client.messages.create(
                        model=self.router.cloud.model,
                        max_tokens=max_tokens,
                        system=system,
                        messages=final_messages,
                    )
                    text = final.content[0].text
                else:
                    text = next((b.text for b in response.content if hasattr(b, "text")), "")

                return AgentLLMResponse(
                    text=text,
                    tool_calls=tool_calls,
                    tool_results=tool_results,
                    model_used=self.router.cloud.model,
                )
            except Exception as e:
                logger.warning(f"Tool call error: {e}")

        # Fallback: prompt-based tool simulation
        tools_desc  = "\n".join([f"- {t.name}: {t.description}" for t in tools])
        tool_prompt = f"{prompt}\n\nAvailable tools:\n{tools_desc}\n\nIf you need to use a tool, specify: USE_TOOL: tool_name(args)"
        result      = await self.router.complete(tool_prompt, system, history, max_tokens, temperature) if self.router else ""
        return AgentLLMResponse(text=result, tool_calls=tool_calls, model_used=self._get_model_name())

    # ── STRUCTURED OUTPUT ─────────────────────────────────────────────────────

    async def call_json(
        self,
        agent: str,
        prompt: str,
        output_schema: Dict,
        max_tokens: int = 800,
        **kwargs,
    ) -> Optional[Dict]:
        """Make an LLM call expecting JSON output matching schema."""
        schema_str = json.dumps(output_schema, indent=2)
        json_prompt = (f"{prompt}\n\n"
                       f"Respond ONLY with valid JSON matching this schema (no markdown, no explanation):\n"
                       f"{schema_str}")

        response = await self.call(
            agent=agent, prompt=json_prompt,
            expect_json=True, max_tokens=max_tokens, **kwargs
        )
        return response.structured_data

    async def classify(
        self,
        agent: str,
        text: str,
        labels: List[str],
        multi_label: bool = False,
    ) -> Dict[str, float]:
        """Classify text into categories using LLM."""
        label_list = ", ".join(labels)
        prompt = (f"Classify this text into {'one or more of' if multi_label else 'exactly one of'} "
                  f"these categories: {label_list}\n\n"
                  f"Text: {text}\n\n"
                  f"Respond with JSON: {{\"label\": \"chosen_label\", \"confidence\": 0.0-1.0}}")

        result = await self.call(agent=agent, prompt=prompt, expect_json=True, max_tokens=100)
        if result.structured_data:
            return result.structured_data
        return {"label": labels[0], "confidence": 0.5}

    async def extract_entities(self, agent: str, text: str, entity_types: List[str]) -> Dict:
        """Extract named entities from text."""
        schema = {k: "extracted value or null" for k in entity_types}
        prompt = (f"Extract these entities from the text: {entity_types}\n\n"
                  f"Text: {text}\n\n"
                  f"Return JSON with extracted values (null if not found):\n{json.dumps(schema)}")
        result = await self.call(agent=agent, prompt=prompt, expect_json=True, max_tokens=300)
        return result.structured_data or {}

    # ── TOOL REGISTRY ─────────────────────────────────────────────────────────

    def register_tool(self, tool: ToolDefinition):
        """Register a tool for function calling."""
        self._tools[tool.name] = tool
        logger.debug(f"Tool registered: {tool.name}")

    def register_tools(self, tools: List[ToolDefinition]):
        for tool in tools:
            self.register_tool(tool)

    def get_tools_for_agent(self, agent: str) -> List[ToolDefinition]:
        """Get relevant tools for a specific agent."""
        agent_tools = {
            "coding":     ["run_code", "search_files", "git_push"],
            "research":   ["web_search", "wikipedia"],
            "automation": ["open_app", "click", "type"],
            "calendar":   ["add_event", "get_events"],
            "email":      ["send_email", "get_emails"],
        }
        tool_names = agent_tools.get(agent, [])
        return [self._tools[t] for t in tool_names if t in self._tools]

    # ── HISTORY MANAGEMENT ────────────────────────────────────────────────────

    def _get_history(self, agent: str) -> List[Dict]:
        return self._agent_histories.get(agent, [])

    def _update_history(self, agent: str, user: str, assistant: str):
        if agent not in self._agent_histories:
            self._agent_histories[agent] = []
        hist = self._agent_histories[agent]
        hist.append({"role": "user", "content": user})
        hist.append({"role": "assistant", "content": assistant})
        # Keep rolling window
        if len(hist) > self._max_history_turns * 2:
            self._agent_histories[agent] = hist[-(self._max_history_turns * 2):]

    def clear_history(self, agent: str = None):
        if agent:
            self._agent_histories.pop(agent, None)
        else:
            self._agent_histories.clear()
        logger.debug(f"Cleared history for: {agent or 'all agents'}")

    # ── PROMPT BUILDING ───────────────────────────────────────────────────────

    async def _build_system_prompt(
        self, agent: str, emotion: str, include_memory: bool, prompt: str
    ) -> str:
        if not self.prompts:
            from llm.prompt_templates import JARVIS_BASE_SYSTEM, AGENT_PROMPTS
            base   = JARVIS_BASE_SYSTEM
            agent_prompt = AGENT_PROMPTS.get(agent, "")
            return f"{base}\n\n{agent_prompt}" if agent_prompt else base

        user_profile = ""
        context      = ""

        if include_memory and self.memory:
            try:
                user_profile = self.prompts.build_context_for_prompt() if hasattr(self.prompts, 'build_context_for_prompt') else ""
                memories     = await self.memory.recall(prompt[:100], limit=3)
                if memories:
                    context  = "Relevant memories: " + " | ".join(memories[:3])
            except Exception as e:
                logger.debug(f"Memory context error: {e}")

        return self.prompts.build_system_prompt(
            agent=agent, emotion=emotion,
            user_profile=user_profile, context=context,
        )

    async def _enhance_prompt(self, agent: str, prompt: str, task_type: str, expect_json: bool) -> str:
        enhanced = prompt
        if expect_json and "json" not in prompt.lower():
            enhanced += "\n\nRespond with valid JSON only."
        return enhanced

    # ── MULTIMODAL ────────────────────────────────────────────────────────────

    async def _multimodal_call(self, agent: str, prompt: str, system: str,
                                images: List, max_tokens: int) -> AgentLLMResponse:
        if hasattr(self.router, 'multimodal') and self.router.multimodal:
            result = await self.router.multimodal.analyze(images, prompt, system=system, max_tokens=max_tokens)
            return AgentLLMResponse(
                text=result.text, model_used=result.model,
                tokens_used=result.input_tokens + result.output_tokens,
                latency_sec=result.processing_time,
            )
        return AgentLLMResponse(text="Vision not available.", model_used="none")

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _parse_json(self, text: str) -> Optional[Dict]:
        """Extract and parse JSON from LLM response."""
        if not text:
            return None
        # Try direct parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass
        # Extract from markdown code block
        matches = re.findall(r"```(?:json)?\n?([\s\S]*?)\n?```", text)
        for m in matches:
            try:
                return json.loads(m.strip())
            except json.JSONDecodeError:
                pass
        # Find first { ... } block
        brace_match = re.search(r"\{[\s\S]*\}", text)
        if brace_match:
            try:
                return json.loads(brace_match.group())
            except json.JSONDecodeError:
                pass
        return None

    def _json_to_text(self, data: Dict) -> str:
        """Convert structured JSON to human-readable text."""
        if "text" in data:
            return data["text"]
        if "message" in data:
            return data["message"]
        if "result" in data:
            return str(data["result"])
        return json.dumps(data, indent=2)

    def _get_model_name(self) -> str:
        if self.router:
            if hasattr(self.router, 'cloud') and self.router.cloud:
                return self.router.cloud.model
            if hasattr(self.router, 'local') and self.router.local:
                return self.router.local.model
        return "unknown"

    def _init_agent_stats(self, agent: str):
        if agent not in self._agent_stats:
            self._agent_stats[agent] = {"calls": 0, "errors": 0, "total_time": 0.0}

    # ── STATS ─────────────────────────────────────────────────────────────────

    def get_agent_stats(self, agent: str = None) -> Dict:
        if agent:
            return self._agent_stats.get(agent, {})
        return self._agent_stats

    def get_history_length(self, agent: str) -> int:
        return len(self._agent_histories.get(agent, []))

    def get_registered_tools(self) -> List[str]:
        return list(self._tools.keys())

    def __repr__(self):
        agents   = len(self._agent_stats)
        tools    = len(self._tools)
        hist_len = sum(len(h) for h in self._agent_histories.values())
        return f"<AgentLLMBridge agents={agents} tools={tools} history_turns={hist_len//2}>"

import os