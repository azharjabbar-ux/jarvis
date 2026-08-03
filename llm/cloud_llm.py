"""Cloud LLM — Claude/GPT-4/Gemini API integration"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — CLOUD LLM                                        ║
║                llm/cloud_llm.py                                              ║
║                                                                              ║
║  Cloud LLM provider integrations: Claude (Anthropic), GPT-4 (OpenAI),      ║
║  Gemini (Google), Groq (ultra-fast). With retry, streaming, cost tracking.  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import os
import time
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger("JARVIS.CloudLLM")

# Model pricing per 1M tokens (approximate, USD)
MODEL_PRICING = {
    "claude-opus-4-8":             {"input": 5.00,  "output": 25.00},
    "claude-opus-4-7":             {"input": 5.00,  "output": 25.00},
    "claude-sonnet-5":             {"input": 3.00,  "output": 15.00},
    "claude-haiku-4-5":            {"input": 1.00,  "output": 5.00},
    "gpt-4-turbo":                 {"input": 10.00, "output": 30.00},
    "gpt-4o":                      {"input": 5.00,  "output": 15.00},
    "gpt-4o-mini":                 {"input": 0.15,  "output": 0.60},
    "gemini-1.5-pro":              {"input": 3.50,  "output": 10.50},
    "gemini-1.5-flash":            {"input": 0.075, "output": 0.30},
    "llama-3.3-70b-versatile":     {"input": 0.59,  "output": 0.79},  # Groq
    "llama-3.1-8b-instant":        {"input": 0.05,  "output": 0.08},  # Groq
    "llama3-70b-8192":             {"input": 0.59,  "output": 0.79},  # Groq (legacy)
    "mixtral-8x7b-32768":          {"input": 0.27,  "output": 0.27},  # Groq (legacy)
}

# Anthropic models that REJECT sampling params (temperature/top_p/top_k) with a 400.
# Opus 4.6+, Sonnet 5, Fable 5 removed them; sending temperature errors the request.
ANTHROPIC_NO_SAMPLING_PREFIXES = (
    "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6",
    "claude-sonnet-5", "claude-sonnet-4-6", "claude-fable-5", "claude-mythos-5",
)


def _anthropic_rejects_temperature(model: str) -> bool:
    return any(model.startswith(p) for p in ANTHROPIC_NO_SAMPLING_PREFIXES)


class CloudLLM:
    """
    Multi-provider cloud LLM client.

    Providers:
    - Anthropic (Claude) — primary, best quality
    - OpenAI (GPT-4/4o)  — fallback
    - Google (Gemini)    — optional
    - Groq               — ultra-fast inference

    Features:
    - Automatic retry with exponential backoff
    - Rate limit handling
    - Streaming support
    - Token + cost tracking
    - Model switching at runtime
    - Response caching (optional)
    - Timeout management
    """

    def __init__(
        self,
        provider: str   = "anthropic",
        model: str      = None,
        temperature: float  = 0.7,
        max_tokens: int     = 4096,
        timeout_sec: float  = 30.0,
        max_retries: int    = 3,
        retry_delay: float  = 2.0,
    ):
        self.provider    = provider
        self.model       = model or self._default_model(provider)
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.timeout     = timeout_sec
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client     = None
        self._available  = False
        self._stats = {
            "total_calls": 0, "total_input_tokens": 0,
            "total_output_tokens": 0, "total_cost_usd": 0.0,
            "total_time_sec": 0.0, "retries": 0, "errors": 0,
        }

    def _default_model(self, provider: str) -> str:
        defaults = {
            "anthropic": "claude-opus-4-8",
            "openai":    "gpt-4o",
            "google":    "gemini-1.5-flash",
            "groq":      "llama-3.3-70b-versatile",
        }
        return defaults.get(provider, "claude-opus-4-8")

    async def initialize(self):
        """Initialize the cloud provider client."""
        initializers = {
            "anthropic": self._init_anthropic,
            "openai":    self._init_openai,
            "google":    self._init_google,
            "groq":      self._init_groq,
        }
        init_fn = initializers.get(self.provider, self._init_anthropic)
        await init_fn()

    async def _init_anthropic(self):
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            logger.warning("ANTHROPIC_API_KEY not set")
            return
        try:
            import anthropic
            self._client   = anthropic.AsyncAnthropic(api_key=api_key)
            self._available = True
            logger.info(f"Anthropic (Claude) connected ✅ | model={self.model}")
        except ImportError:
            logger.warning("anthropic not installed: pip install anthropic")

    async def _init_openai(self):
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            logger.warning("OPENAI_API_KEY not set")
            return
        try:
            import openai
            self._client    = openai.AsyncOpenAI(api_key=api_key)
            self._available = True
            logger.info(f"OpenAI connected ✅ | model={self.model}")
        except ImportError:
            logger.warning("openai not installed: pip install openai")

    async def _init_google(self):
        api_key = os.getenv("GOOGLE_GEMINI_API_KEY", "")
        if not api_key:
            logger.warning("GOOGLE_GEMINI_API_KEY not set")
            return
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self._client    = genai.GenerativeModel(self.model)
            self._available = True
            logger.info(f"Google Gemini connected ✅ | model={self.model}")
        except ImportError:
            logger.warning("google-generativeai not installed")

    async def _init_groq(self):
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            logger.warning("GROQ_API_KEY not set")
            return
        try:
            from groq import AsyncGroq
            self._client    = AsyncGroq(api_key=api_key)
            self._available = True
            logger.info(f"Groq connected ✅ | model={self.model}")
        except ImportError:
            logger.warning("groq not installed: pip install groq")

    # ── COMPLETION ────────────────────────────────────────────────────────────

    async def complete(
        self,
        prompt: str,
        system: str = "",
        history: List[Dict] = None,
        max_tokens: int = None,
        temperature: float = None,
        stop: List[str] = None,
    ) -> str:
        """Generate completion with automatic retry."""
        if not self._available:
            logger.warning(f"CloudLLM ({self.provider}) not available")
            return ""

        start = time.time()
        self._stats["total_calls"] += 1
        max_tokens  = max_tokens  or self.max_tokens
        temperature = temperature or self.temperature

        for attempt in range(self.max_retries + 1):
            try:
                if self.provider == "anthropic":
                    result, usage = await self._anthropic_complete(
                        prompt, system, history, max_tokens, temperature
                    )
                elif self.provider == "openai":
                    result, usage = await self._openai_complete(
                        prompt, system, history, max_tokens, temperature, stop
                    )
                elif self.provider == "google":
                    result, usage = await self._google_complete(
                        prompt, system, max_tokens, temperature
                    )
                elif self.provider == "groq":
                    result, usage = await self._groq_complete(
                        prompt, system, history, max_tokens, temperature
                    )
                else:
                    result, usage = await self._anthropic_complete(
                        prompt, system, history, max_tokens, temperature
                    )

                elapsed = time.time() - start
                self._stats["total_time_sec"]     += elapsed
                self._stats["total_input_tokens"]  += usage.get("input", 0)
                self._stats["total_output_tokens"] += usage.get("output", 0)
                self._update_cost(usage)
                logger.debug(f"CloudLLM {self.provider}: {usage.get('output',0)} tokens in {elapsed:.1f}s")
                return result

            except Exception as e:
                # Don't retry client errors (400 bad request, 401 auth, 402 billing,
                # 403 forbidden, 404) — they will never succeed on retry. Only retry
                # rate limits (429), server errors (5xx), and network failures.
                status = getattr(e, "status_code", None)
                non_retryable = status is not None and 400 <= status < 500 and status != 429
                if non_retryable or attempt >= self.max_retries:
                    self._stats["errors"] += 1
                    logger.error(f"CloudLLM failed ({status or 'error'}): {e}")
                    return ""
                self._stats["retries"] += 1
                wait = self.retry_delay * (2 ** attempt)
                logger.warning(f"CloudLLM retry {attempt+1}/{self.max_retries} after {wait:.1f}s: {e}")
                await asyncio.sleep(wait)

        return ""

    async def stream(
        self,
        prompt: str,
        system: str = "",
        history: List[Dict] = None,
        max_tokens: int = None,
        temperature: float = None,
    ) -> AsyncIterator[str]:
        """Stream completion tokens."""
        if not self._available:
            return
        max_tokens  = max_tokens  or self.max_tokens
        temperature = temperature or self.temperature

        if self.provider == "anthropic":
            async for chunk in self._anthropic_stream(prompt, system, history, max_tokens, temperature):
                yield chunk
        elif self.provider == "openai":
            async for chunk in self._openai_stream(prompt, system, history, max_tokens, temperature):
                yield chunk
        else:
            result = await self.complete(prompt, system, history, max_tokens, temperature)
            yield result

    # ── PROVIDER IMPLEMENTATIONS ──────────────────────────────────────────────

    async def _anthropic_complete(self, prompt, system, history, max_tokens, temperature):
        messages = self._build_messages(history, prompt)
        kwargs   = {
            "model": self.model, "max_tokens": max_tokens,
            "messages": messages,
        }
        # Opus 4.6+/Sonnet 5/Fable 5 reject `temperature` (400); only send it on older models.
        if not _anthropic_rejects_temperature(self.model):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system

        response = await asyncio.wait_for(
            self._client.messages.create(**kwargs),
            timeout=self.timeout,
        )
        text  = response.content[0].text
        usage = {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
        return text, usage

    async def _anthropic_stream(self, prompt, system, history, max_tokens, temperature):
        messages = self._build_messages(history, prompt)
        kwargs   = {
            "model": self.model, "max_tokens": max_tokens,
            "messages": messages, "stream": True,
        }
        if not _anthropic_rejects_temperature(self.model):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system
        async with self._client.messages.stream(**kwargs) as stream:
            async for chunk in stream.text_stream:
                yield chunk

    async def _openai_complete(self, prompt, system, history, max_tokens, temperature, stop):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history[-20:])
        messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
        }
        if stop:
            kwargs["stop"] = stop

        response = await asyncio.wait_for(
            self._client.chat.completions.create(**kwargs),
            timeout=self.timeout,
        )
        text  = response.choices[0].message.content
        usage = {"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens}
        return text, usage

    async def _openai_stream(self, prompt, system, history, max_tokens, temperature):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        stream = await self._client.chat.completions.create(
            model=self.model, messages=messages,
            max_tokens=max_tokens, temperature=temperature, stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async def _google_complete(self, prompt, system, max_tokens, temperature):
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        config      = {"max_output_tokens": max_tokens, "temperature": temperature}
        response    = await asyncio.wait_for(
            self._client.generate_content_async(full_prompt, generation_config=config),
            timeout=self.timeout,
        )
        text  = response.text
        usage = {"input": 0, "output": len(text.split())}  # Gemini doesn't expose tokens easily
        return text, usage

    async def _groq_complete(self, prompt, system, history, max_tokens, temperature):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history[-10:])
        messages.append({"role": "user", "content": prompt})

        response = await asyncio.wait_for(
            self._client.chat.completions.create(
                model=self.model, messages=messages,
                max_tokens=max_tokens, temperature=temperature,
            ),
            timeout=self.timeout,
        )
        text  = response.choices[0].message.content
        usage = {"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens}
        return text, usage

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    def _build_messages(self, history: List[Dict], prompt: str) -> List[Dict]:
        messages = []
        if history:
            for msg in history[-20:]:
                if msg.get("role") in ("user", "assistant"):
                    messages.append(msg)
        messages.append({"role": "user", "content": prompt})
        return messages

    def _update_cost(self, usage: Dict):
        pricing = MODEL_PRICING.get(self.model, {"input": 0, "output": 0})
        cost    = (usage.get("input", 0)  / 1_000_000 * pricing["input"] +
                   usage.get("output", 0) / 1_000_000 * pricing["output"])
        self._stats["total_cost_usd"] += cost

    def switch_model(self, model: str):
        """Switch to a different model at runtime."""
        self.model = model
        logger.info(f"CloudLLM model switched to: {model}")

    def is_available(self) -> bool:
        return self._available

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "provider": self.provider,
            "model": self.model,
            "total_cost_formatted": f"${self._stats['total_cost_usd']:.4f}",
            "available": self._available,
        }

    def __repr__(self):
        return f"<CloudLLM provider={self.provider} model={self.model} available={self._available}>"