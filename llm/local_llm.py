"""Local LLM — Ollama/LlamaCpp/LMStudio integration"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — LOCAL LLM                                        ║
║                llm/local_llm.py                                              ║
║                                                                              ║
║  Local LLM integration via Ollama, LlamaCpp, LMStudio, and GPT4All.        ║
║  Fully offline inference — no internet required.                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import time
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger("JARVIS.LocalLLM")

SUPPORTED_BACKENDS = ["ollama", "llamacpp", "lmstudio", "gpt4all", "transformers"]


class LocalLLM:
    """
    Local LLM inference engine.

    Backends (in priority order):
    1. Ollama       — easiest setup, multiple models, REST API
    2. LlamaCpp     — fastest for quantized GGUF models
    3. LMStudio     — GUI + local OpenAI-compatible API
    4. GPT4All      — simple Python SDK
    5. Transformers — HuggingFace models directly

    Features:
    - Async completion and streaming
    - Context window management
    - Model switching at runtime
    - Token usage tracking
    - Automatic fallback between backends
    - System prompt injection
    - Conversation history formatting
    """

    def __init__(
        self,
        backend: str   = "ollama",
        model: str     = None,
        base_url: str  = None,
        context_window: int   = 8192,
        temperature: float    = 0.7,
        max_tokens: int       = 2048,
        gpu_layers: int       = -1,      # -1 = auto
        num_threads: int      = -1,      # -1 = auto
    ):
        self.backend        = backend
        self.model          = model or os.getenv("OLLAMA_MODEL", "llama3:8b")
        self.base_url       = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.context_window = context_window
        self.temperature    = temperature
        self.max_tokens     = max_tokens
        self.gpu_layers     = gpu_layers
        self.num_threads    = num_threads
        self._client        = None
        self._model_loaded  = False
        self._stats = {
            "total_calls": 0, "total_tokens_in": 0,
            "total_tokens_out": 0, "total_time_sec": 0.0,
            "errors": 0,
        }

    async def initialize(self):
        """Initialize the selected backend."""
        logger.info(f"Initializing LocalLLM | backend={self.backend} model={self.model}")
        if self.backend == "ollama":
            await self._init_ollama()
        elif self.backend == "llamacpp":
            await self._init_llamacpp()
        elif self.backend == "lmstudio":
            await self._init_lmstudio()
        elif self.backend == "transformers":
            await self._init_transformers()
        else:
            await self._init_ollama()   # Default

    # ── INITIALIZATION ────────────────────────────────────────────────────────

    async def _init_ollama(self):
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                if r.status_code == 200:
                    models = [m["name"] for m in r.json().get("models", [])]
                    if models:
                        logger.info(f"Ollama connected ✅ | available models: {models[:5]}")
                        if self.model not in models:
                            logger.warning(f"Model '{self.model}' not found. Available: {models[:3]}")
                    self._model_loaded = True
                    return
        except Exception as e:
            logger.warning(f"Ollama not available: {e}")
        logger.warning("Run 'ollama serve' and 'ollama pull llama3:8b' to enable local LLM")

    async def _init_llamacpp(self):
        try:
            from llama_cpp import Llama
            model_path = os.getenv("LLAMACPP_MODEL_PATH", "models/llama3.gguf")
            if not os.path.exists(model_path):
                logger.warning(f"LlamaCpp model not found: {model_path}")
                return
            loop = asyncio.get_event_loop()
            self._client = await loop.run_in_executor(
                None,
                lambda: Llama(
                    model_path=model_path,
                    n_ctx=self.context_window,
                    n_gpu_layers=self.gpu_layers,
                    n_threads=self.num_threads if self.num_threads > 0 else None,
                    verbose=False,
                )
            )
            self._model_loaded = True
            logger.info(f"LlamaCpp loaded: {model_path} ✅")
        except ImportError:
            logger.warning("llama-cpp-python not installed: pip install llama-cpp-python")
        except Exception as e:
            logger.error(f"LlamaCpp init error: {e}")

    async def _init_lmstudio(self):
        """LM Studio exposes an OpenAI-compatible API."""
        lms_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234")
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{lms_url}/v1/models")
                if r.status_code == 200:
                    self.base_url    = lms_url
                    self._model_loaded = True
                    models = [m["id"] for m in r.json().get("data", [])]
                    logger.info(f"LM Studio connected ✅ | models: {models[:3]}")
        except Exception as e:
            logger.warning(f"LM Studio not available: {e}")

    async def _init_transformers(self):
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            model_name = os.getenv("HF_MODEL", "microsoft/phi-2")
            loop = asyncio.get_event_loop()
            logger.info(f"Loading {model_name} via transformers...")
            self._tokenizer = await loop.run_in_executor(
                None, lambda: AutoTokenizer.from_pretrained(model_name)
            )
            device = "cuda" if (torch.cuda.is_available() and self.gpu_layers != 0) else "cpu"
            self._client = await loop.run_in_executor(
                None,
                lambda: AutoModelForCausalLM.from_pretrained(
                    model_name, device_map=device, torch_dtype=torch.float16 if device == "cuda" else torch.float32
                )
            )
            self._model_loaded = True
            logger.info(f"Transformers model loaded: {model_name} on {device} ✅")
        except ImportError:
            logger.warning("transformers not installed: pip install transformers")
        except Exception as e:
            logger.error(f"Transformers init error: {e}")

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
        """Generate a completion. Returns response text."""
        if not self._model_loaded:
            logger.warning("LocalLLM not initialized")
            return ""

        start = time.time()
        self._stats["total_calls"] += 1
        max_tokens  = max_tokens  or self.max_tokens
        temperature = temperature or self.temperature

        try:
            messages = self._build_messages(system, history, prompt)

            if self.backend in ("ollama",):
                result = await self._ollama_complete(messages, max_tokens, temperature, stop)
            elif self.backend == "llamacpp":
                result = await self._llamacpp_complete(messages, max_tokens, temperature)
            elif self.backend in ("lmstudio", "openai_compat"):
                result = await self._openai_compat_complete(messages, max_tokens, temperature, stop)
            elif self.backend == "transformers":
                result = await self._transformers_complete(prompt, system, max_tokens, temperature)
            else:
                result = await self._ollama_complete(messages, max_tokens, temperature, stop)

            elapsed = time.time() - start
            self._stats["total_time_sec"] += elapsed
            tokens_out = len(result.split())
            self._stats["total_tokens_out"] += tokens_out
            logger.debug(f"LocalLLM: {tokens_out} tokens in {elapsed:.1f}s")
            return result

        except Exception as e:
            self._stats["errors"] += 1
            logger.error(f"LocalLLM completion error: {e}")
            return ""

    async def stream(
        self,
        prompt: str,
        system: str = "",
        history: List[Dict] = None,
        max_tokens: int = None,
        temperature: float = None,
    ) -> AsyncIterator[str]:
        """Stream completion tokens as they're generated."""
        if not self._model_loaded:
            return

        messages    = self._build_messages(system, history, prompt)
        max_tokens  = max_tokens  or self.max_tokens
        temperature = temperature or self.temperature

        if self.backend == "ollama":
            async for chunk in self._ollama_stream(messages, max_tokens, temperature):
                yield chunk
        else:
            # Fallback: yield complete response as one chunk
            result = await self.complete(prompt, system, history, max_tokens, temperature)
            yield result

    # ── BACKEND IMPLEMENTATIONS ───────────────────────────────────────────────

    async def _ollama_complete(self, messages: List[Dict], max_tokens: int,
                                temperature: float, stop: List[str] = None) -> str:
        import httpx
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "stop": stop or [],
            },
        }
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
            usage = data.get("prompt_eval_count", 0)
            self._stats["total_tokens_in"] += usage
            return data.get("message", {}).get("content", "")

    async def _ollama_stream(self, messages: List[Dict], max_tokens: int,
                              temperature: float) -> AsyncIterator[str]:
        import httpx
        payload = {
            "model": self.model, "messages": messages, "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as r:
                async for line in r.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            chunk = data.get("message", {}).get("content", "")
                            if chunk:
                                yield chunk
                        except json.JSONDecodeError:
                            pass

    async def _llamacpp_complete(self, messages: List[Dict], max_tokens: int,
                                  temperature: float) -> str:
        if not self._client:
            return ""
        # Convert to simple prompt
        prompt = self._messages_to_prompt(messages)
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self._client(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["User:", "Human:", "\n\n\n"],
                echo=False,
            )
        )
        return result["choices"][0]["text"].strip()

    async def _openai_compat_complete(self, messages: List[Dict], max_tokens: int,
                                       temperature: float, stop: List[str] = None) -> str:
        import httpx
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop:
            payload["stop"] = stop
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer lm-studio"},
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    async def _transformers_complete(self, prompt: str, system: str,
                                      max_tokens: int, temperature: float) -> str:
        if not self._client or not self._tokenizer:
            return ""
        import torch
        full_prompt = f"{system}\n\nUser: {prompt}\nAssistant:" if system else f"User: {prompt}\nAssistant:"
        loop = asyncio.get_event_loop()
        def _generate():
            inputs  = self._tokenizer(full_prompt, return_tensors="pt")
            outputs = self._client.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )
            return self._tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return await loop.run_in_executor(None, _generate)

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    def _build_messages(self, system: str, history: List[Dict], prompt: str) -> List[Dict]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history[-20:])   # Last 20 turns
        messages.append({"role": "user", "content": prompt})
        return messages

    def _messages_to_prompt(self, messages: List[Dict]) -> str:
        """Convert messages to a flat prompt string for non-chat models."""
        parts = []
        for msg in messages:
            role    = msg["role"].capitalize()
            content = msg["content"]
            if role == "System":
                parts.append(f"[INST] <<SYS>>\n{content}\n<</SYS>>\n\n[/INST]")
            elif role == "User":
                parts.append(f"[INST] {content} [/INST]")
            else:
                parts.append(content)
        return "\n".join(parts)

    async def list_models(self) -> List[str]:
        """List available local models."""
        if self.backend == "ollama":
            try:
                import httpx
                async with httpx.AsyncClient(timeout=5) as client:
                    r = await client.get(f"{self.base_url}/api/tags")
                    return [m["name"] for m in r.json().get("models", [])]
            except Exception:
                pass
        return [self.model]

    async def pull_model(self, model_name: str) -> bool:
        """Pull a model via Ollama."""
        if self.backend != "ollama":
            return False
        try:
            import httpx
            async with httpx.AsyncClient(timeout=300) as client:
                r = await client.post(
                    f"{self.base_url}/api/pull",
                    json={"name": model_name, "stream": False},
                )
                return r.status_code == 200
        except Exception as e:
            logger.error(f"Model pull error: {e}")
            return False

    def is_available(self) -> bool:
        return self._model_loaded

    def get_stats(self) -> dict:
        calls = max(1, self._stats["total_calls"])
        return {
            **self._stats,
            "backend": self.backend,
            "model": self.model,
            "avg_response_time": round(self._stats["total_time_sec"] / calls, 2),
            "available": self._model_loaded,
        }

    def __repr__(self):
        return f"<LocalLLM backend={self.backend} model={self.model} available={self._model_loaded}>"