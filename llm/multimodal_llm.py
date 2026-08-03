"""Multimodal LLM — Vision + text combined model calls"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — MULTIMODAL LLM                                   ║
║                llm/multimodal_llm.py                                         ║
║                                                                              ║
║  Vision + text reasoning using Claude Vision, GPT-4 Vision, Gemini Pro     ║
║  Vision, and local LLaVA. Analyze images, screenshots, documents, charts.  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import base64
import io
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("JARVIS.MultimodalLLM")


@dataclass
class VisionRequest:
    """A multimodal request with image(s) and text."""
    prompt: str
    images: List[Union[str, bytes]]   # file paths or raw bytes
    system: str = ""
    task_type: str = "describe"       # describe | analyze | ocr | compare | detect | code
    detail: str = "auto"              # low | high | auto (controls token cost)
    max_tokens: int = 1000
    temperature: float = 0.3          # lower = more deterministic for vision
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VisionResult:
    """Result from a multimodal LLM call."""
    text: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    processing_time: float = 0.0
    image_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultimodalLLM:
    """
    Vision-language model interface for JARVIS.

    Capabilities:
    - Screenshot analysis (what's on screen, UI understanding)
    - Document / PDF understanding (charts, tables, diagrams)
    - Image description and question answering
    - OCR from images (when Tesseract isn't available)
    - Code/diagram extraction from screenshots
    - Multi-image comparison
    - Face/object detection descriptions
    - Medical/technical image analysis

    Backends (in priority order):
    1. Claude Vision   (claude-3-sonnet/opus — best quality)
    2. GPT-4 Vision    (gpt-4o — fast, good quality)
    3. Gemini Vision   (gemini-1.5-pro — long context, multiframe)
    4. LLaVA (local)   (llava:13b via Ollama — offline)
    5. BLIP-2 (local)  (HuggingFace — offline)
    """

    def __init__(
        self,
        provider: str   = "auto",
        model: str      = None,
        max_image_size: int = 5 * 1024 * 1024,  # 5MB
        privacy_mode    = None,
    ):
        self.provider       = provider
        self.model          = model
        self.max_image_size = max_image_size
        self.privacy_mode   = privacy_mode
        self._available_backends: List[str] = []
        self._stats = {
            "calls": 0, "images_processed": 0,
            "errors": 0, "total_time": 0.0
        }

    async def initialize(self):
        """Detect available vision backends."""
        self._available_backends = await self._detect_backends()
        primary = self._available_backends[0] if self._available_backends else "none"
        logger.info(f"MultimodalLLM ready | backends={self._available_backends} primary={primary}")

    async def _detect_backends(self) -> List[str]:
        available = []
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                available.append("claude_vision")
            except ImportError:
                pass
        if os.getenv("OPENAI_API_KEY"):
            try:
                import openai
                available.append("gpt4_vision")
            except ImportError:
                pass
        if os.getenv("GOOGLE_GEMINI_API_KEY"):
            try:
                import google.generativeai
                available.append("gemini_vision")
            except ImportError:
                pass
        # Check for local LLaVA via Ollama
        try:
            import httpx
            async with httpx.AsyncClient(timeout=3) as client:
                r = await client.get("http://localhost:11434/api/tags")
                if r.status_code == 200:
                    models = [m["name"] for m in r.json().get("models", [])]
                    if any("llava" in m.lower() for m in models):
                        available.append("llava_local")
        except Exception:
            pass
        return available

    def is_available(self) -> bool:
        return len(self._available_backends) > 0

    # ── MAIN INTERFACE ────────────────────────────────────────────────────────

    async def analyze(
        self,
        images: Union[str, bytes, List],
        prompt: str,
        task_type: str = "describe",
        system: str = "",
        max_tokens: int = 1000,
        detail: str = "auto",
    ) -> VisionResult:
        """
        Analyze image(s) with a text prompt.

        Args:
            images:    File path(s), URL(s), or raw bytes
            prompt:    What to ask about the image(s)
            task_type: describe | analyze | ocr | compare | detect | code
            system:    System instructions
            max_tokens: Max response length
            detail:    "low" (fast/cheap) | "high" (detailed) | "auto"

        Returns:
            VisionResult with text analysis
        """
        if not isinstance(images, list):
            images = [images]

        self._stats["calls"] += 1
        self._stats["images_processed"] += len(images)
        start = time.time()

        # Privacy guard — don't send screens to cloud when privacy active
        if self.privacy_mode and self.privacy_mode.is_active():
            backends = [b for b in self._available_backends if "local" in b]
        else:
            backends = self._available_backends

        if not backends:
            return VisionResult(
                text="Vision analysis unavailable — no vision model configured.",
                image_count=len(images),
            )

        req = VisionRequest(
            prompt=self._enhance_prompt(prompt, task_type),
            images=images,
            system=system or self._get_task_system(task_type),
            task_type=task_type,
            detail=detail,
            max_tokens=max_tokens,
        )

        result = None
        for backend in backends:
            try:
                result = await self._execute(backend, req)
                if result and result.text:
                    break
            except Exception as e:
                logger.warning(f"Vision backend {backend} failed: {e}")
                continue

        if not result:
            self._stats["errors"] += 1
            result = VisionResult(text="Could not analyze image.", image_count=len(images))

        result.processing_time = round(time.time() - start, 2)
        self._stats["total_time"] += result.processing_time
        return result

    # ── CONVENIENCE METHODS ───────────────────────────────────────────────────

    async def describe_image(self, image: Union[str, bytes], detail: str = "auto") -> str:
        result = await self.analyze(image, "Describe this image in detail.", detail=detail)
        return result.text

    async def analyze_screenshot(self, screenshot: Union[str, bytes]) -> str:
        """Understand what's visible on screen."""
        result = await self.analyze(
            screenshot,
            "What application is open? What is the user doing? What are the main UI elements visible?",
            task_type="analyze",
            detail="low",
        )
        return result.text

    async def extract_text_from_image(self, image: Union[str, bytes]) -> str:
        """OCR via vision model."""
        result = await self.analyze(
            image,
            "Extract ALL text visible in this image. Preserve formatting. Return only the extracted text.",
            task_type="ocr",
            detail="high",
        )
        return result.text

    async def read_chart(self, image: Union[str, bytes]) -> str:
        """Interpret data visualizations."""
        result = await self.analyze(
            image,
            "Analyze this chart/graph: what type is it, what data does it show, what are the key trends or insights?",
            task_type="analyze",
        )
        return result.text

    async def extract_code_from_screenshot(self, screenshot: Union[str, bytes]) -> str:
        """Extract and clean up code visible in a screenshot."""
        result = await self.analyze(
            screenshot,
            "Extract the code from this screenshot. Return only the code, properly formatted, without explanation.",
            task_type="code",
            detail="high",
        )
        return result.text

    async def compare_images(self, image1: Union[str, bytes], image2: Union[str, bytes],
                              question: str = "What are the main differences?") -> str:
        """Compare two images."""
        result = await self.analyze(
            [image1, image2],
            question,
            task_type="compare",
        )
        return result.text

    async def answer_about_image(self, image: Union[str, bytes], question: str) -> str:
        """Answer a specific question about an image."""
        result = await self.analyze(image, question, task_type="analyze")
        return result.text

    async def detect_objects(self, image: Union[str, bytes]) -> str:
        """List objects, people, and elements in image."""
        result = await self.analyze(
            image,
            "List all objects, people, text, and notable elements visible in this image.",
            task_type="detect",
        )
        return result.text

    async def analyze_document(self, image: Union[str, bytes]) -> str:
        """Understand a document image (invoice, form, letter)."""
        result = await self.analyze(
            image,
            "Analyze this document: what type is it, who is it from/to, what are the key fields and values?",
            task_type="analyze",
            detail="high",
            max_tokens=2000,
        )
        return result.text

    # ── BACKEND EXECUTIONS ────────────────────────────────────────────────────

    async def _execute(self, backend: str, req: VisionRequest) -> Optional[VisionResult]:
        handlers = {
            "claude_vision": self._claude_vision,
            "gpt4_vision":   self._gpt4_vision,
            "gemini_vision": self._gemini_vision,
            "llava_local":   self._llava_vision,
        }
        handler = handlers.get(backend)
        if not handler:
            return None
        return await handler(req)

    async def _claude_vision(self, req: VisionRequest) -> VisionResult:
        import anthropic
        client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        content = []

        for img in req.images[:20]:   # Claude Vision supports up to 20 images
            img_data, media_type = await self._prepare_image(img)
            if img_data:
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": img_data,
                    },
                })
        content.append({"type": "text", "text": req.prompt})

        model   = self.model or "claude-opus-4-5"
        kwargs  = {
            "model": model,
            "max_tokens": req.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if req.system:
            kwargs["system"] = req.system

        response = await client.messages.create(**kwargs)
        return VisionResult(
            text=response.content[0].text,
            model=model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            image_count=len(req.images),
        )

    async def _gpt4_vision(self, req: VisionRequest) -> VisionResult:
        import openai
        client   = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        content  = []
        detail   = req.detail if req.detail != "auto" else "low"

        for img in req.images[:4]:   # GPT-4V supports up to 4 images
            img_data, media_type = await self._prepare_image(img)
            if img_data:
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{img_data}",
                        "detail": detail,
                    },
                })
        content.append({"type": "text", "text": req.prompt})

        messages = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": content})

        model    = self.model or "gpt-4o"
        response = await client.chat.completions.create(
            model=model, messages=messages,
            max_tokens=req.max_tokens, temperature=req.temperature,
        )
        return VisionResult(
            text=response.choices[0].message.content,
            model=model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            image_count=len(req.images),
        )

    async def _gemini_vision(self, req: VisionRequest) -> VisionResult:
        import google.generativeai as genai
        from PIL import Image as PILImage

        genai.configure(api_key=os.getenv("GOOGLE_GEMINI_API_KEY"))
        model   = genai.GenerativeModel(self.model or "gemini-1.5-flash")
        parts   = []

        for img in req.images:
            img_data, _ = await self._prepare_image(img, as_bytes=True)
            if img_data:
                pil_image = PILImage.open(io.BytesIO(img_data))
                parts.append(pil_image)

        parts.append(req.prompt)
        loop     = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, lambda: model.generate_content(parts)
        )
        return VisionResult(
            text=response.text,
            model=self.model or "gemini-1.5-flash",
            image_count=len(req.images),
        )

    async def _llava_vision(self, req: VisionRequest) -> VisionResult:
        """Use LLaVA via Ollama for local vision inference."""
        import httpx
        images_b64 = []
        for img in req.images[:1]:   # LLaVA typically one image
            img_data, _ = await self._prepare_image(img)
            if img_data:
                images_b64.append(img_data)

        llava_model = "llava:13b"
        payload = {
            "model": llava_model,
            "prompt": req.prompt,
            "images": images_b64,
            "stream": False,
            "options": {"temperature": req.temperature, "num_predict": req.max_tokens},
        }
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post("http://localhost:11434/api/generate", json=payload)
            r.raise_for_status()
            text = r.json().get("response", "")
        return VisionResult(text=text, model=llava_model, image_count=len(req.images))

    # ── IMAGE PREPROCESSING ───────────────────────────────────────────────────

    async def _prepare_image(
        self, image: Union[str, bytes], as_bytes: bool = False
    ) -> Tuple[Optional[str], str]:
        """Convert image to base64 + detect media type."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self._prepare_image_sync(image, as_bytes))

    def _prepare_image_sync(
        self, image: Union[str, bytes], as_bytes: bool = False
    ) -> Tuple[Optional[Union[str, bytes]], str]:
        try:
            # File path
            if isinstance(image, str) and os.path.exists(image):
                with open(image, "rb") as f:
                    raw = f.read()
                ext = Path(image).suffix.lower()
            # URL
            elif isinstance(image, str) and image.startswith("http"):
                import urllib.request
                with urllib.request.urlopen(image, timeout=10) as r:
                    raw = r.read()
                    content_type = r.headers.get("Content-Type", "image/jpeg")
                    ext = "." + content_type.split("/")[-1].split(";")[0]
            # Bytes
            elif isinstance(image, bytes):
                raw = image
                ext = ".jpg"  # Assume JPEG
            else:
                return None, "image/jpeg"

            # Size limit
            if len(raw) > self.max_image_size:
                raw = self._compress_image(raw)

            media_map = {
                ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".png": "image/png", ".gif": "image/gif",
                ".webp": "image/webp", ".bmp": "image/bmp",
            }
            media_type = media_map.get(ext, "image/jpeg")

            if as_bytes:
                return raw, media_type
            return base64.b64encode(raw).decode(), media_type

        except Exception as e:
            logger.debug(f"Image preparation error: {e}")
            return None, "image/jpeg"

    def _compress_image(self, raw: bytes, max_size: int = None) -> bytes:
        """Compress image to fit within size limit."""
        max_size = max_size or self.max_image_size
        try:
            from PIL import Image as PILImage
            img  = PILImage.open(io.BytesIO(raw))
            # Resize to reduce size
            width, height = img.size
            scale = (max_size / len(raw)) ** 0.5 * 0.8
            new_w = int(width * scale)
            new_h = int(height * scale)
            img   = img.resize((new_w, new_h), PILImage.LANCZOS)
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            compressed = buf.getvalue()
            logger.debug(f"Image compressed: {len(raw)//1024}KB → {len(compressed)//1024}KB")
            return compressed
        except ImportError:
            return raw[:max_size]   # Hard truncate as last resort

    # ── PROMPT ENHANCEMENT ────────────────────────────────────────────────────

    def _enhance_prompt(self, prompt: str, task_type: str) -> str:
        enhancements = {
            "ocr":      "Extract all visible text precisely. Maintain structure and formatting. ",
            "code":     "Extract code exactly as shown. Use proper indentation. ",
            "compare":  "Compare these images systematically. Note similarities and differences. ",
            "detect":   "List all visible objects, people, text, and elements systematically. ",
            "analyze":  "Provide a thorough, structured analysis. ",
            "describe": "",
        }
        prefix = enhancements.get(task_type, "")
        return prefix + prompt

    def _get_task_system(self, task_type: str) -> str:
        systems = {
            "ocr":     "You are a precise OCR system. Extract text exactly as it appears.",
            "code":    "You are a code extraction specialist. Extract code with perfect accuracy.",
            "analyze": "You are a visual analysis expert. Be precise, structured, and thorough.",
            "compare": "You are a systematic image comparison analyst. Be objective and thorough.",
            "detect":  "You are an object detection assistant. Be exhaustive and systematic.",
        }
        return systems.get(task_type, "You are a helpful visual assistant.")

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "available_backends": self._available_backends,
            "primary_backend": self._available_backends[0] if self._available_backends else "none",
        }

    def __repr__(self):
        return f"<MultimodalLLM backends={self._available_backends} calls={self._stats['calls']}>"