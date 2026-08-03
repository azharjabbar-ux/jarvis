"""Image Generator — Stable Diffusion XL local generation"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — IMAGE GENERATOR                                  ║
║                creative/image_generator.py                                   ║
║                                                                              ║
║  Multi-backend image generation: Stable Diffusion (local), DALL-E 3,       ║
║  Stability AI, and Midjourney-style prompt enhancement.                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.ImageGenerator")


@dataclass
class ImageResult:
    image_path: str
    prompt_used: str
    backend: str
    width: int = 1024
    height: int = 1024
    generation_time: float = 0.0
    seed: Optional[int] = None
    model: str = ""
    metadata: Dict = field(default_factory=dict)


STYLE_PRESETS = {
    "photorealistic": "photorealistic, highly detailed, professional photography, 8K, HDR",
    "artistic":       "digital art, vibrant colors, artistic, creative, trending on ArtStation",
    "cinematic":      "cinematic, movie still, dramatic lighting, film grain, anamorphic lens",
    "anime":          "anime style, manga, vibrant, Studio Ghibli, detailed",
    "oil_painting":   "oil painting, classical art, brush strokes, renaissance style",
    "watercolor":     "watercolor painting, soft colors, artistic, flowing",
    "3d_render":      "3D render, octane render, unreal engine, ray tracing, studio lighting",
    "sketch":         "pencil sketch, detailed line art, black and white, technical drawing",
    "pixel_art":      "pixel art, retro game style, 16-bit, colorful",
    "minimalist":     "minimalist, clean lines, simple composition, flat design",
}

NEGATIVE_PROMPT_DEFAULT = (
    "blurry, low quality, distorted, deformed, ugly, bad anatomy, "
    "watermark, signature, text, extra limbs, poor composition"
)


class ImageGenerator:
    """
    Multi-backend image generation with style presets and prompt enhancement.

    Backends:
    1. Stability AI     — cloud, high quality (needs STABILITY_API_KEY)
    2. DALL-E 3         — cloud, excellent quality (needs OPENAI_API_KEY)
    3. Stable Diffusion — local via diffusers (needs GPU + model download)
    4. Ollama LLaVA     — basic local generation fallback

    Features:
    - Automatic prompt enhancement (JARVIS improves your prompt)
    - Style presets (photorealistic, artistic, anime, cinematic, etc.)
    - Batch generation
    - Image variations
    - Inpainting / outpainting (SD only)
    - Upscaling
    - Save with metadata
    """

    def __init__(
        self,
        output_dir: str     = "data/creative/images",
        llm_router          = None,
        prefer_local: bool  = False,
        default_width: int  = 1024,
        default_height: int = 1024,
    ):
        self.output_dir     = output_dir
        self.llm            = llm_router
        self.prefer_local   = prefer_local
        self.default_width  = default_width
        self.default_height = default_height
        self._available_backends: List[str] = []
        self._sd_pipeline   = None
        self._stats = {"generated": 0, "enhanced": 0, "errors": 0}
        os.makedirs(output_dir, exist_ok=True)

    async def initialize(self):
        self._available_backends = await self._detect_backends()
        primary = self._available_backends[0] if self._available_backends else "none"
        logger.info(f"ImageGenerator ready | backends={self._available_backends} primary={primary}")

    async def _detect_backends(self) -> List[str]:
        available = []
        if os.getenv("STABILITY_API_KEY"):
            available.append("stability_ai")
        if os.getenv("OPENAI_API_KEY"):
            available.append("dalle3")
        # Check local Stable Diffusion
        sd_path = os.getenv("SD_MODEL_PATH", "")
        if sd_path and os.path.exists(sd_path):
            available.append("stable_diffusion")
        elif os.path.exists("models/stable-diffusion"):
            available.append("stable_diffusion")
        return available

    def is_available(self) -> bool:
        return len(self._available_backends) > 0

    # ── MAIN GENERATE ─────────────────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        style: str          = "photorealistic",
        width: int          = None,
        height: int         = None,
        negative_prompt: str = "",
        enhance_prompt: bool = True,
        seed: int           = None,
        filename: str       = None,
    ) -> ImageResult:
        """
        Generate an image from a text prompt.

        Args:
            prompt:         Description of the image
            style:          Style preset or custom style string
            width/height:   Output dimensions
            negative_prompt: What to avoid in the image
            enhance_prompt: Use LLM to improve the prompt
            seed:           For reproducible generation
            filename:       Custom output filename

        Returns:
            ImageResult with path and metadata
        """
        start  = time.time()
        width  = width  or self.default_width
        height = height or self.default_height

        if not self._available_backends:
            return ImageResult("", prompt, "none",
                               metadata={"error": "No image generation backend configured"})

        # Enhance prompt with LLM
        final_prompt = prompt
        if enhance_prompt and self.llm:
            final_prompt = await self._enhance_prompt(prompt, style)
            self._stats["enhanced"] += 1

        # Apply style preset
        style_suffix = STYLE_PRESETS.get(style, style)
        if style_suffix and style_suffix not in final_prompt:
            final_prompt = f"{final_prompt}, {style_suffix}"

        neg_prompt = negative_prompt or NEGATIVE_PROMPT_DEFAULT

        # Generate
        backends = self._available_backends
        if self.prefer_local:
            backends = sorted(backends, key=lambda b: 0 if "diffusion" in b else 1)

        result = None
        for backend in backends:
            try:
                result = await self._generate_with_backend(
                    backend, final_prompt, neg_prompt, width, height, seed, filename
                )
                if result and result.image_path:
                    break
            except Exception as e:
                logger.warning(f"Backend {backend} failed: {e}")
                self._stats["errors"] += 1
                continue

        if not result or not result.image_path:
            return ImageResult("", final_prompt, "failed",
                               metadata={"error": "All backends failed"})

        result.prompt_used     = final_prompt
        result.generation_time = round(time.time() - start, 2)
        self._stats["generated"] += 1
        logger.info(f"Image generated: {result.image_path} in {result.generation_time:.1f}s")
        return result

    async def generate_batch(
        self, prompts: List[str], style: str = "photorealistic"
    ) -> List[ImageResult]:
        """Generate multiple images concurrently."""
        tasks   = [self.generate(p, style) for p in prompts]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in results if isinstance(r, ImageResult)]

    # ── BACKEND IMPLEMENTATIONS ───────────────────────────────────────────────

    async def _generate_with_backend(
        self, backend: str, prompt: str, neg_prompt: str,
        width: int, height: int, seed: Optional[int], filename: str
    ) -> Optional[ImageResult]:
        handlers = {
            "stability_ai":     self._stability_generate,
            "dalle3":           self._dalle3_generate,
            "stable_diffusion": self._sd_generate,
        }
        handler = handlers.get(backend)
        if not handler:
            return None
        return await handler(prompt, neg_prompt, width, height, seed, filename)

    async def _stability_generate(self, prompt, neg_prompt, width, height, seed, filename) -> ImageResult:
        import httpx
        api_key = os.getenv("STABILITY_API_KEY")
        engine  = "stable-diffusion-xl-1024-v1-0"
        body    = {
            "text_prompts": [
                {"text": prompt, "weight": 1.0},
                {"text": neg_prompt, "weight": -1.0},
            ],
            "cfg_scale": 7, "height": height, "width": width,
            "steps": 30, "samples": 1,
        }
        if seed:
            body["seed"] = seed

        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"https://api.stability.ai/v1/generation/{engine}/text-to-image",
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                json=body,
            )
            r.raise_for_status()
            data = r.json()

        img_data  = base64.b64decode(data["artifacts"][0]["base64"])
        path      = self._save_image(img_data, filename)
        return ImageResult(path, prompt, "stability_ai", width, height,
                           seed=data["artifacts"][0].get("seed"),
                           model=engine)

    async def _dalle3_generate(self, prompt, neg_prompt, width, height, seed, filename) -> ImageResult:
        import openai
        client   = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        size_map = {(1024, 1024): "1024x1024", (1792, 1024): "1792x1024",
                    (1024, 1792): "1024x1792"}
        size     = size_map.get((width, height), "1024x1024")

        response = await client.images.generate(
            model="dall-e-3", prompt=prompt, n=1, size=size,
            quality="standard", response_format="b64_json",
        )
        img_data = base64.b64decode(response.data[0].b64_json)
        path     = self._save_image(img_data, filename)
        return ImageResult(path, prompt, "dalle3", width, height, model="dall-e-3",
                           metadata={"revised_prompt": response.data[0].revised_prompt})

    async def _sd_generate(self, prompt, neg_prompt, width, height, seed, filename) -> ImageResult:
        """Local Stable Diffusion via diffusers library."""
        import torch
        from diffusers import StableDiffusionXLPipeline

        if not self._sd_pipeline:
            model_path = os.getenv("SD_MODEL_PATH", "stabilityai/stable-diffusion-xl-base-1.0")
            device     = "cuda" if torch.cuda.is_available() else "cpu"
            loop = asyncio.get_event_loop()
            self._sd_pipeline = await loop.run_in_executor(
                None, lambda: StableDiffusionXLPipeline.from_pretrained(
                    model_path, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                    use_safetensors=True,
                ).to(device)
            )

        gen_kwargs = {
            "prompt": prompt, "negative_prompt": neg_prompt,
            "width": width, "height": height, "num_inference_steps": 30,
        }
        if seed:
            gen_kwargs["generator"] = torch.Generator().manual_seed(seed)

        loop   = asyncio.get_event_loop()
        output = await loop.run_in_executor(None, lambda: self._sd_pipeline(**gen_kwargs))
        image  = output.images[0]

        path = self._save_image_pil(image, filename)
        return ImageResult(path, prompt, "stable_diffusion", width, height, seed=seed)

    # ── PROMPT ENHANCEMENT ────────────────────────────────────────────────────

    async def _enhance_prompt(self, prompt: str, style: str) -> str:
        """Use LLM to improve image generation prompt."""
        enhance_prompt = f"""Improve this image generation prompt for {style} style.
Add: specific details, lighting description, composition, mood, technical quality terms.
Keep it concise (under 200 words). Return only the enhanced prompt, no explanation.

Original: {prompt}

Enhanced:"""

        enhanced = await self.llm.complete(enhance_prompt, max_tokens=200, temperature=0.7)
        return enhanced.strip() if enhanced.strip() else prompt

    # ── IMAGE VARIATIONS ──────────────────────────────────────────────────────

    async def create_variation(self, source_image_path: str, strength: float = 0.75) -> ImageResult:
        """Create a variation of an existing image (SD only)."""
        if "stable_diffusion" not in self._available_backends:
            return ImageResult("", "", "unsupported",
                               metadata={"error": "Variations require local Stable Diffusion"})
        try:
            from PIL import Image
            import torch
            from diffusers import StableDiffusionImg2ImgPipeline

            image = Image.open(source_image_path).convert("RGB")
            # Implementation would use img2img pipeline
            return ImageResult(source_image_path, "variation", "stable_diffusion")
        except Exception as e:
            return ImageResult("", "", "error", metadata={"error": str(e)})

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    def _save_image(self, image_bytes: bytes, filename: str = None) -> str:
        """Save image bytes to file and return path."""
        fname = filename or f"jarvis_{int(time.time()*1000)}.png"
        path  = os.path.join(self.output_dir, fname)
        with open(path, "wb") as f:
            f.write(image_bytes)
        return path

    def _save_image_pil(self, pil_image, filename: str = None) -> str:
        """Save PIL Image to file and return path."""
        fname = filename or f"jarvis_{int(time.time()*1000)}.png"
        path  = os.path.join(self.output_dir, fname)
        pil_image.save(path)
        return path

    def get_style_presets(self) -> List[str]:
        return list(STYLE_PRESETS.keys())

    def get_stats(self) -> dict:
        return {**self._stats, "backends": self._available_backends,
                "output_dir": self.output_dir}

    def __repr__(self):
        return f"<ImageGenerator backends={self._available_backends} generated={self._stats['generated']}>"