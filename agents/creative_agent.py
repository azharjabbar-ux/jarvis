"""Creative Agent — Image generation, diagrams, video summaries"""
"""JARVIS — Creative Agent | agents/creative_agent.py
Image generation (SD-XL), video summarization, diagrams, writing, doc beautification.
"""
import asyncio, logging, os
from typing import Any, Dict
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.CreativeAgent")

WRITE_PROMPT = """Write high-quality {type} about: {topic}
Tone: {tone} | Length: {length} | Style: {style}
Make it engaging, original, and well-structured."""


class CreativeAgent(BaseAgent):
    name = "creative"
    description = "Image generation, writing, diagrams, video summaries"
    supported_actions = ["generate_image", "write_content", "diagram",
                         "summarize_video", "doc_beautifier", "generate_story",
                         "write_email_template", "create_presentation_outline"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._image_dir    = os.getenv("IMAGE_OUTPUT_DIR", "data/creative/images")
        self._stability_key = os.getenv("STABILITY_API_KEY", "")
        self._sd_model_path = os.getenv("SD_MODEL_PATH", "")
        os.makedirs(self._image_dir, exist_ok=True)

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "generate_image":             self._generate_image,
            "write_content":              self._write_content,
            "diagram":                    self._create_diagram,
            "summarize_video":            self._summarize_video,
            "doc_beautifier":             self._beautify_doc,
            "generate_story":             self._write_content,
            "write_email_template":       self._write_content,
            "create_presentation_outline": self._create_presentation_outline,
        }
        return await dispatch[action](payload)

    async def _generate_image(self, payload: Dict) -> Dict:
        prompt_text = payload.get("query", payload.get("prompt", ""))
        style       = payload.get("style", "photorealistic")
        width       = int(payload.get("width", 1024))
        height      = int(payload.get("height", 1024))
        full_prompt = f"{prompt_text}, {style}, high quality, detailed"

        # Try Stability AI API first
        if self._stability_key:
            try:
                return await self._stability_generate(full_prompt, width, height)
            except Exception as e:
                logger.warning(f"Stability API failed: {e}")

        # Try local Stable Diffusion
        if self._sd_model_path and os.path.exists(self._sd_model_path):
            try:
                return await self._local_sd_generate(full_prompt, width, height)
            except Exception as e:
                logger.warning(f"Local SD failed: {e}")

        # DALL-E via OpenAI
        if os.getenv("OPENAI_API_KEY"):
            try:
                return await self._dalle_generate(full_prompt)
            except Exception as e:
                logger.warning(f"DALL-E failed: {e}")

        return self.fail("No image generation service available. Configure STABILITY_API_KEY or OPENAI_API_KEY in .env")

    async def _stability_generate(self, prompt: str, width: int, height: int) -> Dict:
        import httpx, base64, time
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
                headers={"Authorization": f"Bearer {self._stability_key}", "Accept": "application/json"},
                json={"text_prompts": [{"text": prompt}], "cfg_scale": 7,
                      "height": height, "width": width, "steps": 30},
            )
            if r.status_code != 200:
                raise Exception(f"Stability API error: {r.text}")
            data     = r.json()
            img_b64  = data["artifacts"][0]["base64"]
            filename = f"jarvis_img_{int(time.time())}.png"
            filepath = os.path.join(self._image_dir, filename)
            with open(filepath, "wb") as f:
                f.write(base64.b64decode(img_b64))
            return self.ok(text=f"✅ Image generated: {filepath}", data={"path": filepath, "prompt": prompt})

    async def _local_sd_generate(self, prompt: str, width: int, height: int) -> Dict:
        import time
        from diffusers import StableDiffusionXLPipeline
        import torch
        pipe = StableDiffusionXLPipeline.from_pretrained(
            self._sd_model_path, torch_dtype=torch.float16, use_safetensors=True
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        image    = pipe(prompt=prompt, width=width, height=height, num_inference_steps=30).images[0]
        filename = f"jarvis_img_{int(time.time())}.png"
        filepath = os.path.join(self._image_dir, filename)
        image.save(filepath)
        return self.ok(text=f"✅ Image generated locally: {filepath}", data={"path": filepath})

    async def _dalle_generate(self, prompt: str) -> Dict:
        import openai, time
        client   = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = await client.images.generate(model="dall-e-3", prompt=prompt, n=1, size="1024x1024")
        url      = response.data[0].url
        return self.ok(text=f"✅ Image generated!\n🔗 {url}", data={"url": url, "prompt": prompt})

    async def _write_content(self, payload: Dict) -> Dict:
        topic  = payload.get("query", "")
        type_  = payload.get("type", "blog post")
        tone   = payload.get("tone", "engaging")
        length = payload.get("length", "medium")
        style  = payload.get("style", "informative")
        prompt = WRITE_PROMPT.format(type=type_, topic=topic, tone=tone, length=length, style=style)
        content = await self.llm_complete(prompt, max_tokens=1500)
        return self.ok(text=content, data={"type": type_, "topic": topic})

    async def _create_diagram(self, payload: Dict) -> Dict:
        description = payload.get("query", "")
        diagram_type = payload.get("type", "flowchart")
        prompt = (f"Create a {diagram_type} in Mermaid.js syntax for: {description}\n"
                  "Return only valid Mermaid code inside ```mermaid ... ``` block.")
        mermaid_code = await self.llm_complete(prompt, max_tokens=800)
        return self.ok(
            text=f"Diagram created ({diagram_type}):\n\n{mermaid_code}",
            data={"type": diagram_type, "mermaid": mermaid_code},
        )

    async def _summarize_video(self, payload: Dict) -> Dict:
        url    = payload.get("url", payload.get("query", ""))
        prompt = ""
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            import re
            vid_id = re.search(r"(?:v=|youtu\.be/)([^&\n?#]+)", url)
            if vid_id:
                transcript = YouTubeTranscriptApi.get_transcript(vid_id.group(1))
                text = " ".join([t["text"] for t in transcript])[:6000]
                prompt = f"Summarize this YouTube video transcript:\n{text}"
        except ImportError:
            prompt = f"What can you tell me about the YouTube video at: {url}? (Note: I cannot access the actual video)"
        except Exception:
            prompt = f"Describe what a YouTube video at {url} might contain based on the URL."

        if not prompt:
            prompt = f"Summarize the video at: {url}"
        summary = await self.llm_complete(prompt, max_tokens=600)
        return self.ok(text=summary, data={"url": url})

    async def _beautify_doc(self, payload: Dict) -> Dict:
        content = payload.get("content", payload.get("query", ""))
        style   = payload.get("style", "professional")
        prompt  = f"Reformat and beautify this document to {style} style. Improve structure, headings, and readability:\n\n{content}"
        result  = await self.llm_complete(prompt, max_tokens=2000)
        return self.ok(text=result, data={"style": style})

    async def _create_presentation_outline(self, payload: Dict) -> Dict:
        topic  = payload.get("query", "")
        slides = int(payload.get("slides", 10))
        prompt = (f"Create a {slides}-slide presentation outline for: {topic}\n"
                  "For each slide: title, 3-4 bullet points, speaker notes.")
        outline = await self.llm_complete(prompt, max_tokens=1200)
        return self.ok(text=outline, data={"topic": topic, "slides": slides})