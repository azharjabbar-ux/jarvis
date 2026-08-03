"""Music Generator — Mood-based music generation"""
"""JARVIS — Music Generator | creative/music_generator.py
AI-powered music generation via MusicGen, Suno AI, and mood-based playlists.
"""
import asyncio, logging, os, time
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.MusicGenerator")


class MusicGenerator:
    """
    AI music generation and ambient soundscape creator.

    Backends:
    - AudioCraft/MusicGen (local HuggingFace model)
    - Suno AI API (cloud, highest quality)
    - Tone.js patterns (browser-based procedural)
    - Pre-generated samples (offline fallback)

    Features:
    - Generate from text description
    - Mood-based generation (focus, relax, energize)
    - Ambient/background music for work sessions
    - Loop-ready output
    - BPM and key control
    """

    MOOD_PROMPTS = {
        "focus":    "calm ambient electronic music, soft piano, no lyrics, 80 BPM, concentration, lo-fi",
        "relax":    "peaceful acoustic guitar, gentle piano, nature sounds, soft, calm, no lyrics",
        "energize": "upbeat electronic, 128 BPM, driving rhythm, motivational, energetic",
        "sleep":    "very soft ambient drone, binaural, 432Hz, peaceful, slow fade",
        "creative": "experimental jazz, unusual time signature, inspiring, flowing, instrumental",
        "study":    "classical piano, baroque, Bach-inspired, structured, no percussion",
        "workout":  "hard electronic, heavy bass, 140 BPM, intense, driving",
    }

    def __init__(self, output_dir: str = "data/creative/audio", llm_router=None):
        self.output_dir  = output_dir
        self.llm         = llm_router
        self._model      = None
        self._backend    = None
        self._stats      = {"generated": 0, "errors": 0}
        os.makedirs(output_dir, exist_ok=True)

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"MusicGenerator ready | backend={self._backend}")

    async def _select_backend(self) -> str:
        if os.getenv("SUNO_API_KEY"):
            return "suno"
        try:
            from audiocraft.models import MusicGen
            return "musicgen"
        except ImportError:
            pass
        return "description_only"

    async def generate(
        self, prompt: str = "",
        mood: str = "focus",
        duration_sec: int = 30,
        filename: str = None,
    ) -> Dict:
        """Generate music from a prompt or mood."""
        self._stats["generated"] += 1
        final_prompt = prompt or self.MOOD_PROMPTS.get(mood, self.MOOD_PROMPTS["focus"])
        fname        = filename or f"jarvis_music_{int(time.time())}.wav"
        output_path  = os.path.join(self.output_dir, fname)

        if self._backend == "musicgen":
            return await self._musicgen_generate(final_prompt, duration_sec, output_path)
        elif self._backend == "suno":
            return await self._suno_generate(final_prompt, duration_sec, output_path)
        else:
            return {
                "success": False,
                "message": (
                    "Music generation requires AudioCraft or Suno AI.\n"
                    "Install AudioCraft: pip install audiocraft\n"
                    "Or set SUNO_API_KEY in .env"
                ),
                "prompt": final_prompt,
                "mood": mood,
            }

    async def generate_for_mood(self, mood: str, duration_sec: int = 60) -> Dict:
        return await self.generate(mood=mood, duration_sec=duration_sec)

    async def _musicgen_generate(self, prompt: str, duration_sec: int, output_path: str) -> Dict:
        try:
            from audiocraft.models import MusicGen
            import torchaudio
            if not self._model:
                loop = asyncio.get_event_loop()
                self._model = await loop.run_in_executor(
                    None, lambda: MusicGen.get_pretrained("facebook/musicgen-small")
                )
            self._model.set_generation_params(duration=duration_sec)
            loop = asyncio.get_event_loop()
            wav  = await loop.run_in_executor(
                None, lambda: self._model.generate([prompt])
            )
            await loop.run_in_executor(
                None, lambda: torchaudio.save(output_path, wav[0].cpu(), self._model.sample_rate)
            )
            return {"success": True, "path": output_path, "duration": duration_sec,
                    "prompt": prompt, "backend": "musicgen"}
        except Exception as e:
            self._stats["errors"] += 1
            return {"success": False, "error": str(e)}

    async def _suno_generate(self, prompt: str, duration_sec: int, output_path: str) -> Dict:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=60) as client:
                r = await client.post(
                    "https://api.suno.ai/api/generate",
                    headers={"Authorization": f"Bearer {os.getenv('SUNO_API_KEY')}"},
                    json={"prompt": prompt, "duration": duration_sec},
                )
                if r.status_code == 200:
                    data = r.json()
                    audio_url = data.get("audio_url", "")
                    if audio_url:
                        audio_r = await client.get(audio_url)
                        with open(output_path, "wb") as f:
                            f.write(audio_r.content)
                        return {"success": True, "path": output_path, "backend": "suno"}
        except Exception as e:
            self._stats["errors"] += 1
            return {"success": False, "error": str(e)}

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend}

    def __repr__(self):
        return f"<MusicGenerator backend={self._backend} generated={self._stats['generated']}>"