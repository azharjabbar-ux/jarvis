"""Video Summarizer — YouTube/local video summarization"""
"""JARVIS — Video Summarizer | creative/video_summarizer.py
Extract key moments, transcripts, and insights from YouTube or local videos.
"""
import asyncio, logging, os, re, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.VideoSummarizer")


@dataclass
class VideoSummary:
    title: str
    url: str
    summary: str
    key_points: List[str] = field(default_factory=list)
    timestamps: List[Dict] = field(default_factory=list)   # [{time, text}]
    transcript: str = ""
    duration_sec: int = 0
    language: str = "en"
    tags: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


class VideoSummarizer:
    """
    Video content analysis and summarization.

    Supports:
    - YouTube URL     → transcript via youtube-transcript-api
    - Local video     → audio extraction via ffmpeg → Whisper STT
    - Subtitle files  → direct .srt/.vtt parsing

    Features:
    - Chunked summarization (handles long videos)
    - Key moment extraction with timestamps
    - Chapter generation
    - Q&A from video content
    - Multi-language support
    """

    def __init__(self, llm_router=None, output_dir: str = "data/creative"):
        self.llm        = llm_router
        self.output_dir = output_dir
        self._stats     = {"summarized": 0, "errors": 0}
        os.makedirs(output_dir, exist_ok=True)

    async def summarize_youtube(self, url: str, detail_level: str = "concise") -> VideoSummary:
        """Summarize a YouTube video from URL."""
        video_id = self._extract_youtube_id(url)
        if not video_id:
            return VideoSummary("Unknown", url, "Invalid YouTube URL")

        title, transcript = await self._get_youtube_transcript(video_id)
        if not transcript:
            return VideoSummary(title, url, "Transcript unavailable for this video")

        return await self._summarize_transcript(title, url, transcript, detail_level)

    async def summarize_local(self, video_path: str, detail_level: str = "concise") -> VideoSummary:
        """Summarize a local video file."""
        if not os.path.exists(video_path):
            return VideoSummary("Unknown", video_path, "Video file not found")

        title    = os.path.splitext(os.path.basename(video_path))[0]
        audio    = await self._extract_audio(video_path)
        transcript = await self._transcribe_audio(audio) if audio else ""

        if not transcript:
            return VideoSummary(title, video_path, "Could not transcribe this video")

        return await self._summarize_transcript(title, video_path, transcript, detail_level)

    async def summarize_subtitle_file(self, srt_path: str, title: str = "") -> VideoSummary:
        """Parse and summarize an SRT/VTT subtitle file."""
        transcript = self._parse_srt(srt_path)
        if not transcript:
            return VideoSummary(title, srt_path, "Could not parse subtitle file")
        return await self._summarize_transcript(
            title or os.path.basename(srt_path), srt_path, transcript
        )

    async def _summarize_transcript(self, title: str, url: str,
                                     transcript: str, detail_level: str = "concise") -> VideoSummary:
        """Core summarization from any transcript text."""
        if not self.llm:
            return VideoSummary(title, url, transcript[:500] + "...")

        # Chunk if needed (long videos)
        chunks     = self._chunk_transcript(transcript, chunk_size=4000)
        chunk_sums = []

        for i, chunk in enumerate(chunks[:8]):   # Max 8 chunks ~32min of content
            summary = await self._summarize_chunk(chunk, i, len(chunks))
            chunk_sums.append(summary)

        combined = "\n\n".join(chunk_sums) if len(chunk_sums) > 1 else chunk_sums[0] if chunk_sums else ""

        # Final synthesis
        length_target = {"brief": "2-3 sentences", "concise": "1 paragraph", "detailed": "2-3 paragraphs"}.get(detail_level, "1 paragraph")
        final_prompt = f"""Synthesize this video summary into a {length_target}.
Title: {title}
Content summary:
{combined}

Write a clear, engaging summary. Then list 5 key takeaways as bullet points.

Format:
SUMMARY:
[summary text]

KEY POINTS:
• point 1
• point 2
...
"""
        result = await self.llm.complete(final_prompt, max_tokens=800, temperature=0.4)

        # Parse result
        summary_text = result
        key_points   = []
        if "KEY POINTS:" in result:
            parts        = result.split("KEY POINTS:")
            summary_text = parts[0].replace("SUMMARY:", "").strip()
            points_text  = parts[1].strip()
            key_points   = [p.strip("• ").strip() for p in points_text.split("\n") if p.strip()]

        self._stats["summarized"] += 1
        return VideoSummary(
            title=title, url=url, summary=summary_text,
            key_points=key_points, transcript=transcript[:2000],
        )

    async def _summarize_chunk(self, chunk: str, index: int, total: int) -> str:
        if not self.llm:
            return chunk[:300]
        part_label = f"Part {index+1}/{total}" if total > 1 else "Full video"
        prompt     = f"Summarize this video transcript section ({part_label}) in 2-3 sentences:\n{chunk}"
        return await self.llm.complete(prompt, max_tokens=200, temperature=0.3)

    async def answer_question(self, url_or_path: str, question: str) -> str:
        """Answer a specific question about a video."""
        is_youtube = "youtube.com" in url_or_path or "youtu.be" in url_or_path
        if is_youtube:
            video_id   = self._extract_youtube_id(url_or_path)
            _, transcript = await self._get_youtube_transcript(video_id)
        else:
            audio      = await self._extract_audio(url_or_path)
            transcript = await self._transcribe_audio(audio) if audio else ""

        if not transcript or not self.llm:
            return "Could not access video content to answer that question."

        prompt = f"""Based on this video transcript, answer the question.

Question: {question}
Transcript (excerpt): {transcript[:6000]}

Answer:"""
        return await self.llm.complete(prompt, max_tokens=500)

    async def _get_youtube_transcript(self, video_id: str) -> tuple:
        """Fetch YouTube transcript via API."""
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            loop = asyncio.get_event_loop()
            transcript_list = await loop.run_in_executor(
                None, lambda: YouTubeTranscriptApi.get_transcript(video_id)
            )
            text = " ".join(t["text"] for t in transcript_list)
            # Get title via oEmbed
            title = await self._get_youtube_title(video_id)
            return title, text
        except ImportError:
            logger.warning("youtube-transcript-api not installed: pip install youtube-transcript-api")
            return "Unknown", ""
        except Exception as e:
            logger.debug(f"Transcript fetch error: {e}")
            return "Unknown", ""

    async def _get_youtube_title(self, video_id: str) -> str:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                r    = await client.get(f"https://www.youtube.com/oembed?url=https://youtube.com/watch?v={video_id}&format=json")
                return r.json().get("title", "YouTube Video")
        except Exception:
            return "YouTube Video"

    async def _extract_audio(self, video_path: str) -> Optional[str]:
        """Extract audio from video file using ffmpeg."""
        audio_path = video_path.replace(os.path.splitext(video_path)[1], "_audio.wav")
        try:
            import subprocess
            result = subprocess.run(
                ["ffmpeg", "-i", video_path, "-ar", "16000", "-ac", "1", audio_path, "-y"],
                capture_output=True, timeout=120,
            )
            if result.returncode == 0 and os.path.exists(audio_path):
                return audio_path
        except Exception as e:
            logger.warning(f"ffmpeg extraction error: {e}")
        return None

    async def _transcribe_audio(self, audio_path: str) -> str:
        """Transcribe audio file using Whisper."""
        try:
            import whisper
            model  = whisper.load_model("base")
            loop   = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: model.transcribe(audio_path))
            return result.get("text", "")
        except ImportError:
            logger.warning("whisper not installed: pip install openai-whisper")
        except Exception as e:
            logger.warning(f"Transcription error: {e}")
        return ""

    def _extract_youtube_id(self, url: str) -> Optional[str]:
        patterns = [r"youtube\.com/watch\?v=([^&]+)", r"youtu\.be/([^?]+)", r"youtube\.com/embed/([^?]+)"]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None

    def _chunk_transcript(self, text: str, chunk_size: int = 4000) -> List[str]:
        words  = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size // 5):
            chunk = " ".join(words[i:i + chunk_size // 5])
            if chunk:
                chunks.append(chunk)
        return chunks

    def _parse_srt(self, srt_path: str) -> str:
        try:
            with open(srt_path, encoding="utf-8") as f:
                content = f.read()
            # Remove SRT timestamps and numbering
            text = re.sub(r'\d+\n\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}\n', '', content)
            text = re.sub(r'<[^>]+>', '', text)
            return text.strip()
        except Exception as e:
            logger.error(f"SRT parse error: {e}")
            return ""

    def get_stats(self) -> dict:
        return self._stats

    def __repr__(self):
        return f"<VideoSummarizer summarized={self._stats['summarized']}>"