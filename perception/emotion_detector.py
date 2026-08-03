"""Emotion Detector — Text, voice, face emotion analysis"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — EMOTION DETECTOR                                 ║
║                perception/emotion_detector.py                                ║
║                                                                              ║
║  Multi-modal emotion detection from text, voice prosody, and facial cues.   ║
║  Uses transformer models + VADER + acoustic features.                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("JARVIS.EmotionDetector")

# Emotion taxonomy
EMOTIONS = [
    "neutral", "happy", "sad", "angry", "frustrated", "stressed",
    "excited", "anxious", "bored", "curious", "tired", "confused",
    "surprised", "disgusted", "fearful", "motivated",
]

# Keyword maps for fast text-based detection
EMOTION_KEYWORDS = {
    "happy":      ["great", "awesome", "wonderful", "love", "amazing", "fantastic", "happy", "joy", "excellent", "perfect"],
    "sad":        ["sad", "upset", "depressed", "unhappy", "cry", "miss", "lonely", "heartbroken", "down", "disappointed"],
    "angry":      ["angry", "furious", "hate", "rage", "annoyed", "pissed", "mad", "outraged", "irritated"],
    "frustrated": ["frustrated", "ugh", "can't", "nothing works", "failing", "stuck", "useless", "broken", "argh"],
    "stressed":   ["stressed", "overwhelmed", "too much", "deadline", "pressure", "busy", "exhausted", "panic"],
    "excited":    ["excited", "can't wait", "pumped", "thrilled", "stoked", "let's go", "hyped", "wow"],
    "anxious":    ["anxious", "nervous", "worried", "scared", "fear", "afraid", "uncertain", "uneasy"],
    "tired":      ["tired", "sleepy", "exhausted", "drained", "worn out", "can't focus", "barely"],
    "curious":    ["how does", "why does", "what if", "i wonder", "tell me about", "explain", "interesting"],
    "bored":      ["bored", "nothing to do", "same old", "monotonous", "dull", "pointless"],
    "motivated":  ["let's do this", "motivated", "focused", "ready", "productive", "on a roll", "crushing it"],
}


class EmotionDetector:
    """
    Multi-source emotion analysis.

    Sources (combined with weighted voting):
    1. Text analysis    — transformer model + VADER + keyword matching
    2. Voice prosody    — pitch, energy, speaking rate from audio
    3. Facial cues      — fed from FaceAnalyzer (optional)
    4. Context history  — recent emotion trend

    Returns: primary emotion string + confidence score.
    """

    def __init__(self, memory_manager=None, confidence_threshold: float = 0.55):
        self.memory          = memory_manager
        self.confidence_threshold = confidence_threshold
        self._text_model     = None
        self._vader          = None
        self._model_loaded   = False
        self._history: List[Tuple[str, float]] = []   # (emotion, timestamp)
        self._stats = {"text_detections": 0, "voice_detections": 0, "cache_hits": 0}

    async def initialize(self):
        await self._load_models()
        logger.info(f"EmotionDetector ready | model={'✅' if self._text_model else '⚠️ keyword-only'}")

    async def _load_models(self):
        loop = asyncio.get_event_loop()
        # Try transformer model
        try:
            from transformers import pipeline
            self._text_model = await loop.run_in_executor(
                None,
                lambda: pipeline(
                    "text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base",
                    return_all_scores=True,
                    device=-1,
                )
            )
            logger.info("Transformer emotion model loaded ✅")
        except Exception as e:
            logger.info(f"Transformer model unavailable ({e}) — using VADER + keywords")

        # Load VADER
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()
        except ImportError:
            pass

        self._model_loaded = True

    # ── TEXT EMOTION ──────────────────────────────────────────────────────────

    async def detect_from_text(self, text: str) -> str:
        """Detect emotion from text. Returns emotion label string."""
        if not text or not text.strip():
            return "neutral"

        self._stats["text_detections"] += 1
        text_lower = text.lower()

        # Transformer model (most accurate)
        if self._text_model:
            try:
                loop    = asyncio.get_event_loop()
                results = await loop.run_in_executor(
                    None, lambda: self._text_model(text[:512])[0]
                )
                best = max(results, key=lambda x: x["score"])
                emotion = self._normalize_emotion_label(best["label"])
                if best["score"] >= self.confidence_threshold:
                    self._record(emotion)
                    return emotion
            except Exception as e:
                logger.debug(f"Transformer emotion error: {e}")

        # VADER sentiment → emotion mapping
        if self._vader:
            scores = self._vader.polarity_scores(text)
            if scores["compound"] >= 0.5:
                self._record("happy")
                return "happy"
            elif scores["compound"] <= -0.5:
                # Check if angry or sad
                if any(w in text_lower for w in EMOTION_KEYWORDS["angry"]):
                    self._record("angry")
                    return "angry"
                self._record("sad")
                return "sad"

        # Keyword matching (fast fallback)
        emotion = self._keyword_match(text_lower)
        self._record(emotion)
        return emotion

    async def detect_from_text_detailed(self, text: str) -> Dict[str, float]:
        """Return all emotion scores as a dict."""
        if self._text_model:
            try:
                loop    = asyncio.get_event_loop()
                results = await loop.run_in_executor(
                    None, lambda: self._text_model(text[:512])[0]
                )
                return {self._normalize_emotion_label(r["label"]): round(r["score"], 4) for r in results}
            except Exception:
                pass
        return {self._keyword_match(text.lower()): 1.0}

    # ── VOICE PROSODY ─────────────────────────────────────────────────────────

    async def detect_from_audio(self, audio_data: bytes, sample_rate: int = 16000) -> str:
        """Detect emotion from audio prosody features."""
        self._stats["voice_detections"] += 1
        try:
            import numpy as np
            loop     = asyncio.get_event_loop()
            emotion  = await loop.run_in_executor(
                None, lambda: self._analyze_prosody(audio_data, sample_rate)
            )
            self._record(emotion)
            return emotion
        except Exception as e:
            logger.debug(f"Audio emotion error: {e}")
            return "neutral"

    def _analyze_prosody(self, audio_data: bytes, sample_rate: int) -> str:
        """Extract pitch, energy, and tempo features from audio."""
        try:
            import numpy as np
            audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            energy = np.sqrt(np.mean(audio ** 2))

            # Try librosa for richer features
            try:
                import librosa
                y   = audio / (np.max(np.abs(audio)) + 1e-8)
                tempo, _ = librosa.beat.beat_track(y=y, sr=sample_rate)
                pitch = librosa.yin(y, fmin=75, fmax=400)
                avg_pitch = float(np.nanmean(pitch[pitch > 0])) if np.any(pitch > 0) else 150.0

                if energy > 5000 and avg_pitch > 250:
                    return "excited"
                elif energy > 4000 and avg_pitch > 200:
                    return "angry"
                elif energy < 800 and avg_pitch < 130:
                    return "sad"
                elif energy < 1200:
                    return "tired"
                elif tempo > 140:
                    return "stressed"
                return "neutral"
            except ImportError:
                # Simple energy-only detection
                if energy > 5000:
                    return "excited"
                elif energy < 800:
                    return "tired"
                return "neutral"
        except Exception:
            return "neutral"

    # ── FACE EMOTION INTEGRATION ──────────────────────────────────────────────

    def update_from_face(self, face_emotion: str, confidence: float = 0.7):
        """Accept emotion from FaceAnalyzer and blend into history."""
        if confidence >= 0.5:
            self._record(face_emotion)

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _keyword_match(self, text_lower: str) -> str:
        scores: Dict[str, int] = {}
        for emotion, keywords in EMOTION_KEYWORDS.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            if count > 0:
                scores[emotion] = count
        if scores:
            return max(scores, key=scores.get)
        return "neutral"

    def _normalize_emotion_label(self, label: str) -> str:
        """Map model-specific labels to our taxonomy."""
        mapping = {
            "joy": "happy", "anger": "angry", "fear": "anxious",
            "disgust": "disgusted", "sadness": "sad", "surprise": "surprised",
            "love": "happy", "optimism": "motivated", "pessimism": "sad",
            "neutral": "neutral",
        }
        label_lower = label.lower()
        return mapping.get(label_lower, label_lower if label_lower in EMOTIONS else "neutral")

    def _record(self, emotion: str):
        self._history.append((emotion, time.time()))
        if len(self._history) > 50:
            self._history.pop(0)

    def get_dominant_emotion(self, window_sec: float = 300) -> str:
        """Dominant emotion in the last N seconds."""
        cutoff = time.time() - window_sec
        recent = [e for e, ts in self._history if ts >= cutoff]
        if not recent:
            return "neutral"
        from collections import Counter
        return Counter(recent).most_common(1)[0][0]

    def get_emotion_trend(self) -> str:
        if len(self._history) < 4:
            return "stable"
        positive = {"happy", "excited", "motivated", "curious"}
        negative = {"sad", "angry", "frustrated", "stressed", "anxious", "tired"}
        recent   = [e for e, _ in self._history[-6:]]
        pos      = sum(1 for e in recent if e in positive)
        neg      = sum(1 for e in recent if e in negative)
        if pos > neg + 1:
            return "improving"
        elif neg > pos + 1:
            return "worsening"
        return "stable"

    def get_stats(self) -> dict:
        return {**self._stats, "history_len": len(self._history),
                "dominant": self.get_dominant_emotion()}

    def __repr__(self):
        return f"<EmotionDetector model={'loaded' if self._text_model else 'keyword'} history={len(self._history)}>"