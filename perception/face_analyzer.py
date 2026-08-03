"""Face Analyzer — Fatigue, emotion, attention from webcam"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — FACE ANALYZER                                    ║
║                perception/face_analyzer.py                                   ║
║                                                                              ║
║  Webcam-based facial analysis: emotion detection, fatigue scoring,           ║
║  attention tracking, blink rate, and gaze direction.                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("JARVIS.FaceAnalyzer")


class FaceAnalyzer:
    """
    Real-time facial analysis via webcam.

    Detects:
    - Facial emotion (DeepFace or OpenCV Haar cascade)
    - Fatigue level (eye aspect ratio + blink frequency)
    - Attention state (face present + gaze direction)
    - Head pose (looking away = distracted)

    Runs frame analysis in thread executor — non-blocking.
    """

    def __init__(
        self,
        emotion_detector=None,
        memory=None,
        device_index: int = 0,
        analysis_interval: float = 5.0,
        fatigue_threshold: float = 0.22,
    ):
        self.emotion_detector  = emotion_detector
        self.memory            = memory
        self.device_index      = device_index
        self.analysis_interval = analysis_interval
        self.fatigue_threshold = fatigue_threshold
        self._cap              = None
        self._backend          = None
        self._last_analysis    = 0.0
        self._last_result: Dict[str, Any] = {}
        self._blink_count      = 0
        self._blink_timestamps = []
        self._stats = {"frames_analyzed": 0, "faces_detected": 0, "blinks": 0}

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"FaceAnalyzer ready | backend={self._backend}")

    async def _select_backend(self) -> str:
        try:
            import deepface
            return "deepface"
        except ImportError:
            pass
        try:
            import cv2
            return "opencv"
        except ImportError:
            pass
        return "disabled"

    # ── FRAME ANALYSIS ────────────────────────────────────────────────────────

    async def analyze_frame(self) -> Optional[Dict[str, Any]]:
        """
        Capture and analyze one webcam frame.
        Returns analysis dict or None if skipped/failed.
        """
        now = time.time()
        if (now - self._last_analysis) < self.analysis_interval:
            return self._last_result or None

        if self._backend == "disabled":
            return None

        self._last_analysis = now
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(None, self._analyze_sync)
            if result:
                self._last_result = result
                self._stats["frames_analyzed"] += 1
                if result.get("face_detected"):
                    self._stats["faces_detected"] += 1
                    if self.emotion_detector:
                        self.emotion_detector.update_from_face(
                            result.get("emotion", "neutral"),
                            result.get("emotion_confidence", 0.5),
                        )
            return result
        except Exception as e:
            logger.debug(f"Frame analysis error: {e}")
            return None

    def _analyze_sync(self) -> Optional[Dict[str, Any]]:
        """Blocking frame capture and analysis (runs in thread executor)."""
        try:
            import cv2
            cap = cv2.VideoCapture(self.device_index)
            if not cap.isOpened():
                return None
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                return None

            result = {
                "face_detected": False,
                "emotion": "neutral",
                "emotion_confidence": 0.0,
                "fatigue_level": "normal",
                "fatigue_score": 0.0,
                "attention": "focused",
                "eye_aspect_ratio": 0.3,
                "timestamp": time.time(),
            }

            if self._backend == "deepface":
                result.update(self._deepface_analyze(frame))
            else:
                result.update(self._opencv_analyze(frame))

            return result

        except Exception as e:
            logger.debug(f"Sync analysis error: {e}")
            return None

    def _deepface_analyze(self, frame) -> dict:
        try:
            from deepface import DeepFace
            analysis = DeepFace.analyze(
                frame, actions=["emotion", "age"], enforce_detection=False, silent=True
            )
            if isinstance(analysis, list):
                analysis = analysis[0]
            dominant  = analysis.get("dominant_emotion", "neutral")
            emotions  = analysis.get("emotion", {})
            confidence = emotions.get(dominant, 0) / 100.0
            ear        = self._estimate_ear_from_frame(frame)
            fatigue    = self._compute_fatigue(ear)
            return {
                "face_detected": True,
                "emotion": dominant,
                "emotion_confidence": round(confidence, 3),
                "all_emotions": {k: round(v/100, 3) for k, v in emotions.items()},
                "eye_aspect_ratio": round(ear, 3),
                "fatigue_score": round(1 - ear / 0.3, 2) if ear < 0.3 else 0.0,
                "fatigue_level": fatigue,
                "attention": "focused" if ear > 0.18 else "drowsy",
            }
        except Exception as e:
            logger.debug(f"DeepFace error: {e}")
            return {"face_detected": False}

    def _opencv_analyze(self, frame) -> dict:
        """Simpler OpenCV Haar cascade face/eye detection."""
        try:
            import cv2
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) == 0:
                return {"face_detected": False, "attention": "away"}
            x, y, w, h = faces[0]
            roi_gray = gray[y:y+h, x:x+w]
            eyes     = eye_cascade.detectMultiScale(roi_gray)
            ear      = 0.28 if len(eyes) >= 2 else 0.15
            fatigue  = self._compute_fatigue(ear)
            return {
                "face_detected": True,
                "emotion": "neutral",
                "emotion_confidence": 0.5,
                "eye_aspect_ratio": ear,
                "fatigue_level": fatigue,
                "fatigue_score": round(1 - ear / 0.3, 2) if ear < 0.3 else 0.0,
                "attention": "focused" if len(eyes) >= 2 else "drowsy",
            }
        except Exception as e:
            logger.debug(f"OpenCV analyze error: {e}")
            return {"face_detected": False}

    def _estimate_ear_from_frame(self, frame) -> float:
        """Estimate Eye Aspect Ratio using dlib landmarks if available."""
        try:
            import cv2, dlib
            detector  = dlib.get_frontal_face_detector()
            predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector(gray, 0)
            if not faces:
                return 0.28
            shape = predictor(gray, faces[0])
            # Left eye landmarks: 36-41, Right eye: 42-47
            def ear(pts):
                import numpy as np
                p = [(shape.part(i).x, shape.part(i).y) for i in pts]
                a = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
                b = np.linalg.norm(np.array(p[2]) - np.array(p[4]))
                c = np.linalg.norm(np.array(p[0]) - np.array(p[3]))
                return (a + b) / (2.0 * c)
            left_ear  = ear(range(36, 42))
            right_ear = ear(range(42, 48))
            return (left_ear + right_ear) / 2.0
        except Exception:
            return 0.28

    def _compute_fatigue(self, ear: float) -> str:
        if ear < 0.18:
            return "high"
        elif ear < 0.22:
            return "medium"
        return "normal"

    # ── BLINK DETECTION ───────────────────────────────────────────────────────

    def record_blink(self):
        now = time.time()
        self._blink_timestamps.append(now)
        self._blink_count += 1
        self._stats["blinks"] += 1
        # Keep last 60 seconds
        self._blink_timestamps = [t for t in self._blink_timestamps if now - t < 60]

    def get_blink_rate(self) -> float:
        """Blinks per minute."""
        return len(self._blink_timestamps)

    def is_fatigued(self) -> bool:
        result = self._last_result
        if result.get("fatigue_level") == "high":
            return True
        bpm = self.get_blink_rate()
        return bpm < 10 or bpm > 30   # normal: 12-20 bpm

    # ── STATS ─────────────────────────────────────────────────────────────────

    def get_last_result(self) -> Dict[str, Any]:
        return self._last_result

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend,
                "blink_rate_per_min": self.get_blink_rate(),
                "is_fatigued": self.is_fatigued()}

    def __repr__(self):
        return f"<FaceAnalyzer backend={self._backend} frames={self._stats['frames_analyzed']}>"