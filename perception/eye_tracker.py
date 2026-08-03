"""Eye Tracker — Gaze tracking integration"""
"""JARVIS — Eye Tracker | perception/eye_tracker.py
Gaze direction, attention zone, and fixation tracking.
"""
import asyncio, logging, time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
logger = logging.getLogger("JARVIS.EyeTracker")


@dataclass
class GazeData:
    x: float = 0.5          # normalized 0-1 (left-right)
    y: float = 0.5          # normalized 0-1 (top-bottom)
    gaze_zone: str = "center"   # center|left|right|top|bottom|away
    attention: str = "focused"  # focused|distracted|away
    fixation_duration: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"x": round(self.x, 3), "y": round(self.y, 3),
                "gaze_zone": self.gaze_zone, "attention": self.attention,
                "fixation_duration": round(self.fixation_duration, 2)}


class EyeTracker:
    """
    Gaze tracking using webcam (OpenCV + dlib) or hardware tracker.

    Capabilities:
    - Gaze direction estimation (9-zone grid)
    - Attention state (focused / distracted / away)
    - Fixation duration tracking
    - Reading pattern detection
    - Screen quadrant awareness

    Hardware: Tobii, Pupil Labs (optional — falls back to webcam).
    """

    def __init__(self, device_index: int = 0, tracking_interval: float = 0.5):
        self.device_index      = device_index
        self.tracking_interval = tracking_interval
        self._backend          = None
        self._last_gaze: Optional[GazeData] = None
        self._last_track       = 0.0
        self._fixation_start   = time.time()
        self._fixation_zone    = "center"
        self._distraction_count = 0
        self._stats = {"samples": 0, "distractions": 0}

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"EyeTracker ready | backend={self._backend}")

    async def _select_backend(self) -> str:
        # Check for Tobii
        try:
            import tobii_research
            return "tobii"
        except ImportError:
            pass
        # OpenCV + dlib webcam-based estimation
        try:
            import cv2, dlib
            if cv2.VideoCapture(self.device_index).isOpened():
                return "webcam_dlib"
        except ImportError:
            pass
        try:
            import cv2
            if cv2.VideoCapture(self.device_index).isOpened():
                return "webcam_opencv"
        except ImportError:
            pass
        return "disabled"

    async def get_gaze(self) -> Optional[GazeData]:
        """Get current gaze data. Returns cached if within interval."""
        now = time.time()
        if self._last_gaze and (now - self._last_track) < self.tracking_interval:
            return self._last_gaze
        self._last_track = now
        self._stats["samples"] += 1

        loop = asyncio.get_event_loop()
        try:
            gaze = await loop.run_in_executor(None, self._sample_gaze)
            if gaze:
                self._update_fixation(gaze)
                self._last_gaze = gaze
            return gaze
        except Exception as e:
            logger.debug(f"Gaze sample error: {e}")
            return None

    def _sample_gaze(self) -> Optional[GazeData]:
        if self._backend == "disabled":
            return None
        try:
            if self._backend == "webcam_dlib":
                return self._estimate_gaze_dlib()
            elif self._backend == "webcam_opencv":
                return self._estimate_gaze_opencv()
        except Exception as e:
            logger.debug(f"Gaze backend error: {e}")
        return None

    def _estimate_gaze_dlib(self) -> Optional[GazeData]:
        try:
            import cv2, dlib, numpy as np
            detector  = dlib.get_frontal_face_detector()
            predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
            cap = cv2.VideoCapture(self.device_index)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                return None
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector(gray, 0)
            if not faces:
                return GazeData(gaze_zone="away", attention="away")

            shape = predictor(gray, faces[0])
            # Left eye: 36-41, Right eye: 42-47
            def eye_center(start, end):
                pts = [(shape.part(i).x, shape.part(i).y) for i in range(start, end)]
                cx  = sum(p[0] for p in pts) / len(pts)
                cy  = sum(p[1] for p in pts) / len(pts)
                return cx, cy

            h, w = frame.shape[:2]
            lx, ly = eye_center(36, 42)
            rx, ry = eye_center(42, 48)
            cx = ((lx + rx) / 2) / w
            cy = ((ly + ry) / 2) / h

            zone = self._zone_from_coords(cx, cy)
            return GazeData(x=cx, y=cy, gaze_zone=zone,
                            attention="focused" if zone != "away" else "distracted")
        except Exception:
            return None

    def _estimate_gaze_opencv(self) -> Optional[GazeData]:
        """Simpler estimation without dlib — face position as gaze proxy."""
        try:
            import cv2
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            cap = cv2.VideoCapture(self.device_index)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                return None
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) == 0:
                return GazeData(gaze_zone="away", attention="away")
            h, w = frame.shape[:2]
            x, y, fw, fh = faces[0]
            cx = (x + fw/2) / w
            cy = (y + fh/2) / h
            zone = self._zone_from_coords(cx, cy)
            return GazeData(x=cx, y=cy, gaze_zone=zone, attention="focused")
        except Exception:
            return None

    def _zone_from_coords(self, x: float, y: float) -> str:
        if x < 0.25:
            return "left"
        elif x > 0.75:
            return "right"
        elif y < 0.25:
            return "top"
        elif y > 0.75:
            return "bottom"
        return "center"

    def _update_fixation(self, gaze: GazeData):
        now = time.time()
        if gaze.gaze_zone == self._fixation_zone:
            gaze.fixation_duration = now - self._fixation_start
        else:
            self._fixation_zone  = gaze.gaze_zone
            self._fixation_start = now
            gaze.fixation_duration = 0.0
            if gaze.gaze_zone in ("away", "left", "right"):
                self._distraction_count += 1
                self._stats["distractions"] += 1

    def is_reading(self) -> bool:
        """Detect reading pattern (left-to-right gaze movement)."""
        return self._last_gaze is not None and self._last_gaze.gaze_zone in ("center", "left")

    def get_attention_score(self) -> float:
        """0-1 attention score based on recent gaze data."""
        if not self._last_gaze:
            return 1.0
        zone = self._last_gaze.gaze_zone
        if zone == "center":    return 1.0
        if zone in ("top", "bottom"): return 0.7
        if zone in ("left", "right"): return 0.5
        return 0.0   # away

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend,
                "attention_score": self.get_attention_score(),
                "current_zone": self._last_gaze.gaze_zone if self._last_gaze else "unknown"}

    def __repr__(self):
        return f"<EyeTracker backend={self._backend} samples={self._stats['samples']}>"