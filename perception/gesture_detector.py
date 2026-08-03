"""Gesture Detector — Hand gesture recognition via MediaPipe"""
"""JARVIS — Gesture Detector | perception/gesture_detector.py
Hand gesture recognition via MediaPipe for touchless JARVIS control.
"""
import asyncio, logging, time, threading
from typing import Any, Callable, Dict, List, Optional
logger = logging.getLogger("JARVIS.GestureDetector")

# Gesture → action mapping
GESTURE_ACTIONS = {
    "open_hand":   "activate",
    "thumbs_up":   "confirm",
    "thumbs_down": "cancel",
    "wave":        "activate",
    "peace":       "screenshot",
    "fist":        "pause",
    "point_up":    "scroll_up",
    "point_down":  "scroll_down",
}


class GestureDetector:
    """
    Detects hand gestures via webcam using MediaPipe Hands.

    Supported gestures:
    - Open hand  → Activate JARVIS
    - Thumbs up  → Confirm action
    - Thumbs down → Cancel action
    - Wave       → Activate JARVIS
    - Peace sign → Take screenshot
    - Fist       → Pause/Stop
    - Point up/down → Scroll

    Fires async callbacks when gestures are detected.
    """

    def __init__(
        self,
        callback: Callable = None,
        device_index: int = 0,
        sensitivity: float = 0.7,
        cooldown_sec: float = 1.5,
    ):
        self.callback       = callback
        self.device_index   = device_index
        self.sensitivity    = sensitivity
        self.cooldown_sec   = cooldown_sec
        self._running       = False
        self._thread: Optional[threading.Thread] = None
        self._loop          = None
        self._last_gesture  = ""
        self._last_detect   = 0.0
        self._backend       = None
        self._stats = {"gestures_detected": 0, "by_type": {}}

    async def initialize(self):
        self._backend = await self._check_backend()
        logger.info(f"GestureDetector ready | backend={self._backend}")

    async def _check_backend(self) -> str:
        try:
            import mediapipe
            return "mediapipe"
        except ImportError:
            return "disabled"

    async def start(self):
        if self._backend == "disabled":
            logger.warning("GestureDetector disabled — install mediapipe")
            return
        self._running = True
        self._loop    = asyncio.get_event_loop()
        self._thread  = threading.Thread(target=self._capture_loop, daemon=True, name="GestureThread")
        self._thread.start()
        logger.info("GestureDetector started")

    async def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _capture_loop(self):
        try:
            import cv2, mediapipe as mp
            mp_hands = mp.solutions.hands
            hands    = mp_hands.Hands(
                static_image_mode=False, max_num_hands=1,
                min_detection_confidence=self.sensitivity,
                min_tracking_confidence=0.5,
            )
            cap = cv2.VideoCapture(self.device_index)
            logger.info("MediaPipe gesture capture running...")
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        gesture = self._classify_gesture(hand_landmarks.landmark)
                        if gesture:
                            self._on_gesture(gesture)
                time.sleep(0.05)
            cap.release()
            hands.close()
        except Exception as e:
            logger.error(f"Gesture capture error: {e}")

    def _classify_gesture(self, landmarks) -> Optional[str]:
        """Classify hand gesture from MediaPipe landmarks."""
        try:
            # Landmark indices: 0=wrist, 4=thumb_tip, 8=index_tip, 12=middle_tip, 16=ring_tip, 20=pinky_tip
            # MCP joints: 5=index_mcp, 9=middle_mcp, 13=ring_mcp, 17=pinky_mcp
            thumb_tip   = landmarks[4]
            index_tip   = landmarks[8]
            middle_tip  = landmarks[12]
            ring_tip    = landmarks[16]
            pinky_tip   = landmarks[20]
            index_mcp   = landmarks[5]
            middle_mcp  = landmarks[9]
            ring_mcp    = landmarks[13]
            pinky_mcp   = landmarks[17]
            wrist       = landmarks[0]

            # Finger extended: tip.y < mcp.y (in image coords, y increases downward)
            index_up  = index_tip.y  < index_mcp.y
            middle_up = middle_tip.y < middle_mcp.y
            ring_up   = ring_tip.y   < ring_mcp.y
            pinky_up  = pinky_tip.y  < pinky_mcp.y
            thumb_up  = thumb_tip.x  < landmarks[3].x   # thumb extends sideways

            fingers_up = sum([index_up, middle_up, ring_up, pinky_up])

            # Open hand: all 4 fingers up
            if fingers_up == 4 and thumb_up:
                return "open_hand"
            # Fist: no fingers up
            if fingers_up == 0:
                return "fist"
            # Thumbs up: only thumb extended, hand upright
            if not index_up and not middle_up and fingers_up == 0:
                if thumb_tip.y < wrist.y:
                    return "thumbs_up"
                else:
                    return "thumbs_down"
            # Peace: index + middle up only
            if index_up and middle_up and not ring_up and not pinky_up:
                return "peace"
            # Point up: only index up
            if index_up and not middle_up and not ring_up and not pinky_up:
                if index_tip.y < wrist.y - 0.1:
                    return "point_up"
                return "point_down"
        except Exception:
            pass
        return None

    def _on_gesture(self, gesture: str):
        now = time.time()
        if gesture == self._last_gesture and (now - self._last_detect) < self.cooldown_sec:
            return
        self._last_gesture = gesture
        self._last_detect  = now
        self._stats["gestures_detected"] += 1
        self._stats["by_type"][gesture] = self._stats["by_type"].get(gesture, 0) + 1
        action = GESTURE_ACTIONS.get(gesture, gesture)
        logger.info(f"✋ Gesture detected: {gesture} → action={action}")
        if self.callback and self._loop and self._loop.is_running():
            import asyncio
            asyncio.run_coroutine_threadsafe(
                self.callback(gesture, action), self._loop
            )

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend}

    def __repr__(self):
        return f"<GestureDetector backend={self._backend} detected={self._stats['gestures_detected']}>"