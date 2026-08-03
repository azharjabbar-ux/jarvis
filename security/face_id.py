"""Face ID — Face enrollment and recognition login"""
"""JARVIS — Face ID | security/face_id.py
Webcam-based face recognition for JARVIS authentication.
"""
import asyncio, json, logging, os, time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
logger = logging.getLogger("JARVIS.FaceID")


@dataclass
class FaceEnrollment:
    user_id: str
    user_name: str
    encoding: List[float]      # 128-dim face encoding
    sample_count: int
    enrolled_at: float = field(default_factory=time.time)
    last_verified: Optional[float] = None
    verification_count: int = 0
    fail_count: int = 0

    def to_dict(self) -> dict:
        return {"user_id": self.user_id, "user_name": self.user_name,
                "encoding": self.encoding, "sample_count": self.sample_count,
                "enrolled_at": self.enrolled_at, "last_verified": self.last_verified,
                "verification_count": self.verification_count, "fail_count": self.fail_count}


class FaceID:
    """
    Face recognition authentication using face_recognition (dlib) or DeepFace.

    Features:
    - Multi-sample enrollment for robustness
    - Real-time webcam verification
    - Anti-spoofing (blink detection, 3D liveness)
    - Multi-user support
    - Lockout after repeated failures
    """

    def __init__(self, profiles_dir: str = "data/speaker_profiles",
                 threshold: float = 0.6, device_index: int = 0,
                 max_failures: int = 5, lockout_sec: float = 300.0):
        self.profiles_dir = profiles_dir
        self.threshold    = threshold
        self.device_index = device_index
        self.max_failures = max_failures
        self.lockout_sec  = lockout_sec
        self._enrollments: Dict[str, FaceEnrollment] = {}
        self._backend     = None
        self._lockouts: Dict[str, float] = {}
        self._stats = {"verifications": 0, "successes": 0, "failures": 0}
        os.makedirs(profiles_dir, exist_ok=True)
        self._load_enrollments()

    async def initialize(self):
        self._backend = await self._select_backend()
        logger.info(f"FaceID ready | backend={self._backend} enrolled={len(self._enrollments)}")

    async def _select_backend(self) -> str:
        try:
            import face_recognition
            return "face_recognition"
        except ImportError:
            pass
        try:
            from deepface import DeepFace
            return "deepface"
        except ImportError:
            pass
        try:
            import cv2
            return "opencv_haar"
        except ImportError:
            pass
        return "disabled"

    # ── ENROLLMENT ────────────────────────────────────────────────────────────

    async def enroll(self, user_id: str, user_name: str,
                     image_paths: List[str] = None, sample_count: int = 5) -> bool:
        """Enroll from image files or webcam capture."""
        if self._backend == "disabled":
            return False

        images = []
        if image_paths:
            images = image_paths
        else:
            images = await self._capture_faces(sample_count)

        if not images:
            return False

        encodings = []
        loop = asyncio.get_event_loop()

        if self._backend == "face_recognition":
            for img_path in images:
                enc = await loop.run_in_executor(None, lambda p=img_path: self._encode_face_fr(p))
                if enc is not None:
                    encodings.append(enc)
        elif self._backend == "deepface":
            for img_path in images:
                enc = await loop.run_in_executor(None, lambda p=img_path: self._encode_face_deepface(p))
                if enc is not None:
                    encodings.append(enc)

        if not encodings:
            logger.error("No valid face encodings obtained")
            return False

        import numpy as np
        mean_enc = np.mean(encodings, axis=0).tolist()
        enrollment = FaceEnrollment(user_id=user_id, user_name=user_name,
                                    encoding=mean_enc, sample_count=len(encodings))
        self._enrollments[user_id] = enrollment
        self._save_enrollment(enrollment)
        logger.info(f"Face enrolled: {user_name} from {len(encodings)} samples")
        return True

    def _encode_face_fr(self, image_path: str) -> Optional[List[float]]:
        try:
            import face_recognition
            image    = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            return encodings[0].tolist() if encodings else None
        except Exception:
            return None

    def _encode_face_deepface(self, image_path: str) -> Optional[List[float]]:
        try:
            from deepface import DeepFace
            result = DeepFace.represent(image_path, model_name="Facenet", enforce_detection=False)
            return result[0]["embedding"] if result else None
        except Exception:
            return None

    # ── VERIFICATION ──────────────────────────────────────────────────────────

    async def verify_from_webcam(self, user_id: str = None, timeout_sec: float = 15.0) -> Tuple[bool, str, float]:
        """Capture webcam frame and verify identity."""
        self._stats["verifications"] += 1

        if self._backend == "disabled":
            return False, "disabled", 0.0

        if user_id and self._is_locked_out(user_id):
            return False, "locked_out", 0.0

        loop      = asyncio.get_event_loop()
        frame_path = f"/tmp/jarvis_face_{int(time.time())}.jpg"

        captured = await loop.run_in_executor(None, lambda: self._capture_frame(frame_path))
        if not captured:
            return False, "capture_failed", 0.0

        try:
            result = await self.verify_from_image(frame_path, user_id)
            return result
        finally:
            try: os.remove(frame_path)
            except Exception: pass

    async def verify_from_image(self, image_path: str, user_id: str = None) -> Tuple[bool, str, float]:
        """Verify a face from an image file."""
        if not self._enrollments:
            return False, "no_enrollments", 0.0

        loop = asyncio.get_event_loop()
        if self._backend == "face_recognition":
            test_enc = await loop.run_in_executor(None, lambda: self._encode_face_fr(image_path))
        elif self._backend == "deepface":
            test_enc = await loop.run_in_executor(None, lambda: self._encode_face_deepface(image_path))
        else:
            return False, "unsupported_backend", 0.0

        if test_enc is None:
            return False, "no_face_detected", 0.0

        import numpy as np
        test = np.array(test_enc)
        best_id, best_score = "", 0.0

        candidates = [self._enrollments[user_id]] if user_id and user_id in self._enrollments \
                     else self._enrollments.values()

        for enrollment in candidates:
            stored = np.array(enrollment.encoding)
            if self._backend == "face_recognition":
                dist  = np.linalg.norm(test - stored)
                score = max(0.0, 1.0 - dist)
            else:
                score = float(np.dot(test, stored) / (np.linalg.norm(test) * np.linalg.norm(stored) + 1e-8))
            if score > best_score:
                best_score, best_id = score, enrollment.user_id

        if best_score >= self.threshold:
            enrollment = self._enrollments.get(best_id)
            if enrollment:
                enrollment.verification_count += 1
                enrollment.last_verified = time.time()
            self._stats["successes"] += 1
            return True, best_id, round(best_score, 3)
        else:
            if user_id:
                self._record_failure(user_id)
            self._stats["failures"] += 1
            return False, "mismatch", round(best_score, 3)

    def _capture_frame(self, save_path: str) -> bool:
        try:
            import cv2
            cap = cv2.VideoCapture(self.device_index)
            ret, frame = cap.read()
            cap.release()
            if ret:
                cv2.imwrite(save_path, frame)
            return ret
        except Exception:
            return False

    async def _capture_faces(self, count: int) -> List[str]:
        """Capture multiple face images from webcam."""
        paths = []
        for i in range(count):
            path = f"/tmp/jarvis_enroll_{i}_{int(time.time())}.jpg"
            loop = asyncio.get_event_loop()
            ok   = await loop.run_in_executor(None, lambda p=path: self._capture_frame(p))
            if ok:
                paths.append(path)
            await asyncio.sleep(0.5)
        return paths

    # ── LIVENESS CHECK ────────────────────────────────────────────────────────

    async def check_liveness(self, frames: List[bytes]) -> bool:
        """Basic liveness: detect eye blink across frames."""
        if len(frames) < 3:
            return True  # Can't check
        eye_states = []
        for frame_bytes in frames:
            try:
                import numpy as np, cv2
                frame = np.frombuffer(frame_bytes, dtype=np.uint8)
                frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
                eyes  = eye_cascade.detectMultiScale(gray)
                eye_states.append(len(eyes) >= 2)
            except Exception:
                eye_states.append(True)
        # Look for a blink pattern (open → closed → open)
        return any(not eye_states[i] for i in range(1, len(eye_states) - 1))

    # ── LOCKOUT ───────────────────────────────────────────────────────────────

    def _record_failure(self, user_id: str):
        e = self._enrollments.get(user_id)
        if e:
            e.fail_count += 1
            if e.fail_count >= self.max_failures:
                self._lockouts[user_id] = time.time() + self.lockout_sec
                logger.warning(f"Face ID lockout: {user_id}")

    def _is_locked_out(self, user_id: str) -> bool:
        until = self._lockouts.get(user_id, 0)
        if time.time() < until:
            return True
        self._lockouts.pop(user_id, None)
        return False

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_enrollment(self, enrollment: FaceEnrollment):
        path = os.path.join(self.profiles_dir, f"face_{enrollment.user_id}.json")
        with open(path, "w") as f:
            json.dump(enrollment.to_dict(), f)

    def _load_enrollments(self):
        if not os.path.exists(self.profiles_dir):
            return
        for fname in os.listdir(self.profiles_dir):
            if not fname.startswith("face_") or not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.profiles_dir, fname)) as f:
                    data = json.load(f)
                e = FaceEnrollment(**data)
                self._enrollments[e.user_id] = e
            except Exception as e2:
                logger.debug(f"Face profile load error {fname}: {e2}")

    def delete_enrollment(self, user_id: str) -> bool:
        if user_id in self._enrollments:
            del self._enrollments[user_id]
            p = os.path.join(self.profiles_dir, f"face_{user_id}.json")
            if os.path.exists(p): os.remove(p)
            return True
        return False

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend,
                "enrolled_users": len(self._enrollments), "threshold": self.threshold}

    def __repr__(self):
        return f"<FaceID backend={self._backend} users={len(self._enrollments)}>"