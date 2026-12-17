"""
Facial detection and expression-classification logic.

Pipeline for each detected face:
  1. OpenCV Haar cascades locate faces in the frame (fast, classic CV).
  2. A Haar smile cascade inspects the lower half of the face crop and
     reports how wide the detected smile is relative to the face -- a cheap
     proxy for "closed grin" vs. "wide, open laugh".
  3. DeepFace's pretrained CNN scores the 7 standard emotions (angry,
     disgust, fear, happy, neutral, sad, surprise) for the face crop.
  4. When "happy" is the dominant emotion, the smile-width signal from step 2
     refines the result into "Smiling" or "Laughing". These two describe an
     observed facial movement, not a verified internal feeling -- someone
     can smile without being happy, which is why they're kept distinct from
     the emotion categories.

This module has no Flask/camera dependencies, so it can be imported and
unit-tested on its own (see tests/test_emotion_detector.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from backend import config

logger = logging.getLogger(__name__)

# DeepFace is imported lazily because importing it pulls in TensorFlow,
# which is slow and heavy. This keeps module import, `--help`, and unit
# tests fast, and lets the rest of the app still run (via a fallback
# estimator) even before `pip install deepface tf-keras` has finished.
_deepface_module = None
_deepface_import_error: Optional[str] = None


def _get_deepface():
    global _deepface_module, _deepface_import_error
    if _deepface_module is not None:
        return _deepface_module
    if _deepface_import_error is not None:
        return None
    try:
        from deepface import DeepFace  # noqa: local import by design
        _deepface_module = DeepFace
        return _deepface_module
    except Exception as exc:  # pragma: no cover - environment dependent
        _deepface_import_error = str(exc)
        logger.warning(
            "DeepFace is unavailable (%s). Falling back to a lightweight "
            "smile-based estimator until it's installed.", exc,
        )
        return None


@dataclass
class FaceResult:
    """One detected face's classification for a single analysis cycle."""

    face_id: int
    box: tuple              # (x, y, w, h) in frame pixel coordinates
    expression_key: str      # key into config.EXPRESSIONS / EXPRESSION_COLORS
    confidence: float        # 0-100
    emotion_scores: dict = field(default_factory=dict)  # raw 7-class scores

    @property
    def label(self) -> str:
        return config.EXPRESSIONS[self.expression_key]["label"]

    @property
    def emoji(self) -> str:
        return config.EXPRESSIONS[self.expression_key]["emoji"]

    @property
    def message(self) -> str:
        return config.EXPRESSIONS[self.expression_key]["message"]

    @property
    def color(self) -> str:
        return config.EXPRESSION_COLORS[self.expression_key]

    def to_dict(self) -> dict:
        x, y, w, h = self.box
        return {
            "id": self.face_id,
            "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "expression": self.expression_key,
            "label": self.label,
            "emoji": self.emoji,
            "message": self.message,
            "color": self.color,
            "confidence": round(float(self.confidence), 1),
            "emotion_scores": {
                k: round(float(v), 1) for k, v in self.emotion_scores.items()
            },
        }


class EmotionDetector:
    """Loads cascades once; exposes functions that take frames/crops and
    return structured results. Deliberately stateless beyond its models so
    it's easy to reason about and test."""

    def __init__(self):
        cascade_dir = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cascade_dir + config.HAAR_FACE_CASCADE)
        self.smile_cascade = cv2.CascadeClassifier(cascade_dir + config.HAAR_SMILE_CASCADE)

        if self.face_cascade.empty():
            raise RuntimeError("Could not load the Haar face cascade from OpenCV's data directory.")
        if self.smile_cascade.empty():
            raise RuntimeError("Could not load the Haar smile cascade from OpenCV's data directory.")

        self.deepface_available = _get_deepface() is not None
        self.local_model = None
        try:
            # Imported lazily so the app can still start if optional
            # scikit-learn/joblib dependencies have not been installed.
            from backend.ml.model import EmotionModel
            self.local_model = EmotionModel.from_environment()
        except Exception as exc:
            logger.warning("Configured local emotion model could not be loaded: %s", exc)
        self.local_model_available = self.local_model is not None

    # ---------------------------------------------------------------- faces
    def detect_faces(self, gray_frame: np.ndarray):
        """Return up to MAX_FACES face boxes as (x, y, w, h), largest first."""
        faces = self.face_cascade.detectMultiScale(
            gray_frame, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
        )
        faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
        return [tuple(int(v) for v in f) for f in faces[: config.MAX_FACES]]

    # --------------------------------------------------------------- smile
    def _smile_width_ratio(self, face_gray: np.ndarray) -> float:
        """Looks for a smile in the lower half of a face crop; returns the
        widest match's width as a fraction of face width (0.0 if none found)."""
        h, w = face_gray.shape[:2]
        if h == 0 or w == 0:
            return 0.0
        mouth_region = face_gray[int(h * 0.55):, :]
        smiles = self.smile_cascade.detectMultiScale(
            mouth_region,
            scaleFactor=1.6,
            minNeighbors=config.SMILE_MIN_NEIGHBORS,
            minSize=(max(1, int(w * 0.25)), max(1, int(w * 0.12))),
        )
        if len(smiles) == 0:
            return 0.0
        widest = max(smiles, key=lambda s: s[2])
        return float(widest[2]) / float(w)

    # ------------------------------------------------------------- emotion
    def _analyze_emotion_deepface(self, face_bgr: np.ndarray) -> Optional[dict]:
        DeepFace = _get_deepface()
        if DeepFace is None:
            return None
        try:
            result = DeepFace.analyze(
                face_bgr,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="skip",
                silent=True,
            )
        except Exception as exc:
            logger.debug("DeepFace analyze(detector_backend='skip') failed (%s); retrying.", exc)
            try:
                result = DeepFace.analyze(
                    face_bgr, actions=["emotion"], enforce_detection=False, silent=True
                )
            except Exception as exc2:
                logger.warning("DeepFace analyze failed: %s", exc2)
                return None

        if isinstance(result, list):
            result = result[0] if result else None
        if not result:
            return None
        return result.get("emotion")

    def _analyze_emotion_fallback(self, face_gray: np.ndarray) -> dict:
        """Used only if DeepFace/TensorFlow isn't installed yet, so the rest
        of the app (camera, UI, API, charting) is still fully exercisable.
        This is a coarse heuristic, not a trained classifier -- installing
        DeepFace is strongly recommended for real use."""
        smile_ratio = self._smile_width_ratio(face_gray)
        happy = min(95.0, smile_ratio * 180.0)
        neutral = max(5.0, 100.0 - happy)
        return {
            "angry": 0.0, "disgust": 0.0, "fear": 0.0,
            "happy": happy, "neutral": neutral, "sad": 0.0, "surprise": 0.0,
        }

    def _analyze_emotion_local(self, face_bgr: np.ndarray) -> Optional[dict]:
        """Run an optional locally trained FER model on one face crop."""
        if self.local_model is None:
            return None
        try:
            prediction = self.local_model.predict(face_bgr)
            return {name: float(score) for name, score in prediction.scores.items()}
        except Exception as exc:
            logger.warning("Local emotion model inference failed: %s", exc)
            return None

    # --------------------------------------------------------------- public
    def analyze_face(self, frame_bgr: np.ndarray, box):
        """Runs the full pipeline for one detected face box.
        Returns (expression_key, confidence_0_100, raw_emotion_scores)."""
        x, y, w, h = box
        face_bgr = frame_bgr[max(0, y):y + h, max(0, x):x + w]
        if face_bgr.size == 0:
            return "neutral", 0.0, {k: 0.0 for k in ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")}

        face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        emotion_scores = self._analyze_emotion_local(face_bgr)
        if emotion_scores is None:
            emotion_scores = self._analyze_emotion_deepface(face_bgr)
        if emotion_scores is None:
            emotion_scores = self._analyze_emotion_fallback(face_gray)

        dominant = max(emotion_scores, key=emotion_scores.get)
        confidence = float(emotion_scores[dominant])

        if dominant == "happy":
            # Smile cascades can fire on non-smiling faces, and emotion models
            # can give "happy" a narrow lead over anger or another category.
            # Only let the movement heuristic override the label when the
            # emotion classifier itself is reasonably sure about happy.
            other_scores = [
                float(score) for emotion, score in emotion_scores.items()
                if emotion != "happy"
            ]
            runner_up = max(other_scores, default=0.0)
            angry_score = float(emotion_scores.get("angry", 0.0))
            happy_is_clear = (
                confidence >= config.SMILE_MIN_HAPPY_CONFIDENCE
                and confidence - runner_up >= config.SMILE_MIN_HAPPY_MARGIN
                and angry_score <= config.SMILE_MAX_ANGRY_CONFIDENCE
            )
            if not happy_is_clear:
                return "happy", confidence, emotion_scores

            smile_ratio = self._smile_width_ratio(face_gray)
            if smile_ratio >= config.LAUGH_WIDTH_RATIO_THRESHOLD:
                return "laughing", confidence, emotion_scores
            if smile_ratio >= config.SMILE_WIDTH_RATIO_THRESHOLD:
                return "smiling", confidence, emotion_scores
            return "happy", confidence, emotion_scores

        key = dominant if dominant in config.EXPRESSIONS else "neutral"
        return key, confidence, emotion_scores
