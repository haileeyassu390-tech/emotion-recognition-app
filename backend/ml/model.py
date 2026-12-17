"""Local model wrapper, artifact format, and inference helpers."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from backend.ml.data import FER_EMOTIONS
from backend.ml.features import DEFAULT_HOG_CONFIG, HOGConfig, extract_hog

logger = logging.getLogger(__name__)
ARTIFACT_FORMAT = "visage-fer-hog"
ARTIFACT_VERSION = 1


class ModelError(RuntimeError):
    """Raised when a model artifact cannot be loaded or used safely."""


@dataclass(frozen=True)
class Prediction:
    """Predicted FER category and a complete normalized score mapping."""

    emotion: str
    confidence: float
    scores: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "emotion": self.emotion,
            "confidence": self.confidence,
            "scores": dict(self.scores),
        }


class EmotionModel:
    """Inference adapter for a scikit-learn classifier trained by this package."""

    def __init__(self, estimator, *, config: HOGConfig = DEFAULT_HOG_CONFIG,
                 metadata: Optional[dict] = None):
        self.estimator = estimator
        self.hog_config = config
        self.metadata = metadata or {}
        self.classes = tuple(int(value) for value in estimator.classes_)
        if not self.classes or any(value < 0 or value >= len(FER_EMOTIONS) for value in self.classes):
            raise ModelError("model contains an unsupported class index")

    @classmethod
    def load(cls, path: str | Path) -> "EmotionModel":
        """Load a model artifact produced by ``backend.ml.train``."""
        artifact_path = Path(path).expanduser().resolve()
        if not artifact_path.is_file():
            raise ModelError(f"model file does not exist: {artifact_path}")
        try:
            payload = joblib.load(artifact_path)
        except Exception as exc:
            raise ModelError(f"could not read model artifact {artifact_path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format") != ARTIFACT_FORMAT:
            raise ModelError("file is not a supported Visage FER model artifact")
        if payload.get("version") != ARTIFACT_VERSION:
            raise ModelError(f"unsupported artifact version: {payload.get('version')!r}")
        raw_config = payload.get("hog_config", {})
        try:
            allowed = HOGConfig.__dataclass_fields__.keys()
            config = HOGConfig(**{key: value for key, value in raw_config.items() if key in allowed})
            estimator = payload["estimator"]
            return cls(estimator, config=config, metadata=payload.get("metadata", {}))
        except Exception as exc:
            if isinstance(exc, ModelError):
                raise
            raise ModelError(f"model artifact has invalid contents: {exc}") from exc

    @classmethod
    def from_environment(cls, variable: str = "EMOTION_MODEL_PATH") -> Optional["EmotionModel"]:
        """Load the configured model, or return None if no path was configured."""
        configured = os.environ.get(variable, "").strip()
        if not configured:
            return None
        return cls.load(configured)

    def predict(self, image: np.ndarray) -> Prediction:
        """Predict one image; scores are percentages and sum to 100."""
        vector = extract_hog(image, self.hog_config).reshape(1, -1)
        predicted = int(self.estimator.predict(vector)[0])
        if hasattr(self.estimator, "predict_proba"):
            raw = np.asarray(self.estimator.predict_proba(vector)[0], dtype=np.float64)
        elif hasattr(self.estimator, "decision_function"):
            raw = np.asarray(self.estimator.decision_function(vector), dtype=np.float64).reshape(-1)
            raw -= raw.max()
            raw = np.exp(raw)
            raw /= raw.sum()
        else:
            raw = np.ones(len(self.classes), dtype=np.float64) / len(self.classes)
        scores = {emotion: 0.0 for emotion in FER_EMOTIONS}
        for class_index, score in zip(self.classes, raw):
            scores[FER_EMOTIONS[class_index]] = max(0.0, float(score) * 100.0)
        total = sum(scores.values())
        if total > 0:
            scores = {key: value * 100.0 / total for key, value in scores.items()}
        return Prediction(
            emotion=FER_EMOTIONS[predicted],
            confidence=float(scores[FER_EMOTIONS[predicted]]),
            scores=scores,
        )


def save_artifact(estimator, path: str | Path, *, config: HOGConfig = DEFAULT_HOG_CONFIG,
                  metadata: Optional[dict] = None) -> Path:
    """Persist estimator, preprocessing parameters, and reproducibility data."""
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": ARTIFACT_FORMAT,
        "version": ARTIFACT_VERSION,
        "estimator": estimator,
        "hog_config": config.to_dict(),
        "emotions": list(FER_EMOTIONS),
        "metadata": metadata or {},
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        joblib.dump(payload, temporary, compress=3)
        temporary.replace(destination)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise ModelError(f"could not save model artifact to {destination}: {exc}") from exc
    return destination
