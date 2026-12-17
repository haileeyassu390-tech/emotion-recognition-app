"""Trainable FER2013 emotion-recognition pipeline.

The live app continues to work without a locally trained model. Install the
optional ML dependencies, train a model, then set EMOTION_MODEL_PATH to use it.
"""

from backend.ml.model import FER_EMOTIONS, EmotionModel, ModelError

__all__ = ["FER_EMOTIONS", "EmotionModel", "ModelError"]
