"""
Unit tests for backend.emotion_detector.

These run without a webcam and without DeepFace/TensorFlow installed --
EmotionDetector automatically falls back to a lightweight heuristic in that
case, so the pipeline itself (detection -> classification -> FaceResult) is
still fully exercised.
"""

import numpy as np
import pytest

from backend.emotion_detector import EmotionDetector, FaceResult
from backend import config


@pytest.fixture(scope="module")
def detector():
    return EmotionDetector()


def test_cascades_load(detector):
    assert not detector.face_cascade.empty()
    assert not detector.smile_cascade.empty()


def test_detect_faces_on_blank_frame_returns_empty(detector):
    blank = np.zeros((480, 640), dtype=np.uint8)
    faces = detector.detect_faces(blank)
    assert faces == []


def test_analyze_face_on_synthetic_crop_does_not_crash(detector):
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    box = (100, 100, 150, 150)
    key, confidence, scores = detector.analyze_face(frame, box)

    assert key in config.EXPRESSIONS
    assert 0.0 <= confidence <= 100.0
    assert isinstance(scores, dict)


def test_analyze_face_handles_degenerate_zero_size_box(detector):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    key, confidence, scores = detector.analyze_face(frame, (10, 10, 0, 0))
    assert key == "neutral"
    assert confidence == 0.0


def test_face_result_to_dict_shape():
    result = FaceResult(
        face_id=1,
        box=(10, 20, 100, 120),
        expression_key="smiling",
        confidence=87.3,
        emotion_scores={"happy": 87.3, "neutral": 12.7},
    )
    d = result.to_dict()
    assert d["id"] == 1
    assert d["box"] == {"x": 10, "y": 20, "w": 100, "h": 120}
    assert d["label"] == "Smiling"
    assert d["emoji"] == "😁"
    assert d["message"] == "You are smiling! 😁"
    assert d["confidence"] == 87.3


def test_expression_keys_match_colors():
    # Every presentable expression needs a chart/overlay color, and vice versa.
    assert set(config.EXPRESSIONS.keys()) == set(config.EXPRESSION_COLORS.keys())
