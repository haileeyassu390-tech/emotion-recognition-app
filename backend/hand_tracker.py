"""Optional MediaPipe task for hand landmarks and finger counting."""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import cv2

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _model_path() -> Path:
    """Download the official model once into the user's local cache."""
    path = Path.home() / ".cache" / "visage" / "hand_landmarker.task"
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with urlopen(MODEL_URL, timeout=30) as response:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary_path = Path(output.name)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if temporary_path.stat().st_size <= 1_000_000:
            raise RuntimeError("The downloaded hand model was incomplete.")
        temporary_path.replace(path)
        return path
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class HandTracker:
    """Track up to two hands and estimate how many fingers are extended."""

    def __init__(self):
        self._landmarker = None
        self._mp = None
        self._vision = None
        self.available = False
        self.installed = False
        self._initialization_attempted = False
        self.error = "Install MediaPipe to enable hand tracking."
        self._last_timestamp_ms = 0
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            self._mp = mp
            self._vision = vision
            self.installed = True
            self.error = "Start the camera to initialize hand tracking."
        except Exception as exc:  # optional dependency; app still runs without it
            logger.info("Hand tracking dependency unavailable: %s", exc)

    def _initialize(self):
        self._initialization_attempted = True
        try:
            options = self._vision.HandLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(model_asset_path=str(_model_path())),
                running_mode=self._vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = self._vision.HandLandmarker.create_from_options(options)
            self.available = True
            self.error = None
        except Exception as exc:  # model/network unavailable; camera remains usable
            self.error = "Hand model could not load. Check internet access and restart the app."
            logger.info("Hand tracking unavailable: %s", exc)

    def detect(self, frame_bgr):
        if not self.available and self.installed and not self._initialization_attempted:
            self._initialize()
        if not self.available:
            return []

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        detected = []

        for index, hand_landmarks in enumerate(result.hand_landmarks or []):
            points = [
                (min(width - 1, max(0, int(point.x * width))),
                 min(height - 1, max(0, int(point.y * height))))
                for point in hand_landmarks
            ]
            label = "Hand " + str(index + 1)
            if result.handedness and index < len(result.handedness):
                label = result.handedness[index][0].category_name
            count = self._count_fingers(hand_landmarks, label)
            xs, ys = zip(*points)
            detected.append({
                "label": label,
                "finger_count": count,
                "box": [min(xs), min(ys), max(xs), max(ys)],
                "landmarks": points,
            })
        return detected

    @staticmethod
    def _count_fingers(landmarks, handedness):
        # The camera frame is mirrored for a natural selfie view.
        thumb_is_open = (
            landmarks[4].x > landmarks[3].x
            if handedness.lower() == "left"
            else landmarks[4].x < landmarks[3].x
        )
        count = int(thumb_is_open)
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            count += int(landmarks[tip].y < landmarks[pip].y)
        return count

    def draw(self, frame, detected_hands):
        connections = (
            (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
            (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        )
        for hand in detected_hands:
            points = hand["landmarks"]
            for start, end in connections:
                cv2.line(frame, points[start], points[end], (41, 211, 199), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame, point, 3, (245, 250, 250), -1, cv2.LINE_AA)
            x1, y1, _, _ = hand["box"]
            label = f'{hand["label"]}: {hand["finger_count"]} fingers'
            text_y = max(22, y1 - 8)
            cv2.rectangle(frame, (x1, text_y - 20), (x1 + 155, text_y + 3), (15, 24, 32), -1)
            cv2.putText(frame, label, (x1 + 5, text_y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (41, 211, 199), 1, cv2.LINE_AA)
        return frame

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
            self.available = False
