"""
Threaded webcam capture + periodic emotion analysis + MJPEG streaming.

Design:
  - A capture thread continuously grabs frames from the webcam at the
    camera's natural rate and stores the latest one.
  - A separate analysis thread wakes up every ANALYSIS_INTERVAL_SECONDS,
    takes a snapshot of the latest frame, runs face detection + emotion
    classification on it, and publishes the results. Running the heavier
    model on a timer (instead of every single frame) is what keeps the
    video feed smooth while still updating "continuously" at a pace a
    person can easily follow.
  - The Flask route streams frames via a generator that overlays the most
    recently published results onto each frame before encoding it as JPEG.

A monotonically increasing "generation" counter guards against a stale
thread from a previous start()/stop() cycle acting on a camera handle it
no longer owns.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from backend import config
from backend.emotion_detector import EmotionDetector, FaceResult
from backend.hand_tracker import HandTracker

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the webcam can't be opened or read from."""


class VideoCamera:
    def __init__(self):
        self._detector = EmotionDetector()
        self._hand_tracker = HandTracker()
        self._cap: Optional[cv2.VideoCapture] = None

        self._lock = threading.Lock()
        self._running = False
        self._generation = 0

        self._current_frame: Optional[np.ndarray] = None
        self._latest_results: list = []
        self._latest_hands: list = []
        self._next_face_id = 1

        self._history = deque(maxlen=config.HISTORY_MAX_LENGTH)
        self._emotion_counts = {key: 0 for key in config.EXPRESSIONS}
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------- control
    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def deepface_available(self) -> bool:
        return self._detector.deepface_available

    @property
    def classifier_available(self) -> bool:
        return self._detector.deepface_available or self._detector.local_model_available

    @property
    def hand_tracking_available(self) -> bool:
        return self._hand_tracker.available

    @property
    def hand_tracking_installed(self) -> bool:
        return self._hand_tracker.installed

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            cap = cv2.VideoCapture(config.CAMERA_INDEX)
            if not cap.isOpened():
                cap.release()
                self._last_error = (
                    "Could not access the webcam. Check that it's connected, not in "
                    "use by another application, and that camera permission is granted "
                    "to this app/browser."
                )
                raise CameraError(self._last_error)

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

            self._cap = cap
            self._running = True
            self._last_error = None
            self._generation += 1
            generation = self._generation

        threading.Thread(target=self._capture_loop, args=(generation,), daemon=True).start()
        threading.Thread(target=self._analysis_loop, args=(generation,), daemon=True).start()
        logger.info("Camera started (generation %s).", generation)

    def stop(self) -> None:
        with self._lock:
            self._running = False
            cap, self._cap = self._cap, None
            self._current_frame = None
            self._latest_results = []
            self._latest_hands = []
        if cap is not None:
            cap.release()
        logger.info("Camera stopped.")

    def reset(self) -> None:
        """Clears accumulated stats/history without touching the camera's on/off state."""
        with self._lock:
            self._history.clear()
            self._emotion_counts = {key: 0 for key in config.EXPRESSIONS}
            self._next_face_id = 1
            self._latest_results = []
        logger.info("Stats reset.")

    # ------------------------------------------------------------- capture
    def _capture_loop(self, generation: int) -> None:
        while True:
            with self._lock:
                if not self._running or self._cap is None or generation != self._generation:
                    return
                cap = self._cap
            try:
                ok, frame = cap.read()
            except Exception:
                return
            if not ok or frame is None:
                with self._lock:
                    if generation == self._generation:
                        self._last_error = "Lost connection to the webcam."
                time.sleep(0.2)
                continue
            frame = cv2.flip(frame, 1)  # mirror -- feels natural, like a selfie camera
            with self._lock:
                if generation != self._generation:
                    return
                self._current_frame = frame
            time.sleep(max(0.0, 1.0 / (config.STREAM_FPS_LIMIT * 2)))

    # ------------------------------------------------------------ analysis
    def _match_face_id(self, box, previous) -> int:
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        best_id, best_dist = None, config.FACE_MATCH_MAX_DISTANCE
        for prev in previous:
            px, py, pw, ph = prev.box
            pcx, pcy = px + pw / 2, py + ph / 2
            dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist, best_id = dist, prev.face_id
        if best_id is not None:
            return best_id
        new_id = self._next_face_id
        self._next_face_id += 1
        return new_id

    def _analysis_loop(self, generation: int) -> None:
        while True:
            with self._lock:
                if not self._running or generation != self._generation:
                    return
                frame = None if self._current_frame is None else self._current_frame.copy()
                previous_results = list(self._latest_results)

            if frame is None:
                time.sleep(0.1)
                continue

            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                boxes = self._detector.detect_faces(gray)

                results = []
                for box in boxes:
                    face_id = self._match_face_id(box, previous_results)
                    expression_key, confidence, scores = self._detector.analyze_face(frame, box)
                    result = FaceResult(face_id, box, expression_key, confidence, scores)
                    results.append(result)
                hands = self._hand_tracker.detect(frame)

                with self._lock:
                    if generation != self._generation:
                        return
                    self._latest_results = results
                    self._latest_hands = hands
                    self._last_error = None
                    for result in results:
                        self._emotion_counts[result.expression_key] = (
                            self._emotion_counts.get(result.expression_key, 0) + 1
                        )
                        self._history.appendleft({
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                            **result.to_dict(),
                        })
            except Exception as exc:  # keep the analysis thread alive no matter what
                logger.exception("Analysis loop error: %s", exc)
                with self._lock:
                    if generation == self._generation:
                        self._last_error = f"Analysis error: {exc}"

            time.sleep(config.ANALYSIS_INTERVAL_SECONDS)

    # --------------------------------------------------------------- output
    def _draw_overlay(self, frame: np.ndarray, results, hands=None) -> np.ndarray:
        annotated = frame.copy()
        for r in results:
            x, y, w, h = r.box
            color_bgr = _hex_to_bgr(r.color)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color_bgr, 2)
            text = f"{r.label} {r.confidence:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(th + 14, y)
            cv2.rectangle(annotated, (x, label_y - th - 14), (x + tw + 10, label_y), color_bgr, -1)
            cv2.putText(annotated, text, (x + 5, label_y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if not results:
            cv2.putText(annotated, "No face detected", (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 165, 255), 2, cv2.LINE_AA)
        self._hand_tracker.draw(annotated, hands or [])
        return annotated

    def generate_mjpeg(self):
        """Generator yielding multipart JPEG chunks for the /video_feed route."""
        frame_interval = 1.0 / config.STREAM_FPS_LIMIT
        while True:
            with self._lock:
                if not self._running:
                    return
                frame = None if self._current_frame is None else self._current_frame.copy()
                results = list(self._latest_results)
                hands = list(self._latest_hands)

            if frame is None:
                time.sleep(0.05)
                continue

            annotated = self._draw_overlay(frame, results, hands)
            ok, buffer = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
            )
            if not ok:
                continue
            chunk = buffer.tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + chunk + b"\r\n")
            time.sleep(frame_interval)

    def get_status(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "deepface_available": self._detector.deepface_available,
                "local_model_available": self._detector.local_model_available,
                "classifier_available": self.classifier_available,
                "hand_tracking_available": self._hand_tracker.available,
                "hand_tracking_installed": self._hand_tracker.installed,
                "hand_tracking_error": self._hand_tracker.error,
                "faces": [r.to_dict() for r in self._latest_results],
                "hands": [
                    {key: hand[key] for key in ("label", "finger_count", "box")}
                    for hand in self._latest_hands
                ],
                "emotion_counts": dict(self._emotion_counts),
                "history": list(self._history)[:50],  # most recent 50 entries, newest first
                "error": self._last_error,
            }


def _hex_to_bgr(hex_color: str):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)
