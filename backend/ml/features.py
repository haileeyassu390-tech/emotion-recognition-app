"""Image normalization and HOG feature extraction.

HOG (Histogram of Oriented Gradients) captures local edge directions. It is
lightweight enough for CPU training and gives this project a fully local,
trainable baseline that can be compared with the bundled DeepFace model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import cv2
import numpy as np

from backend.ml.data import IMAGE_HEIGHT, IMAGE_WIDTH


@dataclass(frozen=True)
class HOGConfig:
    """Versioned HOG parameters stored alongside trained estimators."""

    image_width: int = IMAGE_WIDTH
    image_height: int = IMAGE_HEIGHT
    win_size: tuple[int, int] = (48, 48)
    block_size: tuple[int, int] = (16, 16)
    block_stride: tuple[int, int] = (8, 8)
    cell_size: tuple[int, int] = (8, 8)
    bins: int = 9
    equalize_histogram: bool = True
    normalize_pixels: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_HOG_CONFIG = HOGConfig()


def _descriptor(config: HOGConfig) -> cv2.HOGDescriptor:
    """Construct an OpenCV descriptor from a serialized configuration."""
    return cv2.HOGDescriptor(
        config.win_size,
        config.block_size,
        config.block_stride,
        config.cell_size,
        config.bins,
    )


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Accept grayscale, BGR, or RGB-like arrays and return grayscale bytes."""
    array = np.asarray(image)
    if array.ndim == 2:
        gray = array
    elif array.ndim == 3 and array.shape[2] == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    elif array.ndim == 3 and array.shape[2] == 4:
        gray = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"expected grayscale or 3/4-channel image, got shape {array.shape}")
    if gray.size == 0:
        raise ValueError("image is empty")
    if not np.isfinite(gray).all():
        raise ValueError("image contains non-finite values")
    return np.clip(gray, 0, 255).astype(np.uint8)


def prepare_image(image: np.ndarray, config: HOGConfig = DEFAULT_HOG_CONFIG) -> np.ndarray:
    """Resize and normalize one image to the trained model's input shape."""
    gray = to_grayscale(image)
    resized = cv2.resize(
        gray,
        (config.image_width, config.image_height),
        interpolation=cv2.INTER_AREA if gray.shape[0] > config.image_height else cv2.INTER_CUBIC,
    )
    if config.equalize_histogram:
        resized = cv2.equalizeHist(resized)
    return np.ascontiguousarray(resized)


def extract_hog(image: np.ndarray, config: HOGConfig = DEFAULT_HOG_CONFIG) -> np.ndarray:
    """Extract one flattened HOG vector from an image."""
    prepared = prepare_image(image, config)
    descriptor = _descriptor(config)
    vector = descriptor.compute(prepared)
    if vector is None:
        raise ValueError("OpenCV could not compute HOG features for the image")
    features = vector.reshape(-1).astype(np.float32)
    if config.normalize_pixels:
        norm = float(np.linalg.norm(features))
        if norm > 0:
            features /= norm
    return features


def extract_many(images: Iterable[np.ndarray], config: HOGConfig = DEFAULT_HOG_CONFIG,
                 *, progress=None) -> np.ndarray:
    """Extract a row-major feature matrix; progress receives done and total."""
    source = list(images)
    if not source:
        raise ValueError("at least one image is required")
    output = []
    for index, image in enumerate(source, start=1):
        output.append(extract_hog(image, config))
        if progress is not None:
            progress(index, len(source))
    matrix = np.vstack(output)
    if not np.isfinite(matrix).all():
        raise ValueError("extracted features contain non-finite values")
    return matrix


def feature_length(config: HOGConfig = DEFAULT_HOG_CONFIG) -> int:
    """Return the HOG vector length for a configuration."""
    blank = np.zeros((config.image_height, config.image_width), dtype=np.uint8)
    return int(_descriptor(config).compute(blank).size)
