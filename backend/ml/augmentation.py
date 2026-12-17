"""Deterministic, label-preserving image augmentation for training data.

Augmentation is opt-in. Only training images should be passed here; applying
transforms to validation or test images would make reported model quality less
representative. The supported transformations are deliberately mild and keep
all pixel intensities in FER2013's grayscale range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from backend.ml.data import IMAGE_HEIGHT, IMAGE_WIDTH


@dataclass(frozen=True)
class AugmentationConfig:
    """Bounds for affine, exposure, and reflection augmentations."""

    max_rotation_degrees: float = 8.0
    max_translation_fraction: float = 0.06
    min_scale: float = 0.94
    max_scale: float = 1.06
    brightness_delta: float = 12.0
    horizontal_flip_probability: float = 0.5
    border_value: int = 0

    def validate(self) -> None:
        if self.max_rotation_degrees < 0 or self.max_rotation_degrees > 45:
            raise ValueError("max_rotation_degrees must be between 0 and 45")
        if not 0 <= self.max_translation_fraction <= 0.25:
            raise ValueError("max_translation_fraction must be between 0 and 0.25")
        if self.min_scale <= 0 or self.max_scale < self.min_scale:
            raise ValueError("scale bounds must be positive and ordered")
        if self.brightness_delta < 0 or self.brightness_delta > 100:
            raise ValueError("brightness_delta must be between 0 and 100")
        if not 0 <= self.horizontal_flip_probability <= 1:
            raise ValueError("horizontal_flip_probability must be between 0 and 1")


def _validate_images_and_labels(images: np.ndarray, labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Check shapes once before augmentation starts."""
    image_array = np.asarray(images)
    label_array = np.asarray(labels, dtype=np.int64)
    if image_array.ndim != 3 or image_array.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(f"images must have shape (n, {IMAGE_HEIGHT}, {IMAGE_WIDTH})")
    if len(image_array) != len(label_array):
        raise ValueError("image and label counts do not match")
    if len(image_array) == 0:
        raise ValueError("cannot augment an empty dataset")
    if not np.isfinite(image_array).all():
        raise ValueError("images contain NaN or infinity")
    if (label_array < 0).any() or (label_array > 6).any():
        raise ValueError("labels must be integer indexes in the range 0..6")
    return np.clip(image_array, 0, 255).astype(np.uint8), label_array


def transform_one(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    config: AugmentationConfig = AugmentationConfig(),
) -> np.ndarray:
    """Create one reproducible, mildly transformed 48x48 grayscale image."""
    config.validate()
    source = np.asarray(image)
    if source.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(f"one image must have shape ({IMAGE_HEIGHT}, {IMAGE_WIDTH})")
    if not np.isfinite(source).all():
        raise ValueError("image contains non-finite values")
    source = np.clip(source, 0, 255).astype(np.uint8)
    center = (IMAGE_WIDTH / 2.0, IMAGE_HEIGHT / 2.0)
    angle = float(rng.uniform(-config.max_rotation_degrees, config.max_rotation_degrees))
    scale = float(rng.uniform(config.min_scale, config.max_scale))
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    translate_x = float(rng.uniform(-config.max_translation_fraction, config.max_translation_fraction)) * IMAGE_WIDTH
    translate_y = float(rng.uniform(-config.max_translation_fraction, config.max_translation_fraction)) * IMAGE_HEIGHT
    matrix[0, 2] += translate_x
    matrix[1, 2] += translate_y
    transformed = cv2.warpAffine(
        source,
        matrix,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=int(config.border_value),
    )
    brightness = float(rng.uniform(-config.brightness_delta, config.brightness_delta))
    transformed = np.clip(transformed.astype(np.float32) + brightness, 0, 255).astype(np.uint8)
    if rng.random() < config.horizontal_flip_probability:
        transformed = cv2.flip(transformed, 1)
    return np.ascontiguousarray(transformed)


def augment_training_data(
    images: np.ndarray,
    labels: Sequence[int],
    *,
    copies_per_image: int = 1,
    seed: int = 42,
    config: AugmentationConfig = AugmentationConfig(),
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return originals plus ``copies_per_image`` synthetic variants.

    Originals remain first in the result. This ordering is predictable and
    useful for debugging or matching feature rows back to source examples.
    """
    if copies_per_image < 0:
        raise ValueError("copies_per_image cannot be negative")
    config.validate()
    source_images, source_labels = _validate_images_and_labels(images, labels)
    if copies_per_image == 0:
        return source_images.copy(), source_labels.copy()
    rng = np.random.default_rng(seed)
    total = len(source_images) * copies_per_image
    variants: list[np.ndarray] = []
    variant_labels: list[int] = []
    done = 0
    for image, label in zip(source_images, source_labels):
        for _ in range(copies_per_image):
            variants.append(transform_one(image, rng, config=config))
            variant_labels.append(int(label))
            done += 1
            if progress is not None:
                progress(done, total)
    augmented_images = np.concatenate((source_images, np.stack(variants)), axis=0)
    augmented_labels = np.concatenate((source_labels, np.asarray(variant_labels, dtype=np.int64)))
    return augmented_images, augmented_labels
