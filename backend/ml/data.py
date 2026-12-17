"""Input validation and dataset utilities for FER2013 CSV files.

FER2013 CSV files conventionally contain ``emotion``, ``pixels`` and
``Usage`` columns. Pixel values are space-separated grayscale intensities for
a 48 by 48 image. This module also accepts a ``usage`` column and a subset of
common column aliases. It keeps row parsing strict and reports row numbers so
bad data can be fixed instead of silently changing labels.
"""

from __future__ import annotations

import csv
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)
IMAGE_WIDTH = 48
IMAGE_HEIGHT = 48
PIXEL_COUNT = IMAGE_WIDTH * IMAGE_HEIGHT
FER_EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
USAGE_TO_SPLIT = {
    "training": "train",
    "train": "train",
    "publictest": "validation",
    "public_test": "validation",
    "validation": "validation",
    "valid": "validation",
    "privatetest": "test",
    "private_test": "test",
    "test": "test",
}


class DatasetError(ValueError):
    """Raised when a dataset row or schema is malformed."""


@dataclass(frozen=True)
class FERRecord:
    """One validated image and its original CSV metadata."""

    label: int
    image: np.ndarray
    split: Optional[str]
    row_number: int

    @property
    def emotion(self) -> str:
        return FER_EMOTIONS[self.label]


@dataclass
class DatasetSummary:
    """Counts and quality observations collected while reading a dataset."""

    path: str
    rows_seen: int = 0
    rows_loaded: int = 0
    malformed_rows: int = 0
    split_counts: dict[str, int] = None
    label_counts: dict[str, int] = None

    def __post_init__(self):
        if self.split_counts is None:
            self.split_counts = {"train": 0, "validation": 0, "test": 0, "unspecified": 0}
        if self.label_counts is None:
            self.label_counts = {name: 0 for name in FER_EMOTIONS}

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "rows_seen": self.rows_seen,
            "rows_loaded": self.rows_loaded,
            "malformed_rows": self.malformed_rows,
            "split_counts": dict(self.split_counts),
            "label_counts": dict(self.label_counts),
        }


def normalize_header(header: Sequence[str]) -> dict[str, int]:
    """Return canonical column indexes after normalizing common headers."""
    aliases = {
        "emotion": {"emotion", "label", "class", "target"},
        "pixels": {"pixels", "pixel", "image", "data"},
        "usage": {"usage", "split", "partition", "set"},
    }
    found: dict[str, int] = {}
    for index, raw in enumerate(header):
        name = raw.strip().lower().replace("-", "_").replace(" ", "_")
        for canonical, options in aliases.items():
            if name in options:
                found.setdefault(canonical, index)
    if "emotion" not in found or "pixels" not in found:
        raise DatasetError(
            "CSV must have emotion/label and pixels/image columns; "
            f"found columns: {', '.join(header)}"
        )
    return found


def parse_label(value: str, row_number: int) -> int:
    """Convert a numeric FER label or a recognized emotion name to an index."""
    text = value.strip().lower()
    if text in FER_EMOTIONS:
        return FER_EMOTIONS.index(text)
    try:
        label = int(text)
    except ValueError as exc:
        raise DatasetError(f"row {row_number}: invalid emotion label {value!r}") from exc
    if label < 0 or label >= len(FER_EMOTIONS):
        raise DatasetError(f"row {row_number}: label {label} is outside 0..6")
    return label


def parse_pixels(value: str, row_number: int, *, strict: bool = True) -> np.ndarray:
    """Parse one pixel string as a contiguous uint8 48x48 grayscale image."""
    try:
        pixels = np.fromstring(value, sep=" ", dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise DatasetError(f"row {row_number}: pixels are not space-separated numbers") from exc
    if pixels.size != PIXEL_COUNT:
        raise DatasetError(
            f"row {row_number}: expected {PIXEL_COUNT} pixels, got {pixels.size}"
        )
    if not np.isfinite(pixels).all():
        raise DatasetError(f"row {row_number}: pixels contain NaN or infinity")
    if strict and (pixels.min() < 0 or pixels.max() > 255):
        raise DatasetError(f"row {row_number}: pixels must be in the 0..255 range")
    return np.ascontiguousarray(np.clip(pixels, 0, 255).astype(np.uint8).reshape(48, 48))


def normalize_split(value: str) -> Optional[str]:
    """Map FER2013 usage text to train, validation, or test."""
    if not value or not value.strip():
        return None
    return USAGE_TO_SPLIT.get(value.strip().lower().replace(" ", ""))


def iter_fer_csv(
    path: str | Path,
    *,
    split: Optional[str] = None,
    strict: bool = True,
    summary: Optional[DatasetSummary] = None,
) -> Iterator[FERRecord]:
    """Yield validated rows from a FER2013 CSV, optionally filtering a split.

    ``split`` can be train, validation, or test. Rows with unknown usage
    values are only included when no split filter is requested.
    """
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DatasetError(f"dataset file does not exist: {source}")
    if split is not None and split not in {"train", "validation", "test"}:
        raise DatasetError(f"unsupported split {split!r}")
    stats = summary if summary is not None else DatasetSummary(str(source))
    try:
        handle = source.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise DatasetError(f"cannot open dataset {source}: {exc}") from exc
    with handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DatasetError("dataset CSV is empty") from exc
        columns = normalize_header(header)
        for row_number, row in enumerate(reader, start=2):
            stats.rows_seen += 1
            try:
                if len(row) <= max(columns.values()):
                    raise DatasetError(f"row {row_number}: fewer fields than the header")
                label = parse_label(row[columns["emotion"]], row_number)
                image = parse_pixels(row[columns["pixels"]], row_number, strict=strict)
                row_split = (
                    normalize_split(row[columns["usage"]])
                    if "usage" in columns and len(row) > columns["usage"]
                    else None
                )
            except DatasetError:
                stats.malformed_rows += 1
                if strict:
                    raise
                logger.warning("Skipping malformed FER CSV row %d", row_number)
                continue
            if split and row_split and row_split != split:
                continue
            if split and not row_split:
                continue
            stats.rows_loaded += 1
            stats.label_counts[FER_EMOTIONS[label]] += 1
            stats.split_counts[row_split or "unspecified"] += 1
            yield FERRecord(label=label, image=image, split=row_split, row_number=row_number)


def load_fer_csv(
    path: str | Path,
    *,
    split: Optional[str] = None,
    strict: bool = True,
    limit: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, DatasetSummary]:
    """Load selected records into arrays and return them with quality counts."""
    if limit is not None and limit <= 0:
        raise DatasetError("limit must be a positive integer")
    summary = DatasetSummary(str(Path(path).expanduser().resolve()))
    images: list[np.ndarray] = []
    labels: list[int] = []
    for record in iter_fer_csv(path, split=split, strict=strict, summary=summary):
        images.append(record.image)
        labels.append(record.label)
        if limit is not None and len(images) >= limit:
            break
    if not images:
        raise DatasetError("no usable records found; check the selected split and CSV columns")
    return np.stack(images), np.asarray(labels, dtype=np.int64), summary


def stratified_indices(
    labels: Sequence[int], *, validation_fraction: float = 0.15, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic, class-aware train/validation index split."""
    values = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or values.size < 2:
        raise DatasetError("at least two one-dimensional labels are required")
    if not 0.0 < validation_fraction < 1.0:
        raise DatasetError("validation_fraction must be between 0 and 1")
    rng = random.Random(seed)
    train: list[int] = []
    validation: list[int] = []
    for label in sorted(np.unique(values).tolist()):
        group = np.flatnonzero(values == label).tolist()
        rng.shuffle(group)
        if len(group) < 2:
            train.extend(group)
            continue
        count = min(len(group) - 1, max(1, round(len(group) * validation_fraction)))
        validation.extend(group[:count])
        train.extend(group[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    if not train or not validation:
        raise DatasetError("could not produce non-empty train and validation splits")
    return np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)


def dataset_fingerprint(path: str | Path) -> str:
    """Return a stable SHA-256 fingerprint of the source CSV bytes."""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_preview_grid(images: np.ndarray, labels: Sequence[int], path: str | Path, *, count: int = 25) -> Path:
    """Write a labeled contact sheet for a quick human data-quality review."""
    if images.ndim != 3 or images.shape[1:] != (48, 48):
        raise DatasetError("preview images must have shape (n, 48, 48)")
    if len(images) != len(labels):
        raise DatasetError("image and label counts do not match")
    if count <= 0:
        raise DatasetError("count must be positive")
    selected = min(count, len(images))
    columns = min(5, selected)
    rows = (selected + columns - 1) // columns
    cell = 100
    canvas = np.full((rows * cell, columns * cell, 3), 28, dtype=np.uint8)
    for index in range(selected):
        row, column = divmod(index, columns)
        x, y = column * cell, row * cell
        resized = cv2.resize(images[index], (88, 72), interpolation=cv2.INTER_NEAREST)
        canvas[y + 4:y + 76, x + 6:x + 94] = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        text = FER_EMOTIONS[int(labels[index])]
        cv2.putText(canvas, text, (x + 6, y + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (240, 240, 240), 1)
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), canvas):
        raise DatasetError(f"could not write preview image to {destination}")
    return destination
