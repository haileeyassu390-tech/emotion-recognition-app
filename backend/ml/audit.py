"""Dataset profiling and duplicate/split-leakage checks for FER CSV files."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from backend.ml.data import FER_EMOTIONS, DatasetError, DatasetSummary, iter_fer_csv


@dataclass
class DatasetAudit:
    """Summary of label balance, image intensities, and repeated images."""

    source: str
    rows: int = 0
    malformed_rows: int = 0
    labels: Counter = field(default_factory=Counter)
    splits: Counter = field(default_factory=Counter)
    split_labels: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    pixel_sum: float = 0.0
    pixel_squared_sum: float = 0.0
    pixel_count: int = 0
    blank_images: int = 0
    unique_images: int = 0
    duplicate_rows: int = 0
    cross_split_duplicate_hashes: set[str] = field(default_factory=set)
    _hash_splits: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set), repr=False)
    _seen_hashes: set[str] = field(default_factory=set, repr=False)

    @property
    def pixel_mean(self) -> Optional[float]:
        return self.pixel_sum / self.pixel_count if self.pixel_count else None

    @property
    def pixel_std(self) -> Optional[float]:
        if not self.pixel_count:
            return None
        variance = max(0.0, self.pixel_squared_sum / self.pixel_count - self.pixel_mean ** 2)
        return variance ** 0.5

    def to_dict(self) -> dict:
        label_counts = {name: int(self.labels.get(name, 0)) for name in FER_EMOTIONS}
        split_counts = {name: int(self.splits.get(name, 0)) for name in ("train", "validation", "test", "unspecified")}
        total = self.rows or 1
        return {
            "source": self.source,
            "rows": self.rows,
            "malformed_rows": self.malformed_rows,
            "unique_images": self.unique_images,
            "duplicate_rows": self.duplicate_rows,
            "cross_split_duplicate_hashes": sorted(self.cross_split_duplicate_hashes),
            "cross_split_duplicate_count": len(self.cross_split_duplicate_hashes),
            "blank_images": self.blank_images,
            "pixel_mean": self.pixel_mean,
            "pixel_std": self.pixel_std,
            "label_counts": label_counts,
            "label_fractions": {key: value / total for key, value in label_counts.items()},
            "split_counts": split_counts,
            "split_label_counts": {
                split: {name: int(counts.get(name, 0)) for name in FER_EMOTIONS}
                for split, counts in self.split_labels.items()
            },
        }


def audit_fer_csv(path: str | Path, *, strict: bool = True,
                  max_rows: Optional[int] = None) -> DatasetAudit:
    """Read a CSV once and profile all records, hashing normalized pixels.

    Duplicate hashes identify exact pixel-level repeats. If identical samples
    appear in more than one split, the report flags potential evaluation
    leakage. This check cannot detect near-duplicates or subject overlap.
    """
    source = Path(path).expanduser().resolve()
    if max_rows is not None and max_rows <= 0:
        raise DatasetError("max_rows must be positive")
    report = DatasetAudit(str(source))
    parse_summary = DatasetSummary(str(source))
    for record in iter_fer_csv(source, strict=strict, summary=parse_summary):
        report.rows += 1
        split = record.split or "unspecified"
        report.splits[split] += 1
        report.labels[record.emotion] += 1
        report.split_labels[split][record.emotion] += 1
        pixels = record.image.astype(np.float64)
        report.pixel_sum += float(pixels.sum())
        report.pixel_squared_sum += float(np.square(pixels).sum())
        report.pixel_count += int(pixels.size)
        if pixels.max(initial=0) == 0:
            report.blank_images += 1
        digest = hashlib.sha256(record.image.tobytes()).hexdigest()
        current_split = report._hash_splits[digest]
        current_split.add(split)
        if digest in report._seen_hashes:
            report.duplicate_rows += 1
        else:
            report.unique_images += 1
            report._seen_hashes.add(digest)
        if len({value for value in current_split if value != "unspecified"}) > 1:
            report.cross_split_duplicate_hashes.add(digest)
        if max_rows is not None and report.rows >= max_rows:
            break
    report.malformed_rows = parse_summary.malformed_rows
    if report.rows == 0:
        raise DatasetError("dataset contains no valid rows")
    return report


def format_audit(report: DatasetAudit) -> str:
    """Render a human-readable audit for quick dataset review."""
    values = report.to_dict()
    lines = [
        f"Dataset: {values['source']}",
        f"Rows: {values['rows']} ({values['unique_images']} unique pixel images)",
        f"Exact duplicate rows: {values['duplicate_rows']}",
        f"Cross-split duplicate images: {values['cross_split_duplicate_count']}",
        f"Blank images: {values['blank_images']}",
        f"Pixel mean / standard deviation: {values['pixel_mean']:.2f} / {values['pixel_std']:.2f}",
        "",
        f"{'emotion':<12} {'count':>10} {'fraction':>12}",
    ]
    for name in FER_EMOTIONS:
        lines.append(f"{name:<12} {values['label_counts'][name]:>10d} {values['label_fractions'][name]:>11.2%}")
    lines.extend(["", "Rows by split:"])
    lines.extend(f"  {name:<12} {count}" for name, count in values["split_counts"].items())
    if values["cross_split_duplicate_count"]:
        lines.extend(["", "Warning: identical pixel images occur across multiple named splits."])
    return "\n".join(lines)
