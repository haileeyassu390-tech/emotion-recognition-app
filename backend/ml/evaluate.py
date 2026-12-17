"""Evaluation metrics and machine-readable report formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from backend.ml.data import FER_EMOTIONS


@dataclass
class Evaluation:
    """Serializable classification metrics and per-label counts."""

    sample_count: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    confusion: list[list[int]]
    per_class: dict[str, dict]

    def to_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "confusion_matrix": self.confusion,
            "class_order": list(FER_EMOTIONS),
            "per_class": self.per_class,
        }


def evaluate_predictions(expected: Sequence[int], predicted: Sequence[int]) -> Evaluation:
    """Compute fixed-label metrics so absent categories remain visible."""
    y_true = np.asarray(expected, dtype=np.int64)
    y_pred = np.asarray(predicted, dtype=np.int64)
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred):
        raise ValueError("expected and predicted must be equal-length one-dimensional arrays")
    if len(y_true) == 0:
        raise ValueError("cannot evaluate an empty prediction set")
    labels = list(range(len(FER_EMOTIONS)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(FER_EMOTIONS),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        emotion: {
            "precision": float(report[emotion]["precision"]),
            "recall": float(report[emotion]["recall"]),
            "f1": float(report[emotion]["f1-score"]),
            "support": int(report[emotion]["support"]),
        }
        for emotion in FER_EMOTIONS
    }
    return Evaluation(
        sample_count=len(y_true),
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_precision=float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist(),
        per_class=per_class,
    )


def format_evaluation(report: Evaluation) -> str:
    """Render a compact console summary that is useful during experiments."""
    lines = [
        f"Samples: {report.sample_count}",
        f"Accuracy: {report.accuracy:.4f}",
        f"Macro precision: {report.macro_precision:.4f}",
        f"Macro recall: {report.macro_recall:.4f}",
        f"Macro F1: {report.macro_f1:.4f}",
        f"Weighted F1: {report.weighted_f1:.4f}",
        "",
        "Per-class metrics:",
        f"{'emotion':<12} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>10}",
    ]
    for emotion in FER_EMOTIONS:
        values = report.per_class[emotion]
        lines.append(
            f"{emotion:<12} {values['precision']:>10.4f} {values['recall']:>10.4f} "
            f"{values['f1']:>10.4f} {values['support']:>10d}"
        )
    lines.extend(["", "Confusion matrix (actual rows, predicted columns):"])
    lines.append("labels: " + ", ".join(FER_EMOTIONS))
    lines.extend(" ".join(str(value) for value in row) for row in report.confusion)
    return "\n".join(lines)
