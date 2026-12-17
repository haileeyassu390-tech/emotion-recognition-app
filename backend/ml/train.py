"""Training orchestration for the local HOG + logistic regression baseline."""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.ml.augmentation import AugmentationConfig, augment_training_data
from backend.ml.data import (
    FER_EMOTIONS,
    DatasetError,
    dataset_fingerprint,
    load_fer_csv,
    stratified_indices,
)
from backend.ml.evaluate import Evaluation, evaluate_predictions
from backend.ml.features import DEFAULT_HOG_CONFIG, extract_many
from backend.ml.model import save_artifact

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Artifacts and metrics returned from one completed training run."""

    model_path: Path
    report_path: Path
    evaluation: Evaluation
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "model_path": str(self.model_path),
            "report_path": str(self.report_path),
            "evaluation": self.evaluation.to_dict(),
            "metadata": self.metadata,
        }


def _load_training_data(dataset: str | Path, *, validation_fraction: float,
                        seed: int, limit: Optional[int]):
    """Use official FER usage splits when available, otherwise stratify rows."""
    all_images, all_labels, all_summary = load_fer_csv(
        dataset, strict=True, limit=limit
    )
    # Unknown split values are retained by the unfiltered load, so determine
    # whether the dataset actually supplied recognized usage information.
    known_splits = sum(all_summary.split_counts[key] for key in ("train", "validation", "test"))
    if known_splits == 0:
        train_indices, validation_indices = stratified_indices(
            all_labels, validation_fraction=validation_fraction, seed=seed
        )
        return (
            all_images[train_indices], all_labels[train_indices],
            all_images[validation_indices], all_labels[validation_indices],
            {"strategy": "stratified-random", "seed": seed,
             "validation_fraction": validation_fraction},
        )
    train_images, train_labels, train_summary = load_fer_csv(
        dataset, split="train", strict=True, limit=limit
    )
    try:
        validation_images, validation_labels, validation_summary = load_fer_csv(
            dataset, split="validation", strict=True, limit=limit
        )
        strategy = "official-usage-split"
    except DatasetError:
        train_indices, validation_indices = stratified_indices(
            train_labels, validation_fraction=validation_fraction, seed=seed
        )
        validation_images, validation_labels = train_images[validation_indices], train_labels[validation_indices]
        train_images, train_labels = train_images[train_indices], train_labels[train_indices]
        validation_summary = None
        strategy = "train-split-stratified-validation"
    return (
        train_images, train_labels, validation_images, validation_labels,
        {"strategy": strategy, "seed": seed,
         "train_counts": train_summary.label_counts,
         "validation_counts": validation_summary.label_counts if validation_summary else None},
    )


def train_model(
    dataset: str | Path,
    *,
    output: str | Path,
    validation_fraction: float = 0.15,
    seed: int = 42,
    max_samples: Optional[int] = None,
    augmentation_copies: int = 0,
    regularization: float = 1.0,
    max_iterations: int = 1200,
) -> TrainingResult:
    """Train an interpretable baseline and save a reproducible artifact.

    Pixel rows are normalized and transformed to HOG features. StandardScaler
    and multinomial logistic regression then learn class boundaries. The
    validation data is held out from fitting and used for report metrics.
    """
    source = Path(dataset).expanduser().resolve()
    if regularization <= 0:
        raise ValueError("regularization must be greater than zero")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if augmentation_copies < 0:
        raise ValueError("augmentation_copies cannot be negative")
    started = time.time()
    train_images, train_labels, validation_images, validation_labels, split_info = _load_training_data(
        source,
        validation_fraction=validation_fraction,
        seed=seed,
        limit=max_samples,
    )
    if len(np.unique(train_labels)) < 2:
        raise DatasetError("training split must contain at least two emotion classes")

    original_train_count = len(train_labels)
    if augmentation_copies:
        logger.info("Generating %d augmentation(s) per training image", augmentation_copies)
        train_images, train_labels = augment_training_data(
            train_images,
            train_labels,
            copies_per_image=augmentation_copies,
            seed=seed,
            config=AugmentationConfig(),
        )

    def report_progress(done: int, total: int):
        if done == total or done % 1000 == 0:
            logger.info("Extracted HOG features for %d/%d images", done, total)

    train_features = extract_many(train_images, DEFAULT_HOG_CONFIG, progress=report_progress)
    validation_features = extract_many(validation_images, DEFAULT_HOG_CONFIG, progress=report_progress)
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            C=regularization,
            class_weight="balanced",
            max_iter=max_iterations,
            random_state=seed,
            solver="lbfgs",
        )),
    ])
    logger.info("Fitting logistic regression on %d images and %d features", len(train_labels), train_features.shape[1])
    estimator.fit(train_features, train_labels)
    predicted = estimator.predict(validation_features)
    evaluation = evaluate_predictions(validation_labels, predicted)
    metadata = {
        "dataset": str(source),
        "dataset_sha256": dataset_fingerprint(source),
        "emotion_order": list(FER_EMOTIONS),
        "train_samples": int(len(train_labels)),
        "original_train_samples": int(original_train_count),
        "augmentation_copies_per_image": int(augmentation_copies),
        "validation_samples": int(len(validation_labels)),
        "training_split": split_info,
        "model": "standardized-hog-logistic-regression",
        "regularization_C": regularization,
        "max_iterations": max_iterations,
        "seed": seed,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    model_path = save_artifact(estimator, output, metadata=metadata)
    report_path = model_path.with_suffix(".report.json")
    report_payload = {"metadata": metadata, "evaluation": evaluation.to_dict()}
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return TrainingResult(model_path, report_path, evaluation, metadata)
