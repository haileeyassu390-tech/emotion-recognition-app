"""Command line entry point for data inspection, training, and evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from backend.ml.data import DatasetError, DatasetSummary, iter_fer_csv, load_fer_csv, save_preview_grid
from backend.ml.audit import audit_fer_csv, format_audit
from backend.ml.evaluate import evaluate_predictions, format_evaluation
from backend.ml.features import extract_many
from backend.ml.model import EmotionModel, ModelError
from backend.ml.train import train_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ml.cli",
        description="Prepare FER2013 data, train a local emotion classifier, and evaluate it.",
    )
    parser.add_argument("--verbose", action="store_true", help="show training and data progress")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="validate a CSV and summarize labels/splits")
    inspect.add_argument("dataset", type=Path)
    inspect.add_argument("--skip-invalid", action="store_true", help="skip malformed rows")
    inspect.add_argument("--preview", type=Path, help="save a labeled image contact sheet")
    inspect.add_argument("--preview-count", type=int, default=25)
    inspect.add_argument("--limit", type=int, help="inspect at most this many records")

    audit = commands.add_parser("audit", help="profile label balance and detect duplicate split leakage")
    audit.add_argument("dataset", type=Path)
    audit.add_argument("--skip-invalid", action="store_true", help="skip malformed rows")
    audit.add_argument("--max-rows", type=int, help="audit at most this many rows")
    audit.add_argument("--json", type=Path, help="write the full audit as JSON")

    train = commands.add_parser("train", help="train a HOG + logistic regression model")
    train.add_argument("dataset", type=Path)
    train.add_argument("--output", type=Path, default=Path("models/fer_hog.joblib"))
    train.add_argument("--validation-fraction", type=float, default=0.15)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-samples", type=int, help="limit rows for a quick experiment")
    train.add_argument("--augmentation-copies", type=int, default=0,
                       help="add this many mild variants per training image (training data only)")
    train.add_argument("--regularization", type=float, default=1.0, help="inverse regularization strength C")
    train.add_argument("--max-iterations", type=int, default=1200)

    evaluate = commands.add_parser("evaluate", help="evaluate a saved model on a labeled CSV split")
    evaluate.add_argument("model", type=Path)
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="test")
    evaluate.add_argument("--output", type=Path, help="write metrics JSON to this path")
    evaluate.add_argument("--limit", type=int, help="evaluate at most this many rows")

    predict = commands.add_parser("predict", help="classify a single image file")
    predict.add_argument("model", type=Path)
    predict.add_argument("image", type=Path)
    predict.add_argument("--json", action="store_true", help="print machine-readable scores")
    return parser


def _inspect(args) -> int:
    stats = DatasetSummary(str(args.dataset.resolve()))
    preview_images, preview_labels = [], []
    iterator = iter_fer_csv(
        args.dataset,
        strict=not args.skip_invalid,
        summary=stats,
    )
    for record in iterator:
        if args.preview and len(preview_images) < args.preview_count:
            preview_images.append(record.image)
            preview_labels.append(record.label)
        if args.limit and stats.rows_loaded >= args.limit:
            break
    print(json.dumps(stats.to_dict(), indent=2))
    if args.preview and preview_images:
        target = save_preview_grid(
            np.stack(preview_images), preview_labels,
            args.preview, count=args.preview_count,
        )
        print(f"Preview saved to {target}")
    return 0


def _train(args) -> int:
    result = train_model(
        args.dataset,
        output=args.output,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        max_samples=args.max_samples,
        augmentation_copies=args.augmentation_copies,
        regularization=args.regularization,
        max_iterations=args.max_iterations,
    )
    print(format_evaluation(result.evaluation))
    print(f"\nModel saved to: {result.model_path}")
    print(f"Report saved to: {result.report_path}")
    return 0


def _audit(args) -> int:
    report = audit_fer_csv(
        args.dataset,
        strict=not args.skip_invalid,
        max_rows=args.max_rows,
    )
    print(format_audit(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nAudit JSON saved to: {args.json.resolve()}")
    return 0


def _evaluate(args) -> int:
    images, labels, summary = load_fer_csv(args.dataset, split=args.split, limit=args.limit)
    model = EmotionModel.load(args.model)
    features = extract_many(images, model.hog_config)
    predicted = model.estimator.predict(features)
    report = evaluate_predictions(labels, predicted)
    print(format_evaluation(report))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dataset": summary.to_dict(), "evaluation": report.to_dict()}
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nReport saved to: {args.output.resolve()}")
    return 0


def _predict(args) -> int:
    model = EmotionModel.load(args.model)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {args.image}")
    prediction = model.predict(image)
    if args.json:
        print(json.dumps(prediction.to_dict(), indent=2))
    else:
        print(f"{prediction.emotion}: {prediction.confidence:.1f}%")
        for name, score in sorted(prediction.scores.items(), key=lambda item: item[1], reverse=True):
            print(f"  {name:<10} {score:5.1f}%")
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    try:
        return {"inspect": _inspect, "audit": _audit, "train": _train, "evaluate": _evaluate,
                "predict": _predict}[args.command](args)
    except (DatasetError, ModelError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
