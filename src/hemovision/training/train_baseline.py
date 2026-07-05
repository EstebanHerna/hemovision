from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from hemovision.classification.classifier import GrowthClassifier
from hemovision.features.aggregation import VialRecord, build_matrix
from hemovision.synthetic.generator import GROWTH_LABEL
from hemovision.utils.model_io import save_model_with_hash

logger = logging.getLogger(__name__)

DEFAULT_DATASET = Path("data/synthetic/synthetic_series.csv")
DEFAULT_MODEL = Path("data/models/baseline_classifier.pkl")


@dataclass
class TrainingReport:
    """Held-out evaluation metrics for one trained model."""

    model_type: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: NDArray[np.int_]


def load_vial_records(path: Path) -> list[VialRecord]:
    """Load a synthetic-series CSV and group rows into per-vial records."""
    grouped: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault(row["vial_id"], []).append(row)

    records: list[VialRecord] = []
    for vial_id, rows in grouped.items():
        ordered = sorted(rows, key=lambda r: int(r["frame"]))
        records.append(
            VialRecord(
                vial_id=vial_id,
                label=1 if ordered[0]["class"] == GROWTH_LABEL else 0,
                frames=np.array([float(r["frame"]) for r in ordered], dtype=np.float64),
                turbidity=np.array([float(r["turbidity"]) for r in ordered], dtype=np.float64),
                variance=np.array([float(r["variance"]) for r in ordered], dtype=np.float64),
                glcm_contrast=np.array(
                    [float(r["glcm_contrast"]) for r in ordered], dtype=np.float64
                ),
                hue_delta=np.array([float(r["hue_delta"]) for r in ordered], dtype=np.float64),
            )
        )
    return records


def train_and_evaluate(
    features: NDArray[np.float64],
    labels: NDArray[np.int_],
    model_type: str = "random_forest",
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[GrowthClassifier, TrainingReport]:
    """Fit a classifier on a stratified split and score it on the held-out set."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    clf = GrowthClassifier(model=model_type)
    clf.fit(x_train, y_train)
    preds = np.array([int(clf.predict(row).is_growing) for row in x_test], dtype=np.int_)
    report = TrainingReport(
        model_type=model_type,
        accuracy=float(accuracy_score(y_test, preds)),
        precision=float(precision_score(y_test, preds, zero_division=0)),
        recall=float(recall_score(y_test, preds, zero_division=0)),
        f1=float(f1_score(y_test, preds, zero_division=0)),
        confusion=confusion_matrix(y_test, preds),
    )
    return clf, report


def log_report(report: TrainingReport) -> None:
    """Emit a training report to the module logger."""
    logger.info("Model: %s", report.model_type)
    logger.info("Accuracy:  %.3f", report.accuracy)
    logger.info("Precision: %.3f", report.precision)
    logger.info("Recall:    %.3f", report.recall)
    logger.info("F1:        %.3f", report.f1)
    logger.info("Confusion matrix (rows=true, cols=pred):\n%s", report.confusion)


def train_baseline(
    dataset_path: Path = DEFAULT_DATASET,
    model_path: Path = DEFAULT_MODEL,
    compare_svm: bool = True,
) -> TrainingReport:
    """Train the baseline classifier end-to-end and persist it with its digest.

    Args:
        dataset_path: synthetic-series CSV to train on.
        model_path: destination .pkl for the primary Random Forest model.
        compare_svm: whether to also train and log an SVM for comparison.

    Returns:
        The held-out evaluation report of the primary Random Forest model.
    """
    records = load_vial_records(dataset_path)
    features, labels = build_matrix(records)
    clf, report = train_and_evaluate(features, labels, model_type="random_forest")
    log_report(report)
    if compare_svm:
        _, svm_report = train_and_evaluate(features, labels, model_type="svm")
        log_report(svm_report)
    digest_path = save_model_with_hash(clf, model_path)
    logger.info("Saved model to %s (digest at %s)", model_path, digest_path)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_baseline()


if __name__ == "__main__":
    main()
