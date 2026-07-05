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
from hemovision.classification.onset import detect_growth_onset
from hemovision.features.optical import OpticalFeatures
from hemovision.features.timeseries import BottleTimeSeries
from hemovision.synthetic.generator import GROWTH_LABEL
from hemovision.utils.model_io import save_model_with_hash

logger = logging.getLogger(__name__)

DEFAULT_DATASET = Path("data/synthetic/synthetic_series.csv")
DEFAULT_MODEL = Path("data/models/baseline_classifier.pkl")
SIGMA_THRESHOLD = 3.0
AGGREGATED_FEATURE_NAMES = ("turbidity_slope", "max_variance", "cumulative_delta", "onset_frame")


@dataclass
class VialRecord:
    """A single vial's ordered per-frame optical series and binary label."""

    vial_id: str
    label: int
    frames: NDArray[np.float64]
    turbidity: NDArray[np.float64]
    variance: NDArray[np.float64]
    glcm_contrast: NDArray[np.float64]
    hue_delta: NDArray[np.float64]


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


def control_turbidity_std(records: list[VialRecord]) -> float:
    """Pooled standard deviation of turbidity across control vials (capture noise)."""
    controls = [r.turbidity for r in records if r.label == 0]
    if not controls:
        return 1e-6
    return float(np.std(np.concatenate(controls)))


def series_from_record(record: VialRecord) -> BottleTimeSeries:
    """Rebuild a BottleTimeSeries from a per-vial record for pipeline reuse."""
    series = BottleTimeSeries(bottle_id=record.vial_id)
    for i in range(int(record.frames.size)):
        features = OpticalFeatures(
            relative_turbidity=float(record.turbidity[i]),
            intensity_variance=float(record.variance[i]),
            glcm_contrast=float(record.glcm_contrast[i]),
            glcm_homogeneity=0.0,
            dominant_hue_shift=float(record.hue_delta[i]),
            frame_delta=0.0,
        )
        series.add(float(record.frames[i]), features)
    return series


def onset_frame(record: VialRecord, control_std: float) -> float:
    """Onset frame via the pipeline's sigma-separation detector (0 = turbidity).

    Returns the detected onset frame index, or the series length when no
    separation from the control baseline is found.
    """
    series = series_from_record(record)
    result = detect_growth_onset(
        series, control_std, signal_column=0, sigma_threshold=SIGMA_THRESHOLD
    )
    if result.detected and result.onset_index is not None:
        return float(result.onset_index)
    return float(record.frames.size)


def aggregate_features(record: VialRecord, control_std: float) -> NDArray[np.float64]:
    """Reduce a per-frame series to a fixed per-vial feature vector."""
    slope = float(np.polyfit(record.frames, record.turbidity, 1)[0])
    max_variance = float(np.max(record.variance))
    cumulative_delta = float(np.sum(np.abs(np.diff(record.turbidity))))
    onset = onset_frame(record, control_std)
    return np.array([slope, max_variance, cumulative_delta, onset], dtype=np.float64)


def build_matrix(records: list[VialRecord]) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Build the (n_vials, n_features) matrix and label vector for training."""
    control_std = control_turbidity_std(records)
    features = np.array(
        [aggregate_features(r, control_std) for r in records], dtype=np.float64
    )
    labels = np.array([r.label for r in records], dtype=np.int_)
    return features, labels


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
