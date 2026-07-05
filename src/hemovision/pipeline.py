from __future__ import annotations

import csv
import io
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hemovision.classification.classifier import GrowthClassifier
from hemovision.features.aggregation import (
    SIGMA_THRESHOLD,
    VialRecord,
    aggregate_features,
    onset_index,
)
from hemovision.training.train_baseline import DEFAULT_MODEL
from hemovision.utils.model_io import load_verified_model

REQUIRED_COLUMNS: tuple[str, ...] = ("frame", "turbidity", "variance", "glcm_contrast", "hue_delta")
DEFAULT_CONTROL_STD = 0.01
DEFAULT_FRAME_INTERVAL_MINUTES = 30.0
MAX_FRAMES = 2000


@dataclass
class AnalysisResult:
    """Outcome of analyzing one vial time series against the baseline model."""

    classification: str
    confidence: float
    onset_frame: int | None
    onset_minutes: float | None
    n_frames: int


def record_from_columns(
    frames: Sequence[float],
    turbidity: Sequence[float],
    variance: Sequence[float],
    glcm_contrast: Sequence[float],
    hue_delta: Sequence[float],
    vial_id: str = "input",
) -> VialRecord:
    """Build a VialRecord from column sequences of equal length."""
    return VialRecord(
        vial_id=vial_id,
        label=0,
        frames=np.asarray(frames, dtype=np.float64),
        turbidity=np.asarray(turbidity, dtype=np.float64),
        variance=np.asarray(variance, dtype=np.float64),
        glcm_contrast=np.asarray(glcm_contrast, dtype=np.float64),
        hue_delta=np.asarray(hue_delta, dtype=np.float64),
    )


def parse_series_csv(text: str, max_rows: int = MAX_FRAMES) -> VialRecord:
    """Parse a single-vial time-series CSV, enforcing schema and a row limit.

    Args:
        text: raw CSV text with the columns in ``REQUIRED_COLUMNS``.
        max_rows: maximum number of data rows accepted (bounds memory and CPU).

    Returns:
        A VialRecord ordered by frame.

    Raises:
        ValueError: if the header, columns, row count, or values are invalid or
            non-finite, or the CSV itself is malformed.
    """
    reader = csv.DictReader(io.StringIO(text))
    try:
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")
        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        rows = list(itertools.islice(reader, max_rows + 1))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc
    if len(rows) > max_rows:
        raise ValueError(f"CSV exceeds the maximum of {max_rows} rows")
    if not rows:
        raise ValueError("CSV has no data rows")
    try:
        ordered = sorted(rows, key=lambda row: float(row["frame"]))
        columns = {c: [float(row[c]) for row in ordered] for c in REQUIRED_COLUMNS}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CSV contains non-numeric values: {exc}") from exc
    for name, values in columns.items():
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"CSV column {name} contains non-finite values")
    return record_from_columns(
        frames=columns["frame"],
        turbidity=columns["turbidity"],
        variance=columns["variance"],
        glcm_contrast=columns["glcm_contrast"],
        hue_delta=columns["hue_delta"],
    )


def analyze_record(
    record: VialRecord,
    model: GrowthClassifier,
    control_std: float = DEFAULT_CONTROL_STD,
    frame_interval_minutes: float = DEFAULT_FRAME_INTERVAL_MINUTES,
) -> AnalysisResult:
    """Detect onset and classify a single vial series against the baseline model."""
    onset_frame = onset_index(record.turbidity, control_std, SIGMA_THRESHOLD)
    prediction = model.predict(aggregate_features(record, control_std))
    onset_minutes = None if onset_frame is None else float(onset_frame) * frame_interval_minutes
    return AnalysisResult(
        classification="growth" if prediction.is_growing else "control",
        confidence=float(prediction.probability),
        onset_frame=onset_frame,
        onset_minutes=onset_minutes,
        n_frames=int(record.frames.size),
    )


def load_default_model(model_path: Path = DEFAULT_MODEL) -> GrowthClassifier:
    """Load the committed baseline model after verifying its SHA-256 digest."""
    model: GrowthClassifier = load_verified_model(model_path)
    return model
