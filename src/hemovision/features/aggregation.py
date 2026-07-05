from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

SIGMA_THRESHOLD = 3.0
AGGREGATED_FEATURE_NAMES: tuple[str, ...] = (
    "turbidity_slope",
    "max_variance",
    "cumulative_delta",
    "onset_frame",
)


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


def onset_index(
    signal: NDArray[np.float64],
    control_std: float,
    sigma_threshold: float = SIGMA_THRESHOLD,
) -> int | None:
    """Index of the first frame whose signal separates from the control baseline.

    Onset is the first sample exceeding ``sigma_threshold`` times the control
    noise standard deviation. This is the array-level core of the sigma
    separation method used across the pipeline.

    Args:
        signal: the growth signal (typically relative turbidity), frame-ordered.
        control_std: standard deviation of the same signal in the control.
        sigma_threshold: how many control standard deviations define separation.

    Returns:
        The first crossing index, or None if the signal never separates.
    """
    if signal.size == 0:
        return None
    above = np.flatnonzero(signal > sigma_threshold * control_std)
    if above.size == 0:
        return None
    return int(above[0])


def turbidity_slope(frames: NDArray[np.float64], turbidity: NDArray[np.float64]) -> float:
    """Least-squares slope of turbidity against frame, in closed form.

    Equivalent to ``numpy.polyfit(frames, turbidity, 1)[0]`` but without the
    SVD-based general least-squares solve, which dominated the aggregation cost.
    """
    centered = frames - float(frames.mean())
    denominator = float(np.dot(centered, centered))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(centered, turbidity - float(turbidity.mean())) / denominator)


def onset_frame(record: VialRecord, control_std: float) -> float:
    """Detected onset frame, or the series length when no separation is found."""
    detected = onset_index(record.turbidity, control_std)
    return float(record.frames.size if detected is None else detected)


def aggregate_features(record: VialRecord, control_std: float) -> NDArray[np.float64]:
    """Reduce a per-frame series to the fixed per-vial feature vector.

    Features are turbidity slope, maximum intensity variance, cumulative
    turbidity delta and the sigma-separation onset frame.
    """
    vector: NDArray[np.float64] = np.array(
        [
            turbidity_slope(record.frames, record.turbidity),
            float(record.variance.max()),
            float(np.abs(np.diff(record.turbidity)).sum()),
            onset_frame(record, control_std),
        ],
        dtype=np.float64,
    )
    return vector


def control_turbidity_std(records: list[VialRecord]) -> float:
    """Pooled standard deviation of turbidity across control vials (capture noise)."""
    controls = [record.turbidity for record in records if record.label == 0]
    if not controls:
        return 1e-6
    return float(np.std(np.concatenate(controls)))


def build_matrix(records: list[VialRecord]) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Build the (n_vials, n_features) matrix and label vector for training."""
    control_std = control_turbidity_std(records)
    features: NDArray[np.float64] = np.array(
        [aggregate_features(record, control_std) for record in records], dtype=np.float64
    )
    labels: NDArray[np.int_] = np.array([record.label for record in records], dtype=np.int_)
    return features, labels
