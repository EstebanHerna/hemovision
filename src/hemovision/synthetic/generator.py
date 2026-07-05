from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

GROWTH_LABEL = "growth"
CONTROL_LABEL = "control"
FEATURE_COLUMNS: tuple[str, ...] = ("turbidity", "variance", "glcm_contrast", "hue_delta")
CSV_HEADER: tuple[str, ...] = (
    "vial_id",
    "frame",
    "timestamp",
    *FEATURE_COLUMNS,
    "class",
    "onset_frame_true",
)


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters controlling synthetic blood-culture series generation.

    Attributes:
        n_vials_per_class: number of vials generated for each of growth/control.
        n_frames: number of time-lapse frames per vial.
        frame_interval_minutes: capture interval between consecutive frames.
        onset_frame_min: earliest frame at which growth onset may start.
        onset_frame_max: latest frame at which growth onset may start.
        seed: random seed making the whole dataset reproducible.
    """

    n_vials_per_class: int = 20
    n_frames: int = 16
    frame_interval_minutes: float = 30.0
    onset_frame_min: int = 6
    onset_frame_max: int = 10
    seed: int = 42


@dataclass
class VialSeries:
    """One synthetic vial: per-frame optical features plus known ground truth."""

    vial_id: str
    label: str
    onset_frame_true: float | None
    frames: NDArray[np.int_]
    timestamps: NDArray[np.float64]
    turbidity: NDArray[np.float64]
    variance: NDArray[np.float64]
    glcm_contrast: NDArray[np.float64]
    hue_delta: NDArray[np.float64]


def _logistic(
    frames: NDArray[np.float64], onset: float, steepness: float
) -> NDArray[np.float64]:
    """Logistic growth curve in [0, 1] centered on the onset frame."""
    curve: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-steepness * (frames - onset)))
    return curve


def _growth_vial(rng: np.random.Generator, config: SyntheticConfig, index: int) -> VialSeries:
    frames = np.arange(config.n_frames)
    onset = int(rng.integers(config.onset_frame_min, config.onset_frame_max, endpoint=True))
    curve = _logistic(frames.astype(np.float64), float(onset), steepness=1.1)
    n = config.n_frames
    return VialSeries(
        vial_id=f"growth_{index:03d}",
        label=GROWTH_LABEL,
        onset_frame_true=float(onset),
        frames=frames,
        timestamps=frames.astype(np.float64) * config.frame_interval_minutes,
        turbidity=0.45 * curve + rng.normal(0.0, 0.005, n),
        variance=15.0 + 150.0 * curve + rng.normal(0.0, 1.5, n),
        glcm_contrast=0.12 + 1.8 * curve + rng.normal(0.0, 0.03, n),
        hue_delta=5.0 * curve + rng.normal(0.0, 0.3, n),
    )


def _control_vial(rng: np.random.Generator, config: SyntheticConfig, index: int) -> VialSeries:
    frames = np.arange(config.n_frames)
    n = config.n_frames
    return VialSeries(
        vial_id=f"control_{index:03d}",
        label=CONTROL_LABEL,
        onset_frame_true=None,
        frames=frames,
        timestamps=frames.astype(np.float64) * config.frame_interval_minutes,
        turbidity=rng.normal(0.0, 0.005, n),
        variance=15.0 + rng.normal(0.0, 1.5, n),
        glcm_contrast=0.12 + rng.normal(0.0, 0.03, n),
        hue_delta=rng.normal(0.0, 0.3, n),
    )


def generate_dataset(config: SyntheticConfig) -> list[VialSeries]:
    """Generate a full synthetic dataset of growth and control vials.

    Growth vials follow a logistic turbidity rise from a random onset frame with
    correlated variance, texture and hue changes; control vials stay flat with
    capture noise only. Deterministic for a fixed ``config.seed``.

    Args:
        config: generation parameters.

    Returns:
        A list of growth vials followed by control vials.
    """
    rng = np.random.default_rng(config.seed)
    growth = [_growth_vial(rng, config, i) for i in range(config.n_vials_per_class)]
    control = [_control_vial(rng, config, i) for i in range(config.n_vials_per_class)]
    return growth + control


def dataset_to_rows(dataset: list[VialSeries]) -> list[list[object]]:
    """Flatten a dataset into one CSV row per (vial, frame)."""
    rows: list[list[object]] = []
    for vial in dataset:
        onset: object = "NaN" if vial.onset_frame_true is None else vial.onset_frame_true
        for i in range(int(vial.frames.size)):
            rows.append(
                [
                    vial.vial_id,
                    int(vial.frames[i]),
                    float(vial.timestamps[i]),
                    float(vial.turbidity[i]),
                    float(vial.variance[i]),
                    float(vial.glcm_contrast[i]),
                    float(vial.hue_delta[i]),
                    vial.label,
                    onset,
                ]
            )
    return rows


def write_dataset_csv(dataset: list[VialSeries], path: Path) -> Path:
    """Write a dataset to CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        writer.writerows(dataset_to_rows(dataset))
    return path
