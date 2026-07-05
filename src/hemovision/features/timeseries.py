from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hemovision.features.optical import OpticalFeatures, extract_features


@dataclass
class TimePoint:
    timestamp_minutes: float
    features: OpticalFeatures


@dataclass
class BottleTimeSeries:
    bottle_id: str
    points: list[TimePoint] = field(default_factory=list)

    def add(self, timestamp_minutes: float, features: OpticalFeatures) -> None:
        self.points.append(TimePoint(timestamp_minutes, features))

    def to_matrix(self) -> NDArray[np.float64]:
        """Return an (n_timepoints, n_features) array ordered by timestamp."""
        ordered = sorted(self.points, key=lambda tp: tp.timestamp_minutes)
        rows = [
            [
                tp.features.relative_turbidity,
                tp.features.intensity_variance,
                tp.features.glcm_contrast,
                tp.features.glcm_homogeneity,
                tp.features.dominant_hue_shift,
                tp.features.frame_delta,
            ]
            for tp in ordered
        ]
        return np.array(rows, dtype=np.float64)

    def timestamps(self) -> NDArray[np.float64]:
        ordered = sorted(self.points, key=lambda tp: tp.timestamp_minutes)
        return np.array([tp.timestamp_minutes for tp in ordered], dtype=np.float64)


def build_series(
    bottle_id: str,
    frames: list[tuple[float, NDArray[Any]]],
) -> BottleTimeSeries:
    """Build a time series from an ordered list of (timestamp_minutes, frame).

    The frame at the earliest timestamp is used as the optical baseline (t0).
    """
    if not frames:
        raise ValueError("frames must not be empty")

    ordered = sorted(frames, key=lambda pair: pair[0])
    baseline = ordered[0][1]

    series = BottleTimeSeries(bottle_id=bottle_id)
    for timestamp, frame in ordered:
        features = extract_features(frame, baseline)
        series.add(timestamp, features)
    return series
