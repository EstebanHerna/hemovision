from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hemovision.features.timeseries import BottleTimeSeries


@dataclass
class OnsetResult:
    detected: bool
    onset_minutes: float | None
    onset_index: int | None
    signal_column: int


def detect_growth_onset(
    series: BottleTimeSeries,
    control_baseline_std: float,
    signal_column: int = 0,
    sigma_threshold: float = 3.0,
) -> OnsetResult:
    """Detect the earliest timestamp where the growth signal separates from control.

    The signal (default: relative turbidity) is compared against a control baseline
    standard deviation. Onset is the first timestamp where the signal exceeds
    sigma_threshold times the control noise level.

    Args:
        series: the bottle time series to analyze.
        control_baseline_std: standard deviation of the same signal in the
            uninoculated control, quantifying capture noise.
        signal_column: which feature column to use as the growth signal.
        sigma_threshold: how many control standard deviations define separation.

    Returns:
        OnsetResult with the onset timestamp if growth is detected.
    """
    matrix = series.to_matrix()
    if matrix.size == 0:
        return OnsetResult(False, None, None, signal_column)

    timestamps = series.timestamps()
    signal: NDArray[np.float64] = matrix[:, signal_column]
    threshold = sigma_threshold * control_baseline_std

    above = np.where(signal > threshold)[0]
    if above.size == 0:
        return OnsetResult(False, None, None, signal_column)

    idx = int(above[0])
    return OnsetResult(
        detected=True,
        onset_minutes=float(timestamps[idx]),
        onset_index=idx,
        signal_column=signal_column,
    )
