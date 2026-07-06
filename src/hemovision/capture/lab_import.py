from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
from numpy.typing import NDArray

from hemovision.capture.roi import extract_center_roi
from hemovision.features.optical import extract_features
from hemovision.synthetic.generator import CSV_HEADER

FrameSequence = list[tuple[float, "NDArray[Any]"]]


def capture_to_rows(
    vial_id: str,
    frames: FrameSequence,
    label: str,
    roi_fraction: float = 0.6,
    onset_frame_true: float | None = None,
) -> list[list[object]]:
    """Turn one vial's real frame sequence into dataset rows.

    The same optical features used across the pipeline are extracted from the
    liquid ROI, and the earliest frame is the optical baseline (t0). The output
    columns are identical to the synthetic dataset, so downstream code is
    unchanged. ``onset_frame_true`` stays NaN unless a CFU/TTP ground truth is
    already known.

    Args:
        vial_id: identifier written to every row of this vial.
        frames: list of (timestamp_minutes, image) pairs.
        label: "growth" or "control".
        roi_fraction: centered ROI side length as a fraction of each dimension.
        onset_frame_true: known onset frame, or None to write NaN.

    Returns:
        One row per frame, matching ``CSV_HEADER``.

    Raises:
        ValueError: if ``frames`` is empty.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    ordered = sorted(frames, key=lambda pair: pair[0])
    baseline = extract_center_roi(ordered[0][1], roi_fraction)
    onset: object = "NaN" if onset_frame_true is None else onset_frame_true
    rows: list[list[object]] = []
    for index, (timestamp, image) in enumerate(ordered):
        features = extract_features(extract_center_roi(image, roi_fraction), baseline)
        rows.append(
            [
                vial_id,
                index,
                float(timestamp),
                features.relative_turbidity,
                features.intensity_variance,
                features.glcm_contrast,
                features.dominant_hue_shift,
                label,
                onset,
            ]
        )
    return rows


def load_frames(directory: Path, interval_minutes: float) -> FrameSequence:
    """Read an ordered directory of PNG frames, timestamped by capture interval."""
    frames: FrameSequence = []
    for index, path in enumerate(sorted(directory.glob("*.png"))):
        image = cv2.imread(str(path))
        if image is not None:
            frames.append((float(index) * interval_minutes, image))
    return frames


def write_capture_csv(rows: list[list[object]], path: Path) -> Path:
    """Write imported rows to CSV with the shared dataset header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    return path
