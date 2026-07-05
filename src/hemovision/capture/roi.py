from __future__ import annotations

from typing import Any

from numpy.typing import NDArray


def extract_center_roi(image: NDArray[Any], fraction: float = 0.6) -> NDArray[Any]:
    """Extract a centered rectangular region of interest from the frame.

    For a bottle photographed against a fixed background, the liquid medium
    occupies the central portion of the frame. A fixed centered ROI avoids
    edge artifacts (glass rim, label, reflections).

    Args:
        image: input frame.
        fraction: side length of the ROI as a fraction of each dimension.

    Returns:
        The cropped ROI.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")

    h, w = image.shape[:2]
    roi_h = int(h * fraction)
    roi_w = int(w * fraction)
    y0 = (h - roi_h) // 2
    x0 = (w - roi_w) // 2
    return image[y0:y0 + roi_h, x0:x0 + roi_w]
