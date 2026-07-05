from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.feature import graycomatrix, graycoprops


@dataclass
class OpticalFeatures:
    relative_turbidity: float
    intensity_variance: float
    glcm_contrast: float
    glcm_homogeneity: float
    dominant_hue_shift: float
    frame_delta: float


def _to_gray(image: NDArray[Any]) -> NDArray[np.uint8]:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    return image.astype(np.uint8)


def relative_turbidity(frame: NDArray[Any], baseline: NDArray[Any]) -> float:
    """Approximate turbidity as the drop in mean transmitted intensity vs baseline."""
    frame_mean = float(np.mean(_to_gray(frame)))
    baseline_mean = float(np.mean(_to_gray(baseline)))
    if baseline_mean == 0:
        return 0.0
    return (baseline_mean - frame_mean) / baseline_mean


def intensity_variance(frame: NDArray[Any]) -> float:
    return float(np.var(_to_gray(frame)))


def glcm_texture(frame: NDArray[Any]) -> tuple[float, float]:
    """Return GLCM contrast and homogeneity as texture descriptors."""
    gray = _to_gray(frame)
    reduced = (gray // 32).astype(np.uint8)
    glcm = graycomatrix(reduced, distances=[1], angles=[0], levels=8, symmetric=True, normed=True)
    contrast = float(graycoprops(glcm, "contrast")[0, 0])
    homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    return contrast, homogeneity


def dominant_hue_shift(frame: NDArray[Any], baseline: NDArray[Any]) -> float:
    """Mean hue shift vs baseline, relevant when the medium has a redox indicator."""
    if frame.ndim != 3 or baseline.ndim != 3:
        return 0.0
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float64)
    baseline_hsv = cv2.cvtColor(baseline, cv2.COLOR_BGR2HSV).astype(np.float64)
    return float(np.mean(frame_hsv[:, :, 0]) - np.mean(baseline_hsv[:, :, 0]))


def frame_delta(frame: NDArray[Any], baseline: NDArray[Any]) -> float:
    """Mean absolute per-pixel difference vs baseline (background subtraction)."""
    gray_frame = _to_gray(frame).astype(np.float64)
    gray_base = _to_gray(baseline).astype(np.float64)
    return float(np.mean(np.abs(gray_frame - gray_base)))


def extract_features(frame: NDArray[Any], baseline: NDArray[Any]) -> OpticalFeatures:
    contrast, homogeneity = glcm_texture(frame)
    return OpticalFeatures(
        relative_turbidity=relative_turbidity(frame, baseline),
        intensity_variance=intensity_variance(frame),
        glcm_contrast=contrast,
        glcm_homogeneity=homogeneity,
        dominant_hue_shift=dominant_hue_shift(frame, baseline),
        frame_delta=frame_delta(frame, baseline),
    )
