import numpy as np

from hemovision.features.optical import (
    extract_features,
    frame_delta,
    intensity_variance,
    relative_turbidity,
)


def _frame(value: int, size: int = 50):
    return np.full((size, size, 3), value, dtype=np.uint8)


class TestRelativeTurbidity:
    def test_no_change_is_zero(self):
        base = _frame(200)
        assert relative_turbidity(base, base) == 0.0

    def test_darker_frame_positive_turbidity(self):
        base = _frame(220)
        grown = _frame(150)
        assert relative_turbidity(grown, base) > 0.0

    def test_brighter_frame_negative_turbidity(self):
        base = _frame(150)
        brighter = _frame(220)
        assert relative_turbidity(brighter, base) < 0.0


class TestFrameDelta:
    def test_identical_frames_zero_delta(self):
        base = _frame(180)
        assert frame_delta(base, base) == 0.0

    def test_different_frames_positive_delta(self):
        assert frame_delta(_frame(100), _frame(200)) > 0.0


class TestIntensityVariance:
    def test_uniform_frame_zero_variance(self):
        assert intensity_variance(_frame(128)) == 0.0


class TestExtractFeatures:
    def test_returns_all_fields(self):
        base = _frame(220)
        grown = _frame(160)
        feats = extract_features(grown, base)
        assert feats.relative_turbidity > 0.0
        assert feats.frame_delta > 0.0
        assert isinstance(feats.glcm_contrast, float)
        assert isinstance(feats.glcm_homogeneity, float)
