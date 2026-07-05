import numpy as np
import pytest

from hemovision.capture.roi import extract_center_roi


def test_center_roi_has_expected_size():
    image = np.zeros((100, 80, 3), dtype=np.uint8)
    roi = extract_center_roi(image, fraction=0.5)
    assert roi.shape == (50, 40, 3)


def test_full_fraction_returns_full_image():
    image = np.zeros((20, 20), dtype=np.uint8)
    roi = extract_center_roi(image, fraction=1.0)
    assert roi.shape == (20, 20)


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_invalid_fraction_raises(fraction):
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_center_roi(image, fraction=fraction)
