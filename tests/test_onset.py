import numpy as np

from hemovision.classification.onset import detect_growth_onset
from hemovision.features.timeseries import build_series


def _synthetic_sequence(n_frames: int, growth_rate: float, size: int = 60):
    """Build a frame sequence where mean intensity drops over time (turbidity)."""
    frames = []
    base = np.full((size, size, 3), 220, dtype=np.uint8)
    for i in range(n_frames):
        drop = int(growth_rate * i)
        frame = np.clip(base.astype(int) - drop, 0, 255).astype(np.uint8)
        frames.append((float(i * 30), frame))
    return frames


class TestGrowthOnset:
    def test_growing_bottle_detects_onset(self):
        frames = _synthetic_sequence(n_frames=10, growth_rate=8.0)
        series = build_series("growing", frames)
        result = detect_growth_onset(series, control_baseline_std=0.005, sigma_threshold=3.0)
        assert result.detected is True
        assert result.onset_minutes is not None

    def test_control_bottle_no_onset(self):
        frames = _synthetic_sequence(n_frames=10, growth_rate=0.0)
        series = build_series("control", frames)
        result = detect_growth_onset(series, control_baseline_std=0.01, sigma_threshold=3.0)
        assert result.detected is False
        assert result.onset_minutes is None

    def test_onset_is_monotonic_earlier_for_faster_growth(self):
        fast = build_series("fast", _synthetic_sequence(12, growth_rate=12.0))
        slow = build_series("slow", _synthetic_sequence(12, growth_rate=3.0))
        fast_onset = detect_growth_onset(fast, control_baseline_std=0.005)
        slow_onset = detect_growth_onset(slow, control_baseline_std=0.005)
        assert fast_onset.detected and slow_onset.detected
        assert fast_onset.onset_minutes <= slow_onset.onset_minutes

    def test_empty_series_returns_no_detection(self):
        frames = _synthetic_sequence(1, growth_rate=5.0)
        series = build_series("single", frames)
        result = detect_growth_onset(series, control_baseline_std=0.01)
        assert result.signal_column == 0
