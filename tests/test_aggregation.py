import numpy as np
import pytest

from hemovision.features.aggregation import (
    AGGREGATED_FEATURE_NAMES,
    VialRecord,
    aggregate_features,
    build_matrix,
    control_turbidity_std,
    onset_frame,
    onset_index,
    turbidity_slope,
)


def _record(label, turbidity):
    turbidity = np.asarray(turbidity, dtype=np.float64)
    frames = np.arange(turbidity.size, dtype=np.float64)
    return VialRecord(
        vial_id="v",
        label=label,
        frames=frames,
        turbidity=turbidity,
        variance=np.linspace(10.0, 20.0, turbidity.size),
        glcm_contrast=np.full(turbidity.size, 0.1),
        hue_delta=np.zeros(turbidity.size),
    )


class TestOnsetIndex:
    def test_empty_signal_returns_none(self):
        assert onset_index(np.array([], dtype=np.float64), 0.01) is None

    def test_no_crossing_returns_none(self):
        signal = np.full(8, 0.001, dtype=np.float64)
        assert onset_index(signal, control_std=0.01, sigma_threshold=3.0) is None

    def test_first_crossing_index(self):
        signal = np.array([0.0, 0.0, 0.0, 0.5, 0.6], dtype=np.float64)
        assert onset_index(signal, control_std=0.01, sigma_threshold=3.0) == 3


class TestTurbiditySlope:
    def test_flat_signal_zero_slope(self):
        frames = np.arange(5, dtype=np.float64)
        assert turbidity_slope(frames, np.full(5, 0.2)) == 0.0

    def test_single_point_zero_denominator(self):
        frames = np.array([3.0])
        assert turbidity_slope(frames, np.array([0.5])) == 0.0

    def test_matches_polyfit(self):
        frames = np.arange(10, dtype=np.float64)
        turbidity = 0.03 * frames + 0.1
        expected = float(np.polyfit(frames, turbidity, 1)[0])
        assert turbidity_slope(frames, turbidity) == pytest.approx(expected)


class TestControlStd:
    def test_no_controls_returns_floor(self):
        records = [_record(1, np.linspace(0, 0.5, 6))]
        assert control_turbidity_std(records) == 1e-6

    def test_pooled_std_positive(self):
        records = [_record(0, np.random.default_rng(0).normal(0, 0.01, 12))]
        assert control_turbidity_std(records) > 0.0


class TestAggregate:
    def test_feature_vector_shape_and_names(self):
        record = _record(1, np.linspace(0, 0.5, 8))
        vector = aggregate_features(record, control_std=0.01)
        assert vector.shape == (len(AGGREGATED_FEATURE_NAMES),)

    def test_onset_frame_sentinel_for_flat(self):
        record = _record(0, np.full(8, 0.001))
        assert onset_frame(record, control_std=0.01) == float(record.frames.size)

    def test_build_matrix_shapes(self):
        records = [_record(1, np.linspace(0, 0.5, 8)), _record(0, np.full(8, 0.001))]
        features, labels = build_matrix(records)
        assert features.shape == (2, len(AGGREGATED_FEATURE_NAMES))
        assert labels.tolist() == [1, 0]
