import numpy as np

from hemovision.classification.onset import detect_growth_onset
from hemovision.features.optical import OpticalFeatures
from hemovision.features.timeseries import BottleTimeSeries
from hemovision.synthetic.generator import (
    CONTROL_LABEL,
    CSV_HEADER,
    GROWTH_LABEL,
    SyntheticConfig,
    generate_dataset,
    write_dataset_csv,
)

CONFIG = SyntheticConfig(n_vials_per_class=8, n_frames=16, seed=123)


def _turbidity_series(vial):
    series = BottleTimeSeries(bottle_id=vial.vial_id)
    for i in range(int(vial.frames.size)):
        features = OpticalFeatures(
            relative_turbidity=float(vial.turbidity[i]),
            intensity_variance=0.0,
            glcm_contrast=0.0,
            glcm_homogeneity=0.0,
            dominant_hue_shift=0.0,
            frame_delta=0.0,
        )
        series.add(float(vial.frames[i]), features)
    return series


class TestDatasetShape:
    def test_vial_count(self):
        dataset = generate_dataset(CONFIG)
        assert len(dataset) == 2 * CONFIG.n_vials_per_class

    def test_frames_per_vial(self):
        for vial in generate_dataset(CONFIG):
            assert vial.frames.size == CONFIG.n_frames
            assert vial.turbidity.size == CONFIG.n_frames

    def test_class_balance(self):
        dataset = generate_dataset(CONFIG)
        growth = [v for v in dataset if v.label == GROWTH_LABEL]
        control = [v for v in dataset if v.label == CONTROL_LABEL]
        assert len(growth) == CONFIG.n_vials_per_class
        assert len(control) == CONFIG.n_vials_per_class


class TestGroundTruth:
    def test_growth_has_onset_control_none(self):
        for vial in generate_dataset(CONFIG):
            if vial.label == GROWTH_LABEL:
                assert vial.onset_frame_true is not None
                assert CONFIG.onset_frame_min <= vial.onset_frame_true <= CONFIG.onset_frame_max
            else:
                assert vial.onset_frame_true is None


class TestOnsetSeparation:
    def test_growth_detected_control_not(self):
        dataset = generate_dataset(CONFIG)
        control_turbidity = np.concatenate(
            [v.turbidity for v in dataset if v.label == CONTROL_LABEL]
        )
        control_std = float(np.std(control_turbidity))
        for vial in dataset:
            result = detect_growth_onset(
                _turbidity_series(vial), control_std, sigma_threshold=5.0
            )
            if vial.label == GROWTH_LABEL:
                assert result.detected
            else:
                assert not result.detected


class TestReproducibility:
    def test_same_seed_same_values(self):
        first = generate_dataset(SyntheticConfig(n_vials_per_class=4, seed=7))
        second = generate_dataset(SyntheticConfig(n_vials_per_class=4, seed=7))
        for a, b in zip(first, second):
            assert np.array_equal(a.turbidity, b.turbidity)

    def test_different_seed_differs(self):
        first = generate_dataset(SyntheticConfig(n_vials_per_class=4, seed=1))
        second = generate_dataset(SyntheticConfig(n_vials_per_class=4, seed=2))
        assert not np.array_equal(first[0].turbidity, second[0].turbidity)


class TestCsv:
    def test_header_and_row_count(self, tmp_path):
        dataset = generate_dataset(CONFIG)
        out = write_dataset_csv(dataset, tmp_path / "series.csv")
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0] == ",".join(CSV_HEADER)
        assert len(lines) == 1 + 2 * CONFIG.n_vials_per_class * CONFIG.n_frames

    def test_control_rows_use_nan_onset(self, tmp_path):
        dataset = generate_dataset(CONFIG)
        out = write_dataset_csv(dataset, tmp_path / "series.csv")
        control_lines = [
            line
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.startswith("control_")
        ]
        assert control_lines
        assert all(line.endswith("NaN") for line in control_lines)
