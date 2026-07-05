import numpy as np
import pytest

from hemovision.features.aggregation import (
    aggregate_features,
    build_matrix,
    control_turbidity_std,
    onset_frame,
)
from hemovision.synthetic.generator import SyntheticConfig, generate_dataset, write_dataset_csv
from hemovision.training.train_baseline import (
    load_vial_records,
    train_and_evaluate,
    train_baseline,
)
from hemovision.utils.model_io import load_verified_model, save_model_with_hash


@pytest.fixture
def dataset_csv(tmp_path):
    config = SyntheticConfig(n_vials_per_class=15, n_frames=16, seed=99)
    return write_dataset_csv(generate_dataset(config), tmp_path / "series.csv")


class TestLoad:
    def test_record_count_and_labels(self, dataset_csv):
        records = load_vial_records(dataset_csv)
        assert len(records) == 30
        assert sum(r.label for r in records) == 15

    def test_frames_ordered(self, dataset_csv):
        for record in load_vial_records(dataset_csv):
            assert record.frames.size == 16
            assert np.all(np.diff(record.frames) > 0)


class TestAggregation:
    def test_growth_features_exceed_control(self, dataset_csv):
        records = load_vial_records(dataset_csv)
        control_std = control_turbidity_std(records)
        growth = next(r for r in records if r.label == 1)
        control = next(r for r in records if r.label == 0)
        growth_vector = aggregate_features(growth, control_std)
        control_vector = aggregate_features(control, control_std)
        assert growth_vector[0] > control_vector[0]
        assert growth_vector[1] > control_vector[1]
        assert growth_vector[2] > control_vector[2]

    def test_onset_frame_growth_earlier_than_control(self, dataset_csv):
        records = load_vial_records(dataset_csv)
        control_std = control_turbidity_std(records)
        n_frames = records[0].frames.size
        growth_onsets = [onset_frame(r, control_std) for r in records if r.label == 1]
        control_onsets = [onset_frame(r, control_std) for r in records if r.label == 0]
        assert all(onset < n_frames for onset in growth_onsets)
        assert np.mean(growth_onsets) < np.mean(control_onsets)


class TestTraining:
    def test_random_forest_accuracy_above_threshold(self, dataset_csv):
        records = load_vial_records(dataset_csv)
        features, labels = build_matrix(records)
        _, report = train_and_evaluate(features, labels)
        assert report.accuracy >= 0.8
        assert report.confusion.shape == (2, 2)

    def test_svm_trains_and_scores(self, dataset_csv):
        records = load_vial_records(dataset_csv)
        features, labels = build_matrix(records)
        _, report = train_and_evaluate(features, labels, model_type="svm")
        assert report.model_type == "svm"
        assert 0.0 <= report.accuracy <= 1.0


class TestModelIo:
    def test_save_and_verified_load_roundtrip(self, dataset_csv, tmp_path):
        records = load_vial_records(dataset_csv)
        features, labels = build_matrix(records)
        classifier, _ = train_and_evaluate(features, labels)
        model_path = tmp_path / "model.pkl"
        save_model_with_hash(classifier, model_path)
        loaded = load_verified_model(model_path)
        prediction = loaded.predict(features[0])
        assert isinstance(prediction.is_growing, bool)

    def test_tampered_model_is_rejected(self, dataset_csv, tmp_path):
        records = load_vial_records(dataset_csv)
        features, labels = build_matrix(records)
        classifier, _ = train_and_evaluate(features, labels)
        model_path = tmp_path / "model.pkl"
        save_model_with_hash(classifier, model_path)
        model_path.write_bytes(model_path.read_bytes() + b"tampered")
        with pytest.raises(ValueError):
            load_verified_model(model_path)


class TestTrainBaselineEndToEnd:
    def test_writes_model_and_returns_report(self, dataset_csv, tmp_path):
        model_path = tmp_path / "model.pkl"
        report = train_baseline(dataset_path=dataset_csv, model_path=model_path, compare_svm=True)
        assert report.model_type == "random_forest"
        assert report.accuracy >= 0.8
        assert model_path.exists()
        assert model_path.with_name(model_path.name + ".sha256").exists()
        loaded = load_verified_model(model_path)
        assert loaded.predict(build_matrix(load_vial_records(dataset_csv))[0][0]) is not None
