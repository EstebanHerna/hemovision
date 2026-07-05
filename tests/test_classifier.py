import numpy as np
import pytest

from hemovision.classification.classifier import GrowthClassifier


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        GrowthClassifier(model="unknown")


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        GrowthClassifier().predict(np.zeros(4, dtype=np.float64))


def test_fit_then_predict_returns_prediction():
    features = np.array([[0.5, 200.0, 0.4, 7.0], [0.0, 10.0, 0.01, 16.0]], dtype=np.float64)
    labels = np.array([1, 0], dtype=np.int_)
    clf = GrowthClassifier(model="random_forest")
    clf.fit(features, labels)
    prediction = clf.predict(features[0])
    assert isinstance(prediction.is_growing, bool)
    assert 0.0 <= prediction.probability <= 1.0
