from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


@dataclass
class GrowthPrediction:
    is_growing: bool
    probability: float


class GrowthClassifier:
    """Supervised classifier that labels a feature vector as growth or control."""

    def __init__(self, model: str = "random_forest") -> None:
        """Create an unfitted classifier of the given kind.

        Args:
            model: either "random_forest" or "svm".

        Raises:
            ValueError: if the model name is not recognized.
        """
        if model == "random_forest":
            self._clf = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model == "svm":
            self._clf = SVC(kernel="rbf", probability=True, random_state=42)
        else:
            raise ValueError(f"Unknown model: {model!r}")
        self._fitted = False

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int_]) -> None:
        """Fit the underlying estimator on a feature matrix and label vector."""
        self._clf.fit(features, labels)
        self._fitted = True

    def predict(self, features: NDArray[np.float64]) -> GrowthPrediction:
        """Predict growth for one feature vector or the first row of a matrix.

        Raises:
            RuntimeError: if called before the classifier is fitted.
        """
        if not self._fitted:
            raise RuntimeError("Classifier must be fitted before prediction")
        vector = features.reshape(1, -1) if features.ndim == 1 else features
        label = int(self._clf.predict(vector)[0])
        proba = float(self._clf.predict_proba(vector)[0, label])
        return GrowthPrediction(is_growing=bool(label), probability=proba)
