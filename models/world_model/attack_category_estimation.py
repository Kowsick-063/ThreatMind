from pathlib import Path

import joblib
import numpy as np
from torch.cuda import temperature


MODEL_FILE = Path(
    "models/world_model/attack_category_estimation.joblib"
)


class AttackCategoryEstimator:
    """Nearest-centroid category estimator for observed training classes."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature
        self.classes_ = None
        self.centroids_ = None

    def fit(self, features, labels):
        labels = np.asarray(labels)
        self.classes_ = np.array(sorted(np.unique(labels)))
        self.centroids_ = np.asarray(
            [
                features[labels == label].mean(axis=0)
                for label in self.classes_
            ]
        )
        return self

    def _distances(self, features):
        differences = (
            features[:, None, :]
            - self.centroids_[None, :, :]
        )
        return np.linalg.norm(differences, axis=2)

    def predict_proba(self, features):
        temperature = float(self.temperature)

        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Category estimator temperature must be finite and positive."
            )

        distances = self._distances(features)

        if not np.isfinite(distances).all():
            raise ValueError(
                "Category estimator produced non-finite distances."
            )

        shifted_distances = (
            distances - distances.min(axis=1, keepdims=True)
        )

        with np.errstate(over="ignore", under="ignore"):
            scores = np.exp(-shifted_distances / temperature)

        probabilities = scores / scores.sum(
            axis=1,
            keepdims=True,
        )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Category estimator produced non-finite probabilities."
            )

        return probabilities

    def predict(self, features):
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]

    def save(self, path=MODEL_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path=MODEL_FILE):
        return joblib.load(path)
