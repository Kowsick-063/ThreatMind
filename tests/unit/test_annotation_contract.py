import numpy as np
import pytest

from counterfactual.rollout import _annotate_point
from models.world_model.create_sequences import FEATURES


class MockProbabilityModel:

    def __init__(self, probability=0.2):
        self.probability = probability
        self.inputs = []

    def predict_probability(self, features):
        self.inputs.append(features.copy())
        return np.array([self.probability])


class MockCalibrator:

    def __init__(self, probability=0.8):
        self.probability = probability
        self.inputs = []
        self.classes_ = np.array([0, 1])

    def predict_proba(self, features):
        self.inputs.append(features.copy())

        return np.array([
            [1.0 - self.probability, self.probability]
        ])


class MockCategoryEstimator:

    def __init__(
        self,
        probabilities=(0.1, 0.7, 0.2),
        category="Bot",
    ):
        self.probabilities = probabilities
        self.category = category
        self.inputs = []
        self.classes_ = np.array(
            ["BENIGN", "Bot", "PortScan"]
        )

    def predict(self, features):
        self.inputs.append(features.copy())
        return np.array([self.category])

    def predict_proba(self, features):
        self.inputs.append(features.copy())
        return np.array([self.probabilities])


def _annotate(
    probability_model=None,
    calibrators=None,
    category_estimator=None,
    horizon=1,
    scaled_state=None,
):
    if probability_model is None:
        probability_model = MockProbabilityModel()

    if calibrators is None:
        calibrators = {1: MockCalibrator()}

    if category_estimator is None:
        category_estimator = MockCategoryEstimator()

    if scaled_state is None:
        scaled_state = np.zeros(len(FEATURES))

    point = {
        "state": {
            feature: 0.0
            for feature in FEATURES
        },
        "horizon": horizon,
    }

    return _annotate_point(
        point,
        scaled_state,
        horizon,
        probability_model,
        calibrators,
        category_estimator,
    )


def test_annotation_valid_output():
    result = _annotate()

    assert result["attack_probability"] == 0.8
    assert result["attack_category"] == "Bot"
    assert result["category_confidence"] == 0.7

    assert np.isfinite(result["risk"])
    assert 0.0 <= result["risk"] <= 1.0


def test_annotation_uses_normalized_features():
    features = np.linspace(
        -2.0, 2.0, len(FEATURES)
    )

    probability_model = MockProbabilityModel()
    category_estimator = MockCategoryEstimator()

    original = features.copy()

    _annotate(
        probability_model=probability_model,
        category_estimator=category_estimator,
        scaled_state=features,
    )

    expected = original.reshape(1, -1)

    np.testing.assert_allclose(
        probability_model.inputs[0],
        expected,
    )

    for received in category_estimator.inputs:
        np.testing.assert_allclose(
            received,
            expected,
        )

    np.testing.assert_array_equal(
        features,
        original,
    )


def test_annotation_calibrator_receives_logit():
    calibrator = MockCalibrator()

    _annotate(calibrators={1: calibrator})

    np.testing.assert_allclose(
        calibrator.inputs[0],
        [[-1.3862943611198906]],
    )


def test_annotation_selects_correct_horizon():
    first = MockCalibrator(0.3)
    second = MockCalibrator(0.9)

    result = _annotate(
        calibrators={1: first, 2: second},
        horizon=2,
    )

    assert result["attack_probability"] == 0.9
    assert len(first.inputs) == 0
    assert len(second.inputs) == 1


def test_missing_horizon_calibrator_is_rejected():
    with pytest.raises(
        ValueError,
        match="Missing calibrator",
    ):
        _annotate(
            calibrators={1: MockCalibrator()},
            horizon=2,
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_raw_probability_is_rejected(
    probability,
):
    with pytest.raises(
        ValueError,
        match="Raw attack probability",
    ):
        _annotate(
            probability_model=MockProbabilityModel(
                probability
            )
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_calibrated_probability_is_rejected(
    probability,
):
    with pytest.raises(
        ValueError,
        match="Calibrated attack probability",
    ):
        _annotate(
            calibrators={
                1: MockCalibrator(probability)
            }
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        (0.1, 0.2, 0.3),
        (np.nan, 0.5, 0.5),
        (np.inf, 0.0, 0.0),
        (-0.1, 0.5, 0.6),
        (0.5, 0.5),
    ],
)
def test_invalid_category_distribution_is_rejected(
    probabilities,
):
    with pytest.raises(
        ValueError,
        match="Attack category probabilities",
    ):
        _annotate(
            category_estimator=MockCategoryEstimator(
                probabilities=probabilities
            )
        )


def test_unsupported_category_is_rejected():
    with pytest.raises(
        ValueError,
        match="Unsupported attack category",
    ):
        _annotate(
            category_estimator=MockCategoryEstimator(
                category="DDoS"
            )
        )


@pytest.mark.parametrize(
    "probability",
    [0.0, 1.0],
)
def test_boundary_probabilities_produce_finite_logits(
    probability,
):
    calibrator = MockCalibrator()

    _annotate(
        probability_model=MockProbabilityModel(
            probability
        ),
        calibrators={1: calibrator},
    )

    assert np.isfinite(
        calibrator.inputs[0]
    ).all()