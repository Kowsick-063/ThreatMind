import numpy as np
import pytest

from models.world_model.attack_category_estimation import (
    AttackCategoryEstimator,
)


def _estimator(temperature=1.0):
    estimator = AttackCategoryEstimator(
        temperature=temperature
    )

    estimator.classes_ = np.array(
        ["BENIGN", "Bot", "PortScan"]
    )

    estimator.centroids_ = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ],
        dtype=np.float64,
    )

    return estimator


def test_category_probabilities_sum_to_one():
    estimator = _estimator()

    features = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ]
    )

    probabilities = estimator.predict_proba(features)

    assert probabilities.shape == (3, 3)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(3),
    )


def test_category_softmax_prevents_underflow():
    estimator = _estimator()

    features = np.array([[1002.0, 0.0]])

    probabilities = estimator.predict_proba(features)

    expected = np.exp([-2.0, -1.0, 0.0])
    expected /= expected.sum()

    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities[0],
        expected,
        rtol=1e-7,
    )

    assert estimator.predict(features)[0] == "PortScan"


def test_category_softmax_preserves_normal_predictions():
    estimator = _estimator()

    features = np.array([[0.5, 0.0]])

    distances = estimator._distances(features)

    original_scores = np.exp(
        -distances / estimator.temperature
    )

    expected = original_scores / original_scores.sum(
        axis=1,
        keepdims=True,
    )

    actual = estimator.predict_proba(features)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-7,
    )


def test_category_prediction_selects_nearest_centroid():
    estimator = _estimator()

    features = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ]
    )

    predictions = estimator.predict(features)

    np.testing.assert_array_equal(
        predictions,
        ["BENIGN", "Bot", "PortScan"],
    )


@pytest.mark.parametrize(
    "temperature",
    [0.0, -1.0, np.nan, np.inf, -np.inf],
)
def test_invalid_temperature_is_rejected(temperature):
    estimator = _estimator(temperature)

    with pytest.raises(ValueError, match="temperature"):
        estimator.predict_proba(
            np.array([[1.0, 0.0]])
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_classifier_input_is_rejected(
    invalid_value,
):
    estimator = _estimator()

    features = np.array([[invalid_value, 0.0]])

    with pytest.raises(ValueError, match="non-finite"):
        estimator.predict_proba(features)

from models.world_model.probability_utils import (
    safe_logit,
    PROBABILITY_EPSILON,
)


@pytest.mark.parametrize(
    "probability, expected",
    [
        (0.0, -13.815509557963773),
        (0.2, -1.3862943611198906),
        (0.5, 0.0),
        (0.8, 1.3862943611198906),
        (1.0, 13.815509557935018),
    ],
)
def test_safe_logit_known_values(probability, expected):
    actual = safe_logit(probability)

    assert np.isfinite(actual)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-9,
    )


def test_safe_logit_vectorized_input():
    probabilities = np.array([0.2, 0.5, 0.8])

    actual = safe_logit(probabilities)

    np.testing.assert_allclose(
        actual,
        [-np.log(4), 0.0, np.log(4)],
    )


@pytest.mark.parametrize(
    "probability",
    [np.nan, np.inf, -np.inf],
)
def test_safe_logit_rejects_non_finite_values(probability):
    with pytest.raises(ValueError, match="finite"):
        safe_logit(probability)


@pytest.mark.parametrize(
    "probability",
    [-0.01, 1.01],
)
def test_safe_logit_rejects_invalid_range(probability):
    with pytest.raises(ValueError, match="within"):
        safe_logit(probability)


def test_safe_logit_preserves_training_epsilon():
    assert PROBABILITY_EPSILON == 1e-6


def test_training_uses_shared_logit():
    from evaluation.calibrate_probability_horizons import (
        safe_logit as training_logit,
    )

    assert training_logit is safe_logit


def test_runtime_uses_shared_logit():
    from counterfactual.rollout import (
        safe_logit as runtime_logit,
    )

    assert runtime_logit is safe_logit

from models.world_model.probability_utils import (
    validate_probabilities,
    validate_probability_distribution,
)


@pytest.mark.parametrize(
    "value",
    [0.0, 0.25, 0.5, 0.75, 1.0],
)
def test_valid_probability_is_accepted(value):
    assert float(validate_probabilities(value)) == value


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_probability_is_rejected(value):
    with pytest.raises(ValueError):
        validate_probabilities(value)


def test_empty_probability_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate_probabilities([])


def test_valid_probability_distribution():
    values = np.array([[0.2, 0.3, 0.5]])

    actual = validate_probability_distribution(
        values,
        expected_shape=(1, 3),
    )

    np.testing.assert_allclose(actual, values)


@pytest.mark.parametrize(
    "values",
    [
        [[0.2, 0.3, 0.4]],
        [[0.5, 0.5, 0.5]],
        [[0.0, 0.0, 0.0]],
    ],
)
def test_unnormalized_distribution_is_rejected(values):
    with pytest.raises(ValueError, match="sum to one"):
        validate_probability_distribution(
            values,
            expected_shape=(1, 3),
        )


@pytest.mark.parametrize(
    "values",
    [
        [0.2, 0.3, 0.5],
        [[0.5, 0.5]],
        [[0.5, 0.5], [0.5, 0.5]],
    ],
)
def test_invalid_distribution_shape_is_rejected(values):
    with pytest.raises(ValueError, match="shape"):
        validate_probability_distribution(
            values,
            expected_shape=(1, 3),
        )


@pytest.mark.parametrize(
    "values",
    [
        [[np.nan, 0.5, 0.5]],
        [[np.inf, 0.0, 0.0]],
        [[-0.1, 0.5, 0.6]],
        [[1.1, 0.0, 0.0]],
    ],
)
def test_invalid_distribution_values_are_rejected(values):
    with pytest.raises(ValueError):
        validate_probability_distribution(
            values,
            expected_shape=(1, 3),
        )