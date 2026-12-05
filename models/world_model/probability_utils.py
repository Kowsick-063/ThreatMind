import numpy as np


PROBABILITY_EPSILON = 1e-6


def validate_probabilities(
    probabilities,
    *,
    context="Probabilities",
):
    """Validate finite probabilities within [0, 1]."""

    values = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if values.size == 0:
        raise ValueError(
            f"{context} must not be empty."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{context} must be finite."
        )

    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError(
            f"{context} must be within [0, 1]."
        )

    return values


def validate_probability_distribution(
    probabilities,
    *,
    expected_shape,
    context="Probability distribution",
):
    """Validate a normalized probability distribution."""

    values = validate_probabilities(
        probabilities,
        context=context,
    )

    if values.shape != expected_shape:
        raise ValueError(
            f"{context} must have shape "
            f"{expected_shape}; got {values.shape}."
        )

    if not np.allclose(
        values.sum(axis=-1),
        1.0,
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError(
            f"{context} must sum to one."
        )

    return values


def safe_logit(probabilities):
    """Convert valid probabilities to finite logits."""

    values = validate_probabilities(probabilities)

    clipped = np.clip(
        values,
        PROBABILITY_EPSILON,
        1.0 - PROBABILITY_EPSILON,
    )

    return np.log(clipped / (1.0 - clipped))