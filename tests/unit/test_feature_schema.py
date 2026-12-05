import numpy as np
import pytest

from models.world_model.feature_schema import (
    FEATURE_DEFINITIONS,
    FEATURE_NAMES,
    feature_vector_from_mapping,
    project_forecast_state,
    validate_state_sequence,
    validate_state_values,
)


def test_canonical_schema_has_26_unique_ordered_features():
    assert len(FEATURE_NAMES) == 26
    assert len(set(FEATURE_NAMES)) == 26
    assert tuple(item.name for item in FEATURE_DEFINITIONS) == FEATURE_NAMES


def test_named_states_reject_missing_and_out_of_domain_features():
    values = {name: 1.0 for name in FEATURE_NAMES}
    del values["mean_iat"]
    with pytest.raises(ValueError, match="missing required features"):
        feature_vector_from_mapping(values)

    values["mean_iat"] = -0.1
    with pytest.raises(ValueError, match="raw feature domain"):
        feature_vector_from_mapping(values)


def test_raw_history_requires_exact_shape_and_contiguous_timestamps():
    states = np.ones((60, 26), dtype=np.float32)
    timestamps = np.arange(60, dtype=np.float64) * 5.0
    validate_state_sequence(states, timestamps=timestamps)

    timestamps[30:] += 5.0
    with pytest.raises(ValueError, match="gap"):
        validate_state_sequence(states, timestamps=timestamps)
    with pytest.raises(ValueError, match="shape"):
        validate_state_sequence(states[:-1])


def test_model_space_may_be_negative_but_raw_states_may_not():
    normalized = np.full((1, 26), -1.0)
    validate_state_values(normalized, enforce_domains=False)
    with pytest.raises(ValueError, match="raw feature domain"):
        validate_state_values(normalized)


def test_forecast_projection_reports_each_adjusted_feature():
    values = np.ones(26)
    values[FEATURE_NAMES.index("packet_count")] = -2.0
    values[FEATURE_NAMES.index("mean_ttl")] = 300.0

    projected, adjusted = project_forecast_state(values)

    assert projected[FEATURE_NAMES.index("packet_count")] == 0.0
    assert projected[FEATURE_NAMES.index("mean_ttl")] == 255.0
    assert adjusted == ("packet_count", "mean_ttl")
EXPECTED_FEATURE_ORDER = (
    "flow_count",
    "packet_count",
    "byte_count",
    "unique_sources",
    "unique_destinations",
    "unique_ports",
    "syn_count",
    "ack_count",
    "rst_count",
    "fin_count",
    "psh_count",
    "mean_flow_duration",
    "mean_packets_per_flow",
    "mean_bytes_per_flow",
    "packets_per_second",
    "bytes_per_second",
    "mean_ttl",
    "std_ttl",
    "mean_tcp_window",
    "std_tcp_window",
    "mean_payload_size",
    "std_payload_size",
    "fragment_count",
    "mean_iat",
    "std_iat",
    "max_iat",
)


def test_independent_canonical_feature_order():
    assert FEATURE_NAMES == EXPECTED_FEATURE_ORDER


def test_mapping_preserves_canonical_feature_order():
    expected = np.arange(1, 27, dtype=np.float64)

    expected[
        EXPECTED_FEATURE_ORDER.index("mean_flow_duration")
    ] = 2.5

    mapping = dict(
        reversed(list(zip(EXPECTED_FEATURE_ORDER, expected)))
    )

    actual = feature_vector_from_mapping(mapping)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
@pytest.mark.parametrize(
    "enforce_domains",
    [True, False],
)
def test_non_finite_features_are_rejected(
    invalid_value,
    enforce_domains,
):
    values = np.ones(26)
    values[5] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        validate_state_values(
            values,
            enforce_domains=enforce_domains,
        )


@pytest.mark.parametrize(
    "shape",
    [(25,), (27,), (60, 25), (60, 27)],
)
def test_invalid_feature_dimensions_are_rejected(shape):
    values = np.ones(shape)

    with pytest.raises(ValueError, match="26 ordered features"):
        validate_state_values(values)


@pytest.mark.parametrize(
    "feature, maximum",
    [
        ("mean_flow_duration", 5.0),
        ("mean_ttl", 255.0),
        ("std_ttl", 127.5),
        ("mean_tcp_window", 65535.0),
        ("std_tcp_window", 32767.5),
        ("mean_payload_size", 65535.0),
        ("std_payload_size", 32767.5),
    ],
)
def test_feature_upper_bound_validation(feature, maximum):
    values = np.ones(26)
    index = EXPECTED_FEATURE_ORDER.index(feature)

    values[index] = maximum
    validate_state_values(values)

    values[index] = maximum + 1.0

    with pytest.raises(ValueError, match="maximum domain"):
        validate_state_values(values)


@pytest.mark.parametrize("mode", ["duplicate", "reversed"])
def test_invalid_timestamp_order_is_rejected(mode):
    states = np.ones((60, 26))
    timestamps = np.arange(60, dtype=np.float64) * 5.0

    if mode == "duplicate":
        timestamps[30] = timestamps[29]
    else:
        timestamps[30] = timestamps[29] - 5.0

    with pytest.raises(ValueError, match="strictly increasing"):
        validate_state_sequence(
            states,
            timestamps=timestamps,
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_non_finite_timestamps_are_rejected(invalid_value):
    states = np.ones((60, 26))
    timestamps = np.arange(60, dtype=np.float64) * 5.0
    timestamps[30] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        validate_state_sequence(
            states,
            timestamps=timestamps,
        )


def test_forecast_projection_does_not_mutate_input():
    values = np.ones(26, dtype=np.float64)

    values[FEATURE_NAMES.index("packet_count")] = -5.0
    values[FEATURE_NAMES.index("mean_ttl")] = 300.0

    original = values.copy()

    projected, adjustments = project_forecast_state(values)

    np.testing.assert_array_equal(values, original)

    assert not np.shares_memory(projected, values)
    assert adjustments == ("packet_count", "mean_ttl")

    validate_state_values(projected)