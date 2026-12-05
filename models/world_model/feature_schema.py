from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


SEQUENCE_LENGTH = 60
WINDOW_SECONDS = 5


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    description: str
    unit: str
    maximum: float | None = None


FEATURE_DEFINITIONS = (
    FeatureDefinition("flow_count", "Bidirectional endpoint flows in the window.", "flows"),
    FeatureDefinition("packet_count", "IPv4 packets in the window.", "packets"),
    FeatureDefinition("byte_count", "Captured frame bytes in the window.", "bytes"),
    FeatureDefinition("unique_sources", "Distinct source endpoints in the first-seen direction of each bidirectional flow.", "addresses"),
    FeatureDefinition("unique_destinations", "Distinct destination endpoints in the first-seen direction of each bidirectional flow.", "addresses"),
    FeatureDefinition("unique_ports", "Distinct non-null source and destination ports.", "ports"),
    FeatureDefinition("syn_count", "Flow-level distinct TCP flag masks containing SYN.", "flow flag masks"),
    FeatureDefinition("ack_count", "Flow-level distinct TCP flag masks containing ACK.", "flow flag masks"),
    FeatureDefinition("rst_count", "Flow-level distinct TCP flag masks containing RST.", "flow flag masks"),
    FeatureDefinition("fin_count", "Flow-level distinct TCP flag masks containing FIN.", "flow flag masks"),
    FeatureDefinition("psh_count", "Flow-level distinct TCP flag masks containing PSH.", "flow flag masks"),
    FeatureDefinition("mean_flow_duration", "Mean first-to-last packet duration within each window.", "seconds", WINDOW_SECONDS),
    FeatureDefinition("mean_packets_per_flow", "Mean packet count per bidirectional flow.", "packets/flow"),
    FeatureDefinition("mean_bytes_per_flow", "Mean captured bytes per bidirectional flow.", "bytes/flow"),
    FeatureDefinition("packets_per_second", "Packet count divided by the fixed window duration.", "packets/second"),
    FeatureDefinition("bytes_per_second", "Captured byte count divided by the fixed window duration.", "bytes/second"),
    FeatureDefinition("mean_ttl", "Mean IPv4 TTL across packets.", "hops", 255.0),
    FeatureDefinition("std_ttl", "Population standard deviation of IPv4 TTL.", "hops", 127.5),
    FeatureDefinition("mean_tcp_window", "Mean TCP window; non-TCP packets contribute an explicit zero.", "bytes", 65535.0),
    FeatureDefinition("std_tcp_window", "Population standard deviation of TCP window; non-TCP packets contribute an explicit zero.", "bytes", 32767.5),
    FeatureDefinition("mean_payload_size", "Mean TCP/UDP payload bytes; other protocols contribute an explicit zero.", "bytes", 65535.0),
    FeatureDefinition("std_payload_size", "Population standard deviation of payload bytes.", "bytes", 32767.5),
    FeatureDefinition("fragment_count", "Packets with IPv4 fragmentation flags or a non-zero fragment offset.", "packets"),
    FeatureDefinition("mean_iat", "Mean packet inter-arrival time in capture order; first processed packet uses zero.", "seconds"),
    FeatureDefinition("std_iat", "Population standard deviation of packet inter-arrival times.", "seconds"),
    FeatureDefinition("max_iat", "Maximum packet inter-arrival time.", "seconds"),
)

FEATURE_NAMES = tuple(definition.name for definition in FEATURE_DEFINITIONS)
FEATURE_COUNT = len(FEATURE_NAMES)
_FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
_MAXIMUMS = {
    _FEATURE_INDEX[definition.name]: definition.maximum
    for definition in FEATURE_DEFINITIONS
    if definition.maximum is not None
}


def validate_state_values(
    values: Any,
    *,
    context: str = "network state",
    enforce_domains: bool = True,
) -> np.ndarray:
    """Validate an ordered raw state or model-space array with 26 trailing features."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must contain numeric feature values.") from error

    if array.ndim < 1 or array.shape[-1] != FEATURE_COUNT:
        raise ValueError(
            f"{context} must have {FEATURE_COUNT} ordered features on its final axis; "
            f"got shape {array.shape}."
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{context} contains non-finite feature values.")
    if enforce_domains:
        negative = [
            FEATURE_NAMES[index]
            for index in range(FEATURE_COUNT)
            if np.any(array[..., index] < 0)
        ]
        if negative:
            raise ValueError(
                f"{context} contains values below the raw feature domain: {negative}."
            )
        for index, maximum in _MAXIMUMS.items():
            if np.any(array[..., index] > maximum):
                raise ValueError(
                    f"{context} feature {FEATURE_NAMES[index]!r} exceeds "
                    f"its maximum domain value {maximum}."
                )
    return array


def feature_vector_from_mapping(
    values: Mapping[str, Any],
    *,
    context: str = "network state",
    enforce_domains: bool = True,
) -> np.ndarray:
    """Return a feature-ordered vector, rejecting missing or invalid values."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{context} must be a mapping keyed by canonical feature names.")
    missing = [name for name in FEATURE_NAMES if name not in values]
    if missing:
        raise ValueError(f"{context} is missing required features: {missing}.")
    try:
        vector = np.asarray([values[name] for name in FEATURE_NAMES], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} contains non-numeric feature values.") from error
    return validate_state_values(
        vector,
        context=context,
        enforce_domains=enforce_domains,
    )


def validate_timestamps(
    timestamps: Any,
    *,
    context: str = "timestamps",
    expected_length: int | None = None,
    require_contiguous: bool = False,
) -> np.ndarray:
    """Validate finite, strictly increasing timestamps and optional 5-second cadence."""
    try:
        values = np.asarray(timestamps, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must be numeric.") from error
    if values.ndim != 1:
        raise ValueError(f"{context} must be one-dimensional; got shape {values.shape}.")
    if expected_length is not None and len(values) != expected_length:
        raise ValueError(
            f"{context} must contain {expected_length} values; got {len(values)}."
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{context} contains non-finite values.")
    differences = np.diff(values)
    if np.any(differences <= 0):
        raise ValueError(f"{context} must be strictly increasing.")
    if require_contiguous and np.any(differences != WINDOW_SECONDS):
        invalid = int(np.flatnonzero(differences != WINDOW_SECONDS)[0])
        raise ValueError(
            f"{context} has a gap between {values[invalid]} and "
            f"{values[invalid + 1]}; expected {WINDOW_SECONDS}-second intervals."
        )
    return values


def validate_state_sequence(
    values: Any,
    *,
    context: str = "state sequence",
    expected_length: int = SEQUENCE_LENGTH,
    timestamps: Any | None = None,
    enforce_domains: bool = True,
) -> np.ndarray:
    """Validate a complete (60, 26) raw sequence and, when supplied, its cadence."""
    array = validate_state_values(
        values,
        context=context,
        enforce_domains=enforce_domains,
    )
    if array.ndim != 2 or array.shape[0] != expected_length:
        raise ValueError(
            f"{context} must have shape ({expected_length}, {FEATURE_COUNT}); "
            f"got {array.shape}."
        )
    if timestamps is not None:
        validate_timestamps(
            timestamps,
            context=f"{context} timestamps",
            expected_length=expected_length,
            require_contiguous=True,
        )
    return array


def project_forecast_state(values: Any) -> tuple[np.ndarray, tuple[str, ...]]:
    """Project continuous model estimates onto documented raw feature domains."""
    array = validate_state_values(
        values,
        context="forecast state",
        enforce_domains=False,
    ).copy()
    adjustments = []
    for index, name in enumerate(FEATURE_NAMES):
        lower = 0.0
        upper = _MAXIMUMS.get(index)
        before = array[..., index].copy()
        if upper is None:
            array[..., index] = np.maximum(before, lower)
        else:
            array[..., index] = np.clip(before, lower, upper)
        if np.any(array[..., index] != before):
            adjustments.append(name)
    validate_state_values(array, context="projected forecast state")
    return array, tuple(adjustments)


__all__ = [
    "FEATURE_COUNT",
    "FEATURE_DEFINITIONS",
    "FEATURE_NAMES",
    "SEQUENCE_LENGTH",
    "WINDOW_SECONDS",
    "feature_vector_from_mapping",
    "project_forecast_state",
    "validate_state_sequence",
    "validate_state_values",
    "validate_timestamps",
]
