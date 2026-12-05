from __future__ import annotations

import ipaddress
import math
from collections.abc import Mapping
from typing import Any


def validate_packet_record(
    packet: Mapping[str, Any],
    *,
    expected_iat: float,
    context: str = "packet",
) -> dict[str, Any]:
    """Validate a normalized IPv4 packet and attach its measured inter-arrival time."""
    required = {
        "timestamp",
        "source_ip",
        "destination_ip",
        "protocol",
        "source_port",
        "destination_port",
        "packet_length",
        "tcp_flags",
        "ttl",
        "tcp_window_size",
        "payload_size",
        "ip_fragmented",
    }
    missing = sorted(required - packet.keys())
    if missing:
        raise ValueError(f"{context} is missing required fields: {missing}.")

    def numeric(name: str, minimum: float, maximum: float | None = None) -> float:
        try:
            value = float(packet[name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context} field {name!r} must be numeric.") from error
        if not math.isfinite(value) or value < minimum:
            raise ValueError(
                f"{context} field {name!r} must be finite and at least {minimum}."
            )
        if maximum is not None and value > maximum:
            raise ValueError(
                f"{context} field {name!r} must not exceed {maximum}."
            )
        return value

    timestamp = numeric("timestamp", 0)
    if not math.isfinite(expected_iat) or expected_iat < 0:
        raise ValueError("expected_iat must be finite and non-negative.")
    for name in ("source_ip", "destination_ip"):
        try:
            address = ipaddress.ip_address(str(packet[name]))
        except ValueError as error:
            raise ValueError(f"{context} field {name!r} must be a valid IPv4 address.") from error
        if address.version != 4:
            raise ValueError(f"{context} field {name!r} must be a valid IPv4 address.")

    protocol = numeric("protocol", 0, 255)
    packet_length = numeric("packet_length", 1)
    ttl = numeric("ttl", 0, 255)
    window_size = numeric("tcp_window_size", 0, 65535)
    payload_size = numeric("payload_size", 0, 65535)
    fragmented = numeric("ip_fragmented", 0, 1)
    if not all(
        value.is_integer()
        for value in (protocol, packet_length, ttl, window_size, payload_size, fragmented)
    ):
        raise ValueError(f"{context} integer fields must be whole numbers.")

    ports: dict[str, int | None] = {}
    for name in ("source_port", "destination_port"):
        raw_port = packet[name]
        if raw_port is None:
            ports[name] = None
            continue
        port = numeric(name, 0, 65535)
        if not port.is_integer():
            raise ValueError(f"{context} field {name!r} must be a whole number.")
        ports[name] = int(port)

    tcp_flags = packet["tcp_flags"]
    if tcp_flags is not None:
        try:
            flag_value = float(tcp_flags)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context} field 'tcp_flags' must be an integer or null.") from error
        if not math.isfinite(flag_value) or not flag_value.is_integer() or not 0 <= flag_value <= 255:
            raise ValueError(f"{context} field 'tcp_flags' must be an integer from 0 to 255.")
        tcp_flags = int(flag_value)

    is_fragmented = int(fragmented)
    if int(protocol) == 6:
        if not is_fragmented and (ports["source_port"] is None or ports["destination_port"] is None):
            raise ValueError(f"{context} TCP ports are required for an unfragmented packet.")
        if not is_fragmented and tcp_flags is None:
            raise ValueError(f"{context} TCP flags are required for an unfragmented packet.")
    elif tcp_flags is not None or int(window_size) != 0:
        raise ValueError(
            f"{context} non-TCP packets must use null tcp_flags and zero tcp_window_size."
        )
    elif int(protocol) == 17 and not is_fragmented and (
        ports["source_port"] is None or ports["destination_port"] is None
    ):
        raise ValueError(f"{context} UDP ports are required for an unfragmented packet.")
    if int(protocol) not in {6, 17} and int(payload_size) != 0:
        raise ValueError(
            f"{context} non-TCP/UDP packets must contribute zero payload size."
        )

    supplied_iat = packet.get("iat")
    if supplied_iat is not None:
        try:
            iat = float(supplied_iat)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context} field 'iat' must be numeric.") from error
        if not math.isfinite(iat) or iat < 0:
            raise ValueError(f"{context} field 'iat' must be finite and non-negative.")
        if not math.isclose(iat, expected_iat, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"{context} supplied iat {iat} does not match the observed "
                f"inter-arrival time {expected_iat}."
            )

    return {
        "timestamp": timestamp,
        "source_ip": str(packet["source_ip"]),
        "destination_ip": str(packet["destination_ip"]),
        "protocol": int(protocol),
        "source_port": ports["source_port"],
        "destination_port": ports["destination_port"],
        "packet_length": int(packet_length),
        "tcp_flags": tcp_flags,
        "ttl": int(ttl),
        "tcp_window_size": int(window_size),
        "payload_size": int(payload_size),
        "ip_fragmented": is_fragmented,
        "iat": float(expected_iat),
    }


__all__ = ["validate_packet_record"]
