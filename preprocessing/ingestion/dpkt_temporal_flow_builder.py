from itertools import islice
import math

from preprocessing.ingestion.dpkt_stream import (
    stream_pcap,
)
from preprocessing.temporal.packet_schema import validate_packet_record


def create_flow_key(packet: dict):
    """
    Create a bidirectional flow key.

    The two endpoints are sorted so that traffic in
    either direction belongs to the same flow.
    """

    endpoint_a = (
        packet["source_ip"],
        packet["source_port"],
    )

    endpoint_b = (
        packet["destination_ip"],
        packet["destination_port"],
    )

    endpoints = sorted(
        [endpoint_a, endpoint_b],
        key=lambda endpoint: (
            endpoint[0],
            -1 if endpoint[1] is None else endpoint[1],
        ),
    )

    return (
        endpoints[0],
        endpoints[1],
        packet["protocol"],
    )


def build_temporal_flows(
    pcap_file: str,
    window_seconds: int = 5,
    max_packets: int | None = None,
):
    """
    Build bidirectional flows inside temporal windows.

    The PCAP is streamed and never loaded completely
    into memory.
    """

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")
    if max_packets is not None and max_packets < 0:
        raise ValueError("max_packets must be non-negative.")
    packets = stream_pcap(pcap_file)
    if max_packets is not None:
        packets = islice(packets, max_packets)
    yield from build_temporal_flows_from_packets(packets, window_seconds)


def build_temporal_flows_from_packets(
    packets,
    window_seconds: int = 5,
):
    """Build the same windowed flow records from a normalized packet iterable."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")

    current_window = None
    flows = {}
    previous_timestamp = None

    def finalize(window_flows):
        finalized = []
        for flow in window_flows.values():
            flow["duration"] = float(flow["end_time"]) - float(flow["start_time"])
            finalized.append(flow)
        return finalized

    for packet_index, raw_packet in enumerate(packets):
        try:
            timestamp = float(raw_packet["timestamp"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Packet {packet_index} has no valid timestamp.") from error
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"Packet {packet_index} timestamp must be finite and non-negative.")
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError(
                f"Packet timestamps are out of order: {timestamp} follows {previous_timestamp}."
            )
        expected_iat = 0.0 if previous_timestamp is None else timestamp - previous_timestamp
        packet = validate_packet_record(
            raw_packet,
            expected_iat=expected_iat,
            context=f"packet {packet_index}",
        )
        previous_timestamp = timestamp
        window_start = math.floor(timestamp / window_seconds) * window_seconds

        if current_window is None:
            current_window = window_start
        elif window_start > current_window:
            yield current_window, finalize(flows)
            flows = {}
            current_window = window_start
        elif window_start < current_window:
            raise ValueError("Packet timestamps moved to an earlier temporal window.")

        key = create_flow_key(packet)
        if key not in flows:
            flows[key] = {
                "source_ip": packet["source_ip"],
                "destination_ip": packet["destination_ip"],
                "source_port": packet["source_port"],
                "destination_port": packet["destination_port"],
                "protocol": packet["protocol"],
                "start_time": timestamp,
                "end_time": timestamp,
                "packets": 0,
                "bytes": 0,
                "tcp_flags": set(),
                "packet_features": [],
            }
        flow = flows[key]
        flow["packets"] += 1
        flow["bytes"] += packet["packet_length"]
        flow["end_time"] = timestamp
        flow["packet_features"].append({
            "packet_length": packet["packet_length"],
            "ttl": packet["ttl"],
            "tcp_window_size": packet["tcp_window_size"],
            "payload_size": packet["payload_size"],
            "ip_fragmented": packet["ip_fragmented"],
            "iat": packet["iat"],
        })
        if packet["tcp_flags"] is not None:
            flow["tcp_flags"].add(packet["tcp_flags"])

    if flows:
        yield current_window, finalize(flows)