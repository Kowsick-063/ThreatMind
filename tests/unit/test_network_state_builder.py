import numpy as np
import pytest

from preprocessing.ingestion.dpkt_temporal_flow_builder import (
    build_temporal_flows_from_packets,
)
from preprocessing.ingestion.live_stream import LiveWindowAggregator
from preprocessing.temporal.network_state_builder import calculate_network_state


def _packet(
    timestamp: float,
    source_ip: str,
    destination_ip: str,
    source_port: int,
    destination_port: int,
    packet_length: int,
    tcp_flags: int,
    payload_size: int,
) -> dict:
    return {
        "timestamp": timestamp,
        "source_ip": source_ip,
        "destination_ip": destination_ip,
        "protocol": 6,
        "source_port": source_port,
        "destination_port": destination_port,
        "packet_length": packet_length,
        "tcp_flags": tcp_flags,
        "ttl": 64,
        "tcp_window_size": 8192,
        "payload_size": payload_size,
        "ip_fragmented": 0,
    }


def test_offline_and_live_packet_paths_produce_identical_state_features():
    packets = [
        _packet(
            1000.1,
            "192.0.2.10",
            "198.51.100.20",
            51000,
            443,
            120,
            2,
            60,
        ),
        _packet(
            1000.4,
            "198.51.100.20",
            "192.0.2.10",
            443,
            51000,
            150,
            16,
            90,
        ),
    ]

    offline_windows = list(build_temporal_flows_from_packets(packets))
    assert len(offline_windows) == 1
    offline_timestamp, offline_flows = offline_windows[0]

    aggregator = LiveWindowAggregator()
    for packet in packets:
        aggregator.add_packet(packet)
    live_timestamp, live_flows = aggregator.flush_until()[0]

    offline_state = calculate_network_state(offline_timestamp, offline_flows)
    live_state = calculate_network_state(live_timestamp, live_flows)
    features = [key for key in offline_state if key not in {"timestamp", "window_size_seconds"}]

    assert offline_timestamp == live_timestamp == 1000.0
    assert len(offline_flows) == len(live_flows) == 1
    np.testing.assert_allclose(
        [offline_state[name] for name in features],
        [live_state[name] for name in features],
    )
    assert offline_state["packet_count"] == 2
    assert offline_state["byte_count"] == 270
    assert offline_state["syn_count"] == 1
    assert offline_state["ack_count"] == 1
    assert offline_state["mean_iat"] == pytest.approx(0.15)
    assert offline_state["max_iat"] == pytest.approx(0.3)


def test_nonempty_flow_without_packet_features_is_rejected():
    with pytest.raises(ValueError, match="packet_features"):
        calculate_network_state(
            1000.0,
            [{
                "source_ip": "192.0.2.10",
                "destination_ip": "198.51.100.20",
                "source_port": 51000,
                "destination_port": 443,
                "packets": 1,
                "bytes": 120,
                "duration": 0.0,
                "tcp_flags": {2},
            }],
        )


def test_empty_state_is_explicitly_zero_and_out_of_order_packets_are_rejected():
    state = calculate_network_state(1000.0, [])
    assert state["packet_count"] == 0
    assert state["mean_ttl"] == 0.0

    packets = [
        _packet(1000.4, "192.0.2.10", "198.51.100.20", 51000, 443, 120, 2, 60),
        _packet(1000.1, "198.51.100.20", "192.0.2.10", 443, 51000, 150, 16, 90),
    ]
    with pytest.raises(ValueError, match="out of order"):
        list(build_temporal_flows_from_packets(packets))


def test_non_tcp_udp_flow_cannot_supply_payload_statistics():
    flow = {
        "source_ip": "192.0.2.10",
        "destination_ip": "198.51.100.20",
        "protocol": 1,
        "source_port": None,
        "destination_port": None,
        "packets": 1,
        "bytes": 100,
        "duration": 0.0,
        "tcp_flags": set(),
        "packet_features": [{
            "packet_length": 100,
            "ttl": 64,
            "tcp_window_size": 0,
            "payload_size": 1,
            "ip_fragmented": 0,
            "iat": 0.0,
        }],
    }

    with pytest.raises(ValueError, match="non-TCP/UDP"):
        calculate_network_state(1000.0, [flow])
