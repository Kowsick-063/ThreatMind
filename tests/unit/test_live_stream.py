"""Unit tests for ThreatMind live stream ingestion, buffer, and SOC integration."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException

from backend.api import network as network_api
from backend.api import soc as soc_api
from backend.api import stream as stream_api
from counterfactual.graph_simulator import get_graph_snapshot_by_timestamp
from counterfactual.rollout import get_historical_sequence
from preprocessing.ingestion.live_stream import LiveStreamManager, LiveWindowAggregator


def _packet(timestamp: float, *, source_port: int = 50000, destination_port: int = 80) -> dict:
    return {
        "timestamp": timestamp,
        "source_ip": "192.168.10.10",
        "destination_ip": "192.168.10.50",
        "protocol": 6,
        "source_port": source_port,
        "destination_port": destination_port,
        "packet_length": 120,
        "tcp_flags": 2,
        "ttl": 64,
        "tcp_window_size": 8192,
        "payload_size": 64,
        "ip_fragmented": 0,
    }


def test_live_window_aggregator_does_not_invent_idle_states():
    agg = LiveWindowAggregator(window_seconds=5)
    t0 = 1796100000.0
    assert agg.add_packet(_packet(t0 + 1.0)) == []

    closed = agg.add_packet(_packet(t0 + 16.0))
    assert [w[0] for w in closed] == [t0]
    assert len(closed[0][1]) == 1
    flushed = agg.flush_until()
    assert [w[0] for w in flushed] == [t0 + 15.0]
    assert len(flushed[0][1]) == 1


def test_live_packet_aggregator_rejects_out_of_order_packets():
    agg = LiveWindowAggregator(window_seconds=5)
    agg.add_packet(_packet(1796100002.0))
    with pytest.raises(ValueError, match="out of order"):
        agg.add_packet(_packet(1796100001.0))


def test_packet_schema_rejects_payload_for_other_ip_protocols():
    agg = LiveWindowAggregator()
    packet = _packet(1796100000.0)
    packet.update(
        protocol=1,
        tcp_flags=None,
        tcp_window_size=0,
        payload_size=1,
    )

    with pytest.raises(ValueError, match="non-TCP/UDP"):
        agg.add_packet(packet)

    assert agg.current_window is None


def test_invalid_flow_batch_does_not_partially_mutate_live_aggregator():
    manager = LiveStreamManager(buffer_capacity=10)
    packet_feature = {
        "packet_length": 120,
        "ttl": 64,
        "tcp_window_size": 8192,
        "payload_size": 64,
        "ip_fragmented": 0,
        "iat": 0.0,
    }
    valid_flow = {
        "timestamp": 1796100000.0,
        "source_ip": "192.168.10.10",
        "destination_ip": "192.168.10.50",
        "protocol": 6,
        "source_port": 50000,
        "destination_port": 80,
        "packets": 1,
        "bytes": 120,
        "duration": 0.0,
        "tcp_flags": [2],
        "packet_features": [packet_feature],
    }
    invalid_flow = {
        **valid_flow,
        "timestamp": 1796100001.0,
        "bytes": 121,
    }

    with pytest.raises(ValueError, match="bytes must equal"):
        manager.ingest_batch(
            flows=[valid_flow, invalid_flow],
            flush=True,
            persist_db=False,
        )

    assert manager.aggregator.current_window is None
    assert manager.aggregator._flows == {}
    assert manager.status()["windows_buffered"] == 0

    fractional_protocol = {**valid_flow, "protocol": 6.5}
    with pytest.raises(ValueError, match="protocol must be an integer"):
        manager.ingest_batch(
            flows=[fractional_protocol],
            flush=True,
            persist_db=False,
        )
    assert manager.aggregator.current_window is None


def test_live_stream_manager_feeds_rollout_graph_and_soc(monkeypatch: pytest.MonkeyPatch):
    manager = LiveStreamManager(buffer_capacity=120)
    manager.auto_analyze = True

    monkeypatch.setattr("preprocessing.ingestion.live_stream.live_stream_manager", manager)
    monkeypatch.setattr("backend.api.stream.live_stream_manager", manager)

    # Start at a modern 2026 timestamp that does NOT exist in the 2017 CSV
    t0 = 1796100000.0

    # Push 10 windows first (< 60) -> sequence lookup must fail explicitly
    packets_initial = [
        {
            **_packet(t0 + i * 5.0 + 1.0, source_port=52000 + i),
            "source_ip": "192.168.10.15",
            "destination_ip": "192.168.10.50",
            "packet_length": 180,
        }
        for i in range(10)
    ]
    manager.ingest_batch(packets=packets_initial, flush=True, persist_db=False)
    assert manager.status()["windows_buffered"] == 10
    assert manager.status()["sequence_ready"] is False

    with pytest.raises(ValueError, match="Contiguous live sequence unavailable"):
        get_historical_sequence(t0 + 9 * 5.0)

    # Push windows 10..61 (total 62 contiguous windows)
    packets_more = [
        {
            **_packet(
                t0 + i * 5.0 + 1.0,
                source_port=52000 + i,
                destination_port=80 + (i % 70),
            ),
            "source_ip": "192.168.10.15",
            "destination_ip": "192.168.10.50",
            "packet_length": 240,
        }
        for i in range(10, 62)
    ]
    manager.ingest_batch(packets=packets_more, flush=True, persist_db=False)

    latest_ts = t0 + 61 * 5.0
    status = manager.status()
    assert status["windows_buffered"] == 62
    assert status["sequence_ready"] is True
    assert status["windows_needed_for_forecast"] == 0

    seq = get_historical_sequence(latest_ts)
    assert seq.shape == (60, 26)
    assert np.isfinite(seq).all()

    snap = get_graph_snapshot_by_timestamp(latest_ts)
    assert snap is not None
    assert "192.168.10.15" in snap.node_ids
    assert len(snap.edge_index) >= 1

    live_ts = soc_api.list_valid_timestamps(limit=50, offset=0, attack_label=None, attack_only=False, source="live")
    assert live_ts["total"] == 3
    assert live_ts["timestamps"][0]["timestamp"] == latest_ts
    assert live_ts["timestamps"][0]["source"] == "live"

    graph_payload = network_api.get_network_graph(timestamp=latest_ts, intervention_type="BLOCK_SOURCE", target="192.168.10.15")
    assert graph_payload["available"] is True
    assert graph_payload["graph_impact"]["edges_removed"] >= 1
    assert [
        (edge["source"], edge["target"])
        for edge in graph_payload["edges"]
    ] == [("192.168.10.15", "192.168.10.50")]

    soc_result = manager.latest_analysis
    assert soc_result is not None
    assert soc_result["status"] == "ANALYZED"
    assert soc_result["timestamp"] == latest_ts
    assert soc_result["graph"]["available"] is True
    assert [
        (edge["source"], edge["target"])
        for edge in soc_result["graph"]["edge_data"]
    ] == [("192.168.10.15", "192.168.10.50")]
    assert soc_result["risk"]["risk_level"] in {"LOW", "MODERATE", "HIGH"}
    assert len(soc_result["forecast"]["horizons"]) == 12
    assert len(soc_result["counterfactuals"]) == 7


def test_stream_api_endpoints_and_validation(monkeypatch: pytest.MonkeyPatch):
    manager = LiveStreamManager(buffer_capacity=120)
    manager.auto_analyze = False
    monkeypatch.setattr("preprocessing.ingestion.live_stream.live_stream_manager", manager)
    monkeypatch.setattr("backend.api.stream.live_stream_manager", manager)

    with patch.object(manager, "_persist_window_to_db"):
        resp = stream_api.ingest_stream_batch(
            stream_api.StreamIngestRequest(
                flows=[
                    stream_api.FlowInput(
                        timestamp=1796100500.0,
                        source_ip="203.0.113.10",
                        destination_ip="192.168.10.5",
                        protocol=6,
                        destination_port=22,
                        packets=20,
                        bytes=2400,
                        duration=0.19,
                        tcp_flags=[2, 16],
                        packet_features=[
                            stream_api.PacketFeatureInput(
                                packet_length=120,
                                ttl=64,
                                tcp_window_size=8192,
                                payload_size=64,
                                ip_fragmented=0,
                                iat=0.01,
                            )
                            for _ in range(20)
                        ],
                    )
                ],
                flush=True,
            )
        )
    assert resp["flows_accepted"] == 1
    assert resp["windows_emitted"] == 1
    assert stream_api.get_latest_stream_snapshot()["latest_window"]["flow_count"] == 1

    with pytest.raises(HTTPException) as exc_info:
        stream_api.start_stream(stream_api.StreamStartRequest(mode="invalid_mode"))
    assert exc_info.value.status_code == 422
