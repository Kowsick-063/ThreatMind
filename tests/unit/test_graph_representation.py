from __future__ import annotations

import numpy as np
import pytest
from fastapi import HTTPException

from counterfactual.graph_interventions import (
    GraphSnapshotData,
    apply_graph_intervention,
)
from graph.graph_builder import build_graph_snapshot
from graph_experiment.dataset import (
    EDGE_FEATURE_NAMES,
    GRAPH_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    _numeric,
    _snapshot_arrays,
    validate_graph_sequence,
)
from preprocessing.ingestion.live_stream import _snapshot_to_data
from soc.soc_orchestrator import _build_graph_data, _build_graph_topology, _get_edge_pairs


def _snapshot(
    edge_index: np.ndarray,
    *,
    node_count: int = 4,
    edge_features: np.ndarray | None = None,
) -> GraphSnapshotData:
    if edge_features is None:
        edge_features = np.zeros((len(edge_index), len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    return GraphSnapshotData(
        timestamp=1499431310.0,
        is_attack=0,
        label=0,
        node_ids=[f"node-{index}" for index in range(node_count)],
        node_features=np.arange(node_count * len(NODE_FEATURE_NAMES), dtype=np.float32).reshape(
            node_count,
            len(NODE_FEATURE_NAMES),
        ),
        edge_index=edge_index,
        edge_features=edge_features,
        graph_features=np.zeros(10, dtype=np.float32),
    )


def test_empty_graph_and_isolated_nodes_remain_available(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _snapshot(np.empty((0, 2), dtype=np.int64), node_count=3)
    monkeypatch.setattr(
        "soc.soc_orchestrator.get_graph_snapshot_by_timestamp",
        lambda _timestamp: graph,
    )
    monkeypatch.setattr(
        "backend.api.network.get_graph_snapshot_by_timestamp",
        lambda _timestamp: graph,
    )

    payload = _build_graph_data(graph.timestamp)
    from backend.api.network import get_network_graph

    network_payload = get_network_graph(
        timestamp=graph.timestamp,
        intervention_type=None,
        target="0",
    )

    assert payload["available"] is True
    assert payload["timestamp"] == graph.timestamp
    assert payload["nodes"] == 3
    assert payload["edges"] == 0
    assert payload["edge_data"] == []
    assert [node["connected"] for node in payload["node_data"]] == [False, False, False]
    assert network_payload["available"] is True
    assert network_payload["timestamp"] == graph.timestamp
    assert len(network_payload["nodes"]) == 3
    assert network_payload["edges"] == []


@pytest.mark.parametrize(
    ("edge_index", "expected_pairs"),
    [
        ([[0, 1]], [(0, 1)]),
        ([[0, 1], [1, 2]], [(0, 1), (1, 2)]),
        ([[0, 1], [1, 2], [2, 3]], [(0, 1), (1, 2), (2, 3)]),
    ],
)
def test_edge_rows_preserve_explicit_source_destination_pairs(
    edge_index: list[list[int]],
    expected_pairs: list[tuple[int, int]],
) -> None:
    graph = _snapshot(np.asarray(edge_index, dtype=np.int64))

    assert _get_edge_pairs(graph) == expected_pairs


def test_ambiguous_two_by_two_edges_are_two_rows_not_transposed() -> None:
    graph = _snapshot(np.asarray([[0, 1], [1, 2]], dtype=np.int64))

    assert _get_edge_pairs(graph) == [(0, 1), (1, 2)]


def test_invalid_edge_shape_and_node_indices_raise_actionable_errors() -> None:
    with pytest.raises(ValueError, match=r"canonical shape \(E, 2\)"):
        _snapshot(np.asarray([[0, 1, 2], [1, 2, 3]], dtype=np.int64))

    with pytest.raises(ValueError, match="outside the valid range"):
        _snapshot(np.asarray([[0, 4]], dtype=np.int64), node_count=4)


def test_edge_attributes_and_node_features_stay_aligned() -> None:
    edge_index = np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    edge_features = np.asarray(
        [
            [6, 51000, 80, 10, 1000, 1, 1, 2, 0, 0, 0],
            [17, 53000, 443, 20, 2200, 2, 0, 0, 0, 0, 0],
            [6, 54000, 22, 30, 3300, 3, 0, 1, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    graph = _snapshot(edge_index, edge_features=edge_features)

    nodes, edges = _build_graph_topology(graph)

    assert nodes[1]["features"]["packets_sent"] == float(graph.node_features[1, 0])
    assert [(edge["source"], edge["target"]) for edge in edges] == [
        ("node-0", "node-1"),
        ("node-1", "node-2"),
        ("node-2", "node-3"),
    ]
    for index, edge in enumerate(edges):
        assert edge["metadata"]["features"] == edge_features[index].tolist()
        assert edge["metadata"]["features_by_name"]["packets"] == edge_features[index, 3]
        assert edge["metadata"]["features_by_name"]["bytes"] == edge_features[index, 4]

    with pytest.raises(ValueError, match="aligned with edge_index"):
        GraphSnapshotData(
            timestamp=graph.timestamp,
            is_attack=graph.is_attack,
            label=graph.label,
            node_ids=graph.node_ids,
            node_features=graph.node_features,
            edge_index=graph.edge_index,
            edge_features=edge_features[:2],
            graph_features=graph.graph_features,
        )


def test_graph_intervention_removes_only_matching_edge_and_keeps_alignment() -> None:
    edge_index = np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    edge_features = np.asarray(
        [
            [6, 51000, 80, 10, 1000, 1, 1, 2, 0, 0, 0],
            [17, 53000, 443, 20, 2200, 2, 0, 0, 0, 0, 0],
            [6, 54000, 22, 30, 3300, 3, 0, 1, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    graph = _snapshot(edge_index, edge_features=edge_features)
    original_edges = graph.edge_index.copy()
    original_features = graph.edge_features.copy()

    counterfactual, removed = apply_graph_intervention(graph, {
        "type": "BLOCK_PORT",
        "target": "443",
    })

    assert removed == [1]
    assert counterfactual.edge_index.tolist() == [[0, 1], [2, 3]]
    np.testing.assert_array_equal(counterfactual.edge_features, edge_features[[0, 2]])
    assert counterfactual.node_ids == graph.node_ids
    np.testing.assert_array_equal(graph.edge_index, original_edges)
    np.testing.assert_array_equal(graph.edge_features, original_features)


def test_empty_live_graph_producer_emits_canonical_array_shapes() -> None:
    serialized = build_graph_snapshot([], window_start=100.0).to_dict()

    live_snapshot = _snapshot_to_data(serialized, default_timestamp=100.0)

    assert live_snapshot.node_features.shape == (0, 17)
    assert live_snapshot.edge_index.shape == (0, 2)
    assert live_snapshot.edge_features.shape == (0, 11)


def test_graph_snapshot_rejects_missing_or_nonfinite_features():
    serialized = build_graph_snapshot(
        [{
            "source_ip": "192.0.2.10",
            "destination_ip": "198.51.100.20",
            "source_port": None,
            "destination_port": None,
            "protocol": 1,
            "packets": 1,
            "bytes": 100,
            "tcp_flags": set(),
        }],
        window_start=100.0,
    ).to_dict()

    _, _, _, edge_values = _snapshot_arrays(serialized)
    assert edge_values.shape == (1, len(EDGE_FEATURE_NAMES))
    assert edge_values[0, EDGE_FEATURE_NAMES.index("source_port")] == 0.0
    assert edge_values[0, EDGE_FEATURE_NAMES.index("destination_port")] == 0.0

    missing_feature = build_graph_snapshot(
        [{
            "source_ip": "192.0.2.10",
            "destination_ip": "198.51.100.20",
            "source_port": 80,
            "destination_port": 443,
            "protocol": 6,
            "packets": 1,
            "bytes": 100,
            "tcp_flags": {2},
        }],
        window_start=100.0,
    ).to_dict()
    del missing_feature["edges"][0]["packets"]
    with pytest.raises(KeyError, match="packets"):
        _snapshot_arrays(missing_feature)

    missing_graph_feature = dict(serialized)
    missing_graph_feature["graph_features"] = {
        name: value
        for name, value in serialized["graph_features"].items()
        if name != GRAPH_FEATURE_NAMES[0]
    }
    with pytest.raises(KeyError, match=GRAPH_FEATURE_NAMES[0]):
        _snapshot_to_data(missing_graph_feature, default_timestamp=100.0)


def test_multivalue_graph_attributes_use_order_independent_mean() -> None:
    values = [1e16, 1.0, -1e16]

    forward = _numeric(values, feature_name="edge.test")
    reverse = _numeric(list(reversed(values)), feature_name="edge.test")

    assert forward == reverse


def test_graph_sequence_requires_exact_length_and_five_second_cadence():
    snapshots = [
        {
            "timestamp": 100.0 + index * 5.0,
            "node_features": np.zeros((1, len(NODE_FEATURE_NAMES))),
            "edge_index": np.empty((0, 2), dtype=np.int64),
            "edge_features": np.empty((0, len(EDGE_FEATURE_NAMES))),
            "graph_features": np.zeros(len(GRAPH_FEATURE_NAMES)),
        }
        for index in range(60)
    ]
    assert len(validate_graph_sequence(snapshots)) == 60

    snapshots[30]["timestamp"] += 5.0
    with pytest.raises(ValueError, match="contiguous"):
        validate_graph_sequence(snapshots)
    with pytest.raises(ValueError, match="exactly 60"):
        validate_graph_sequence(snapshots[:-1])


def test_invalid_snapshot_is_not_reported_as_available(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _snapshot(np.asarray([[0, 1]], dtype=np.int64), node_count=2)
    graph.edge_index = np.asarray([[0, 2]], dtype=np.int64)
    monkeypatch.setattr(
        "backend.api.network.get_graph_snapshot_by_timestamp",
        lambda _timestamp: graph,
    )

    from backend.api.network import get_network_graph

    with pytest.raises(HTTPException) as exc_info:
        get_network_graph(
            timestamp=graph.timestamp,
            intervention_type=None,
            target="0",
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["available"] is False
