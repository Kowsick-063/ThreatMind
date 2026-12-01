"""Unit tests for extended ThreatMind backend API endpoints."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
_HAS_SQLALCHEMY = importlib.util.find_spec("sqlalchemy") is not None


@pytest.mark.skipif(not (_HAS_FASTAPI and _HAS_SQLALCHEMY), reason="fastapi/sqlalchemy not installed")
def test_list_valid_timestamps_finds_contiguous_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:test@localhost:5432/threatmind")

    from backend.api import soc as soc_api
    from counterfactual import rollout as rollout_module

    # 65 contiguous rows + 1 gap + 5 rows -> 6 valid 60-step windows
    t0 = 1500000000.0
    timestamps = [t0 + i * 5.0 for i in range(65)] + [t0 + 1000.0 + j * 5.0 for j in range(5)]
    df = pd.DataFrame({
        "timestamp": timestamps,
        "attack_label": ["BENIGN"] * 62 + ["PortScan"] * 3 + ["BENIGN"] * 5,
        "is_attack": [0] * 62 + [1] * 3 + [0] * 5,
    })
    csv_path = tmp_path / "states.csv"
    df.to_csv(csv_path, index=False)

    fake_graph_dataset = MagicMock()
    fake_graph_dataset.arrays = {"snapshot__timestamps": np.array([timestamps[64]], dtype=np.float64)}

    monkeypatch.setattr(rollout_module, "_HISTORICAL_STATES_PATH", csv_path)
    with patch.object(soc_api, "get_graph_dataset", return_value=fake_graph_dataset):
        all_resp = soc_api.list_valid_timestamps(limit=200, offset=0, attack_label=None, attack_only=False)
        attack_resp = soc_api.list_valid_timestamps(limit=200, offset=0, attack_label="portscan", attack_only=True)

    assert all_resp["available"] is True
    assert all_resp["total"] == 6
    assert all_resp["timestamps"][-1]["graph_available"] is True
    assert attack_resp["total"] == 3
    assert all(entry["attack_label"] == "PortScan" for entry in attack_resp["timestamps"])


@pytest.mark.skipif(not (_HAS_FASTAPI and _HAS_SQLALCHEMY), reason="fastapi/sqlalchemy not installed")
def test_get_network_graph_serializes_nodes_edges_and_intervention(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:test@localhost:5432/threatmind")

    from backend.api import network as network_api
    from counterfactual.graph_interventions import GraphSnapshotData

    snapshot = GraphSnapshotData(
        timestamp=1500000000.0,
        is_attack=1,
        label=2,
        node_ids=["192.168.10.5", "203.0.113.10"],
        node_features=np.zeros((2, 17), dtype=np.float32),
        edge_index=np.array([[1, 0]], dtype=np.int64),
        edge_features=np.array([[6, 51234, 80, 100, 5000, 4, 10, 5, 0, 0, 0]], dtype=np.float32),
        graph_features=np.array([2, 1, 1, 1, 100, 5000, 1, 1, 1, 1], dtype=np.float32),
    )

    with patch.object(network_api, "get_graph_snapshot_by_timestamp", return_value=snapshot):
        payload = network_api.get_network_graph(
            timestamp=1500000000.0,
            intervention_type="BLOCK_PORT",
            target="80",
        )

    assert payload["available"] is True
    assert payload["label"] == "PortScan"
    assert len(payload["nodes"]) == 2
    assert payload["nodes"][0]["is_internal"] is True
    assert payload["nodes"][1]["is_internal"] is False
    assert len(payload["edges"]) == 1
    assert payload["edges"][0]["destination_port"] == 80
    assert payload["edges"][0]["removed"] is True
    assert payload["graph_impact"]["edges_removed"] == 1


@pytest.mark.skipif(not (_HAS_FASTAPI and _HAS_SQLALCHEMY), reason="fastapi/sqlalchemy not installed")
def test_incidents_validation_and_cors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:test@localhost:5432/threatmind")

    from fastapi import HTTPException
    from backend.api import incidents as incidents_api
    from backend import main as main_module

    with pytest.raises(HTTPException) as exc_info:
        incidents_api.index(status="INVALID", risk_level=None)
    assert exc_info.value.status_code == 422

    with pytest.raises(HTTPException) as exc_info:
        incidents_api.index(status=None, risk_level="CRITICAL")
    assert exc_info.value.status_code == 422

    origins = main_module._get_cors_origins()
    assert "http://localhost:5173" in origins
    assert "http://127.0.0.1:5173" in origins


@pytest.mark.skipif(not (_HAS_FASTAPI and _HAS_SQLALCHEMY), reason="fastapi/sqlalchemy not installed")
def test_explain_attack_handles_missing_graph_dataset_and_missing_session_returns_404(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:test@localhost:5432/threatmind")

    from datetime import datetime, timezone
    from fastapi import HTTPException
    from backend.api import explain as explain_api
    from backend.api import network as network_api

    with patch.object(explain_api, "get_graph_snapshot_by_timestamp", side_effect=FileNotFoundError("missing graph")):
        result = explain_api.explain_attack(
            explain_api.ExplainRequest(
                timestamp=0.0,
                attack_probability=0.8,
                attack_category="PortScan",
                state={"unique_ports": 100.0},
            )
        )
    assert result["graph_available"] is False
    assert "summary" in result

    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.first.return_value = None
    with pytest.raises(HTTPException) as exc_info:
        network_api.create_event(
            network_api.NetworkEventCreate(
                event_type="PORT_SCAN_ALERT",
                timestamp=datetime.now(timezone.utc),
                session_id=999,
            ),
            db=fake_db,
        )
    assert exc_info.value.status_code == 404

