from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from backend.database import DatabaseConfigurationError
from backend.main import app


def test_application_import_regression() -> None:
    module = importlib.import_module("backend.main")

    assert module.app is app


def test_router_registration_and_openapi_are_unique() -> None:
    api_routes = [route for route in app.routes if isinstance(route, APIRoute)]
    method_paths = [
        (method, route.path)
        for route in api_routes
        for method in route.methods or set()
    ]

    assert len(method_paths) == len(set(method_paths))

    schema = app.openapi()
    assert "/api/network/state" in schema["paths"]
    assert "/api/network/graph" in schema["paths"]
    assert "/api/network/topology" in schema["paths"]
    assert "/api/stream/ingest" in schema["paths"]


def test_application_startup_requires_database_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL is required"):
        with TestClient(app):
            pass


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("GET", "/", None),
        ("GET", "/health", None),
        ("POST", "/api/soc/analyze", {"timestamp": "not-a-number"}),
    ],
)
def test_http_api_responses(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    payload: dict[str, object] | None,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with TestClient(app) as client:
        response = client.request(method, path, json=payload)

    if path == "/":
        assert response.status_code == 200
        assert response.json()["project"] == "ThreatMind"
    elif path == "/health":
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    else:
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "timestamp"]


def test_health_reports_database_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with patch("backend.main.get_engine", side_effect=SQLAlchemyError("offline")):
        with TestClient(app) as client:
            response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "unavailable"
    assert "DATABASE_URL" in response.json()["detail"]["error"]


def test_readiness_checks_database_and_required_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")
    monkeypatch.delenv("THREATMIND_ARTIFACT_ROOT", raising=False)

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["checks"]["database"]["status"] == "healthy"
    assert response.json()["checks"]["inference_artifacts"]["status"] == "ready"


def test_readiness_is_unavailable_when_required_artifacts_are_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")
    monkeypatch.setenv("THREATMIND_ARTIFACT_ROOT", str(tmp_path))

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    payload = response.json()["detail"]
    assert payload["status"] == "unavailable"
    assert payload["checks"]["inference_artifacts"]["status"] == "unavailable"
    assert "lstm_world_model" in payload["checks"]["inference_artifacts"]["required_failures"]


def test_historical_network_state_http_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with TestClient(app) as client:
        response = client.get(
            "/api/network/state",
            params={"timestamp": 1499431310.0},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["source"] == "historical_dataset"
    assert abs(payload["timestamp"] - 1499431310.0) <= 5.0
    assert payload["features"]


def test_historical_graph_http_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with TestClient(app) as client:
        response = client.get(
            "/api/network/graph",
            params={"timestamp": 1499431310.0},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["nodes"]
    assert payload["edges"]
    node_ids = {node["id"] for node in payload["nodes"]}
    assert all(
        edge["source"] in node_ids and edge["target"] in node_ids
        for edge in payload["edges"]
    )


def test_historical_soc_and_forecast_http_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with TestClient(app) as client:
        soc_response = client.post(
            "/api/soc/analyze",
            json={"timestamp": 1499431310.0},
        )
        forecast_response = client.post(
            "/api/forecast/trajectory",
            json={"timestamp": 1499431310.0},
        )

    assert soc_response.status_code == 200
    soc_payload = soc_response.json()
    assert soc_payload["status"] == "ANALYZED"
    assert len(soc_payload["forecast"]["horizons"]) == 12
    assert soc_payload["graph"]["available"] is True
    soc_node_ids = {node["id"] for node in soc_payload["graph"]["node_data"]}
    assert all(
        edge["source"] in soc_node_ids and edge["target"] in soc_node_ids
        for edge in soc_payload["graph"]["edge_data"]
    )

    assert forecast_response.status_code == 200
    assert len(forecast_response.json()["trajectory"]) == 12


def test_historical_counterfactual_and_incident_validation_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with patch(
        "backend.api.counterfactual.persist_simulation_result",
        return_value=None,
    ):
        with TestClient(app) as client:
            counterfactual_response = client.post(
                "/api/counterfactual/simulate",
                json={
                    "current_timestamp": 1499431310.0,
                    "horizon": 12,
                    "intervention": {"type": "NO_ACTION", "target": 0},
                },
            )
            incident_response = client.get(
                "/api/incidents",
                params={"status": "INVALID"},
            )

    assert counterfactual_response.status_code == 200
    counterfactual_payload = counterfactual_response.json()
    assert len(counterfactual_payload["baseline_trajectory"]) == 12
    assert len(counterfactual_payload["counterfactual_trajectory"]) == 12
    assert incident_response.status_code == 422


def test_synthetic_stream_http_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.api import stream as stream_api
    from preprocessing import ingestion
    from preprocessing.ingestion.live_stream import LiveStreamManager

    manager = LiveStreamManager(buffer_capacity=10)
    manager.auto_analyze = False
    monkeypatch.setattr(ingestion.live_stream, "live_stream_manager", manager)
    monkeypatch.setattr(stream_api, "live_stream_manager", manager)
    monkeypatch.setattr(manager, "_persist_window_to_db", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")

    with TestClient(app) as client:
        ingest_response = client.post(
            "/api/stream/ingest",
            json={
                "flows": [
                    {
                        "timestamp": 1796100500.0,
                        "source_ip": "203.0.113.10",
                        "destination_ip": "192.168.10.5",
                        "protocol": 6,
                        "source_port": 51000,
                        "destination_port": 22,
                        "packets": 2,
                        "bytes": 240,
                        "duration": 0.1,
                        "tcp_flags": [2, 16],
                        "packet_features": [
                            {
                                "packet_length": 120,
                                "ttl": 64,
                                "tcp_window_size": 8192,
                                "payload_size": 64,
                                "ip_fragmented": 0,
                                "iat": 0.0,
                            },
                            {
                                "packet_length": 120,
                                "ttl": 64,
                                "tcp_window_size": 8192,
                                "payload_size": 64,
                                "ip_fragmented": 0,
                                "iat": 0.1,
                            },
                        ],
                    }
                ],
                "flush": True,
            },
        )
        status_response = client.get("/api/stream/status")
        latest_response = client.get("/api/stream/latest")
        invalid_response = client.post(
            "/api/stream/ingest",
            json={"packets": [{"source_ip": "", "destination_ip": "192.168.10.5"}]},
        )

    assert ingest_response.status_code == 200
    assert ingest_response.json()["flows_accepted"] == 1
    assert status_response.status_code == 200
    assert latest_response.status_code == 200
    assert latest_response.json()["latest_window"]["flow_count"] == 1
    assert invalid_response.status_code == 422
