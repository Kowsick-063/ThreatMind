from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.database import DatabaseConfigurationError
from backend.main import app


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
