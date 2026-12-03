from __future__ import annotations

from pathlib import Path

import pytest

from backend.database import (
    DatabaseConfigurationError,
    PROJECT_ROOT,
    get_database_url,
)


def test_database_url_is_resolved_independent_of_current_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    url = "postgresql+psycopg://local-test-placeholder"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)

    assert get_database_url() == url
    assert PROJECT_ROOT.is_absolute()


def test_database_url_missing_error_has_local_configuration_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(
        DatabaseConfigurationError,
        match=r"DATABASE_URL is required.*Set it in",
    ):
        get_database_url()


def test_importing_database_does_not_require_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from backend import database

    assert database.get_engine.cache_info().currsize == 0
