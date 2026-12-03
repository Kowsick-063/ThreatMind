from __future__ import annotations

from pathlib import Path

import pytest

from backend.database import (
    DatabaseConfigurationError,
    PROJECT_ROOT,
    get_database_url,
    validate_test_database_url,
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


@pytest.mark.parametrize(
    "url",
    [
        "sqlite+pysqlite:///:memory:",
        "postgresql+psycopg2://user:password@localhost/threatmind",
        "not-a-database-url",
    ],
)
def test_test_database_url_rejects_non_postgresql_or_unsafe_names(
    url: str,
) -> None:
    with pytest.raises(DatabaseConfigurationError):
        validate_test_database_url(url)


def test_test_database_url_rejects_application_database_name() -> None:
    with pytest.raises(
        DatabaseConfigurationError,
        match="must not target the application database",
    ):
        validate_test_database_url(
            "postgresql+psycopg2://user:password@localhost/threatmind_test",
            "postgresql+psycopg2://user:password@localhost/threatmind_test",
        )


def test_test_database_url_accepts_dedicated_postgresql_database() -> None:
    url = validate_test_database_url(
        "postgresql+psycopg2://user:password@localhost/threatmind_test",
        "postgresql+psycopg2://user:password@localhost/threatmind",
    )

    assert url.database == "threatmind_test"
    assert url.get_backend_name() == "postgresql"
