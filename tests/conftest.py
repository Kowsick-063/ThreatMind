from __future__ import annotations

import os
from collections.abc import Callable, Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from backend.database import (
    PROJECT_ROOT,
    DatabaseConfigurationError,
    get_engine,
    validate_test_database_url,
)


APPLICATION_DATABASE_URL = os.getenv("DATABASE_URL")


@pytest.fixture(autouse=True)
def isolate_application_database(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Keep application database access in tests isolated from developer databases."""
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")
    get_engine.cache_clear()
    yield
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()


class SessionSpy:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = 0

    def add(self, instance: object) -> None:
        self.added.append(instance)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def session_spy() -> SessionSpy:
    return SessionSpy()


@pytest.fixture
def install_session_spy(
    monkeypatch: pytest.MonkeyPatch,
    session_spy: SessionSpy,
) -> Callable[[object], None]:
    def install(module: object) -> None:
        monkeypatch.setattr(module, "SessionLocal", lambda: session_spy)

    return install


@pytest.fixture
def isolated_incident_database(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    test_database_url = os.getenv("TEST_DATABASE_URL")
    if not test_database_url:
        pytest.skip(
            "Set TEST_DATABASE_URL to a dedicated PostgreSQL *_test database "
            "to run incident integration tests."
        )

    try:
        test_url = validate_test_database_url(
            test_database_url,
            APPLICATION_DATABASE_URL,
        )
    except DatabaseConfigurationError as exc:
        pytest.fail(str(exc))

    engine = create_engine(test_url, pool_pre_ping=True)
    try:
        config = Config(str(PROJECT_ROOT / "alembic.ini"))
        config.attributes["database_url"] = test_url
        command.upgrade(config, "head")
        connection = engine.connect()
    except SQLAlchemyError as exc:
        engine.dispose()
        pytest.fail(
            "Unable to initialize the dedicated PostgreSQL test schema: "
            f"{type(exc).__name__}"
        )

    transaction = connection.begin()
    test_session_factory = sessionmaker(
        bind=connection,
        join_transaction_mode="create_savepoint",
    )
    monkeypatch.setattr(
        "soc.incident_manager.SessionLocal",
        test_session_factory,
    )

    try:
        yield
    finally:
        transaction.rollback()
        connection.close()
        engine.dispose()
