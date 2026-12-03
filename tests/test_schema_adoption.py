from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

import backend.schema_adoption as adoption
from backend.database import PROJECT_ROOT, Base, validate_test_database_url
from backend.models.incident import IncidentModel
from soc.incident_manager import _model_to_dict


APPLICATION_DATABASE_URL = os.getenv("DATABASE_URL")
pytestmark = pytest.mark.integration


def _test_database_name() -> str:
    return validate_test_database_url(
        os.environ["TEST_DATABASE_URL"],
        APPLICATION_DATABASE_URL,
    ).database


@pytest.fixture(scope="module")
def postgres_engine() -> Iterator[Engine]:
    test_database_url = os.getenv("TEST_DATABASE_URL")
    if not test_database_url:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL schema adoption tests.")

    test_url = validate_test_database_url(
        test_database_url,
        APPLICATION_DATABASE_URL,
    )
    engine = create_engine(test_url, pool_pre_ping=True)
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = test_url
    command.upgrade(config, "head")
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def legacy_connection(
    postgres_engine: Engine,
) -> Iterator[tuple[Connection, Any]]:
    connection = postgres_engine.connect()
    transaction = connection.begin()
    try:
        database = connection.execute(
            text("SELECT current_database()")
        ).scalar_one()
        assert database == _test_database_name()
        assert connection.execute(
            text("SELECT version_num FROM public.alembic_version")
        ).scalar_one() == adoption.ADOPTED_REVISION
        connection.execute(
            text(
                """
                ALTER TABLE public.incidents
                ALTER COLUMN decision_basis TYPE TEXT
                USING decision_basis::text
                """
            )
        )
        connection.execute(
            text(
                """
                UPDATE public.alembic_version
                SET version_num = :legacy
                """
            ),
            {"legacy": adoption.LEGACY_REVISION},
        )
        yield connection, transaction
    finally:
        if transaction.is_active:
            transaction.rollback()
        connection.close()


def _insert_incident(connection: Connection, decision_basis: str) -> None:
    connection.execute(
        text(
            """
            INSERT INTO public.incidents (
              incident_id, timestamp, status, created_at, updated_at,
              risk_level, peak_attack_probability, peak_horizon,
              attack_category, recommended_intervention, decision_basis,
              mitre_techniques, uncertainties, evidence
            ) VALUES (
              'phase2c-adoption-test', 123.0, 'DETECTED', now(), now(),
              'LOW', 0.25, 1, 'TEST', '{}'::jsonb, :basis,
              '[]'::jsonb, '[]'::jsonb, '{}'::jsonb
            )
            """
        ),
        {"basis": decision_basis},
    )


def test_valid_legacy_schema_adopts_objects_and_preserves_rows(
    legacy_connection: tuple[Connection, Any],
) -> None:
    connection, _ = legacy_connection
    _insert_incident(
        connection,
        '{"defense_score":0.75,"details":{"source":"synthetic"}}',
    )
    connection.execute(
        text(
            """
            INSERT INTO public.network_sessions (
              source_ip, destination_ip, start_time, created_at
            ) VALUES ('192.0.2.1', '198.51.100.2', now(), now())
            """
        )
    )

    result = adoption._adopt_in_transaction(
        connection,
        expected_database=_test_database_name(),
    )

    value = connection.execute(
        text(
            """
            SELECT decision_basis
            FROM public.incidents
            WHERE incident_id = 'phase2c-adoption-test'
            """
        )
    ).scalar_one()
    session = Session(bind=connection)
    try:
        incident = (
            session.query(IncidentModel)
            .filter_by(incident_id="phase2c-adoption-test")
            .one()
        )
        api_payload = _model_to_dict(incident)
    finally:
        session.close()
    basis_column = next(
        column
        for column in inspect(connection).get_columns("incidents", schema="public")
        if column["name"] == "decision_basis"
    )
    assert isinstance(basis_column["type"], JSONB)
    assert value == {
        "defense_score": 0.75,
        "details": {"source": "synthetic"},
    }
    assert api_payload["decision_basis"] == value
    assert result.starting_revision == adoption.LEGACY_REVISION
    assert result.revision == adoption.ADOPTED_REVISION
    assert result.row_counts["incidents"] == 1
    assert result.row_counts["network_sessions"] == 1
    assert connection.execute(
        text("SELECT version_num FROM public.alembic_version")
    ).scalar_one() == adoption.ADOPTED_REVISION


@pytest.mark.parametrize(
    "change",
    [
        "extra_table",
        "missing_table",
        "unexpected_type",
        "unexpected_constraint",
        "unexpected_revision_schema",
    ],
)
def test_unexpected_legacy_schema_is_rejected(
    legacy_connection: tuple[Connection, Any],
    change: str,
) -> None:
    connection, _ = legacy_connection
    if change == "extra_table":
        connection.execute(text("CREATE TABLE public.unexpected_adoption_table (id integer)"))
    elif change == "missing_table":
        connection.execute(text("DROP TABLE public.simulation_results"))
    elif change == "unexpected_type":
        connection.execute(
            text(
                "ALTER TABLE public.network_sessions "
                "ALTER COLUMN source_ip TYPE TEXT"
            )
        )
    elif change == "unexpected_constraint":
        connection.execute(
            text(
                "ALTER TABLE public.network_sessions "
                "ADD CONSTRAINT ck_adoption_unexpected CHECK (source_port IS NULL OR source_port >= 0)"
            )
        )
    else:
        connection.execute(
            text(
                "ALTER TABLE public.alembic_version "
                "ALTER COLUMN version_num TYPE TEXT"
            )
        )

    with pytest.raises(adoption.SchemaAdoptionError):
        adoption._adopt_in_transaction(
            connection,
            expected_database=_test_database_name(),
        )


@pytest.mark.parametrize(
    "value",
    [
        "",
        "not-json",
        "[]",
        "1",
        '"text"',
        "null",
        '{"duplicate":1,"duplicate":2}',
        '{"defense_score":"not-a-number"}',
    ],
)
def test_invalid_or_incompatible_json_is_rejected(
    legacy_connection: tuple[Connection, Any],
    value: str,
) -> None:
    connection, _ = legacy_connection
    _insert_incident(connection, value)

    with pytest.raises(adoption.SchemaAdoptionError):
        adoption._adopt_in_transaction(
            connection,
            expected_database=_test_database_name(),
        )

    column = next(
        column
        for column in inspect(connection).get_columns("incidents", schema="public")
        if column["name"] == "decision_basis"
    )
    assert not isinstance(column["type"], JSONB)
    assert connection.execute(
        text("SELECT version_num FROM public.alembic_version")
    ).scalar_one() == adoption.LEGACY_REVISION


def test_sql_null_and_json_null_remain_distinct_during_postgres_cast(
    postgres_engine: Engine,
) -> None:
    with postgres_engine.begin() as connection:
        connection.execute(
            text("CREATE TEMP TABLE decision_basis_probe (value TEXT)")
        )
        connection.execute(
            text(
                """
                INSERT INTO decision_basis_probe (value)
                VALUES (NULL), ('null'), (:object_value)
                """
            ),
            {"object_value": '{"key":1}'},
        )
        connection.execute(
            text(
                """
                ALTER TABLE decision_basis_probe
                ALTER COLUMN value TYPE JSONB USING value::jsonb
                """
            )
        )
        rows = connection.execute(
            text(
                """
                SELECT value IS NULL AS is_sql_null,
                       CASE WHEN value IS NULL THEN NULL ELSE jsonb_typeof(value) END AS json_type
                FROM decision_basis_probe
                ORDER BY value IS NOT NULL, jsonb_typeof(value) NULLS FIRST
                """
            )
        ).all()
        assert sum(bool(row.is_sql_null) for row in rows) == 1
        assert sum(row.json_type == "null" for row in rows) == 1
        assert sum(row.json_type == "object" for row in rows) == 1


def test_adoption_rejects_wrong_database_revision_and_already_adopted_schema(
    postgres_engine: Engine,
) -> None:
    with postgres_engine.begin() as connection:
        with pytest.raises(adoption.SchemaAdoptionError, match="Connected database"):
            adoption._adopt_in_transaction(
                connection,
                expected_database="not-the-test-database",
            )
        with pytest.raises(adoption.SchemaAdoptionError, match="already at"):
            adoption._adopt_in_transaction(
                connection,
                expected_database=_test_database_name(),
            )

    assert validate_test_database_url(
        os.environ["TEST_DATABASE_URL"],
        APPLICATION_DATABASE_URL,
    ).database != adoption.APPLICATION_DATABASE


def test_adoption_rejects_an_unexpected_starting_revision(
    legacy_connection: tuple[Connection, Any],
) -> None:
    connection, _ = legacy_connection
    connection.execute(
        text("UPDATE public.alembic_version SET version_num = 'unexpected_revision'")
    )
    with pytest.raises(adoption.SchemaAdoptionError, match="Expected starting revision"):
        adoption._adopt_in_transaction(
            connection,
            expected_database=_test_database_name(),
        )


def test_failed_revision_write_rolls_back_type_and_revision(
    legacy_connection: tuple[Connection, Any],
    postgres_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection, transaction = legacy_connection

    def fail_revision_write(_: Connection) -> None:
        raise RuntimeError("injected revision write failure")

    monkeypatch.setattr(adoption, "_write_head_revision", fail_revision_write)
    with pytest.raises(RuntimeError, match="injected"):
        adoption._adopt_in_transaction(
            connection,
            expected_database=_test_database_name(),
        )

    transaction.rollback()
    with postgres_engine.connect() as verify:
        assert verify.execute(
            text("SELECT version_num FROM public.alembic_version")
        ).scalar_one() == adoption.ADOPTED_REVISION
        column = next(
            column
            for column in inspect(verify).get_columns("incidents", schema="public")
            if column["name"] == "decision_basis"
        )
        assert isinstance(column["type"], JSONB)


def test_fresh_migration_upgrade_downgrade_and_reupgrade(
    postgres_engine: Engine,
) -> None:
    schema = f"tm_fresh_{uuid4().hex}"
    with postgres_engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            config = Config(str(PROJECT_ROOT / "alembic.ini"))
            config.attributes["connection"] = connection

            command.upgrade(config, "head")
            command.upgrade(config, "head")
            tables = set(
                inspect(connection).get_table_names(schema=schema)
            )
            assert tables == set(adoption.APPLICATION_TABLES) | {"alembic_version"}
            assert connection.execute(
                text(
                    """
                    SELECT udt_name FROM information_schema.columns
                    WHERE table_schema = :schema
                      AND table_name = 'incidents'
                      AND column_name = 'decision_basis'
                    """
                ),
                {"schema": schema},
            ).scalar_one() == "jsonb"
            differences = compare_metadata(
                MigrationContext.configure(
                    connection,
                    opts={
                        "compare_type": True,
                        "compare_server_default": True,
                    },
                ),
                Base.metadata,
            )
            assert differences == []

            command.downgrade(config, adoption.LEGACY_REVISION)
            remaining = set(
                inspect(connection).get_table_names(schema=schema)
            )
            assert remaining == {"alembic_version"}
            assert connection.execute(
                text(f'SELECT version_num FROM "{schema}".alembic_version')
            ).scalar_one() == adoption.LEGACY_REVISION

            command.upgrade(config, "head")
            command.upgrade(config, "head")
            assert set(
                inspect(connection).get_table_names(schema=schema)
            ) == set(adoption.APPLICATION_TABLES) | {"alembic_version"}
            assert connection.execute(
                text(f'SELECT version_num FROM "{schema}".alembic_version')
            ).scalar_one() == adoption.ADOPTED_REVISION
        finally:
            transaction.rollback()
