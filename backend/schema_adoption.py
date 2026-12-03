from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from typing import Any

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, Engine, String, create_engine, inspect, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import URL, make_url
from sqlalchemy.sql.sqltypes import Text

from backend.database import Base, get_database_url
from backend.models import (
    AttackTrajectory,
    Intervention,
    NetworkEvent,
    NetworkSession,
    NetworkState,
    Prediction,
    SimulationResult,
)
from backend.models.incident import IncidentLifecycleModel, IncidentModel


LEGACY_REVISION = "c9023999874c"
ADOPTED_REVISION = "d34f61c2a809"
APPLICATION_DATABASE = "threatmind"
STAGING_DATABASE = "threatmind_adoption_test"
APPLICATION_MODELS = (
    AttackTrajectory,
    IncidentLifecycleModel,
    IncidentModel,
    Intervention,
    NetworkEvent,
    NetworkSession,
    NetworkState,
    Prediction,
    SimulationResult,
)
APPLICATION_TABLES = tuple(sorted(model.__tablename__ for model in APPLICATION_MODELS))
DECISION_BASIS_NUMERIC_FIELDS = (
    "defense_score",
    "risk_reduction",
    "operational_cost",
    "service_disruption_cost",
    "graph_attack_surface_reduction",
    "graph_attack_path_reduction",
    "edges_removed",
    "affected_paths",
)
if set(APPLICATION_TABLES) != set(Base.metadata.tables):
    raise RuntimeError("Alembic ORM metadata is missing an application model.")
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SchemaAdoptionError(RuntimeError):
    """Raised when a legacy schema or its data is not safe to adopt."""


@dataclass(frozen=True)
class AdoptionResult:
    database: str
    starting_revision: str
    revision: str
    row_counts: dict[str, int]
    decision_basis_sha256: str


class _DuplicateJsonKey(ValueError):
    pass


class _JsonNumber(str):
    pass


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKey
        result[key] = value
    return result


def _current_database(connection: Connection) -> str:
    return str(connection.execute(text("SELECT current_database()")).scalar_one())


def _require_database(connection: Connection, expected_database: str) -> str:
    actual = _current_database(connection)
    if actual != expected_database:
        raise SchemaAdoptionError(
            f"Connected database is {actual!r}; expected {expected_database!r}."
        )
    return actual


def _validate_version_table(connection: Connection) -> None:
    inspector = inspect(connection)
    if not inspector.has_table("alembic_version", schema="public"):
        raise SchemaAdoptionError("public.alembic_version is missing.")
    columns = inspector.get_columns("alembic_version", schema="public")
    primary_key = inspector.get_pk_constraint(
        "alembic_version", schema="public"
    )
    if (
        len(columns) != 1
        or columns[0]["name"] != "version_num"
        or not isinstance(columns[0]["type"], String)
        or columns[0]["type"].length != 32
        or columns[0]["nullable"]
        or columns[0]["default"] is not None
        or primary_key.get("constrained_columns") != ["version_num"]
        or inspector.get_indexes("alembic_version", schema="public")
        or inspector.get_unique_constraints("alembic_version", schema="public")
        or inspector.get_foreign_keys("alembic_version", schema="public")
        or inspector.get_check_constraints("alembic_version", schema="public")
    ):
        raise SchemaAdoptionError(
            "public.alembic_version does not match Alembic's expected single-column schema."
        )


def _current_revision(connection: Connection) -> str:
    _validate_version_table(connection)
    revisions = connection.execute(
        text("SELECT version_num FROM public.alembic_version")
    ).scalars().all()
    if len(revisions) != 1:
        raise SchemaAdoptionError(
            "Expected exactly one Alembic revision in public.alembic_version."
        )
    return str(revisions[0])


def _managed_schema_differences(connection: Connection) -> list[tuple[Any, ...]]:
    context = MigrationContext.configure(
        connection,
        opts={"compare_type": True, "compare_server_default": True},
    )
    return [
        difference
        for table_differences in compare_metadata(context, Base.metadata)
        for difference in table_differences
    ]


def _check_sequences(connection: Connection) -> dict[str, tuple[int, bool]]:
    preparer = connection.dialect.identifier_preparer
    expected: set[str] = set()
    sequence_states: dict[str, tuple[int, bool]] = {}

    for table_name in APPLICATION_TABLES:
        sequence = connection.execute(
            text("SELECT pg_get_serial_sequence(:table_name, 'id')"),
            {"table_name": f"public.{table_name}"},
        ).scalar_one_or_none()
        if not sequence:
            raise SchemaAdoptionError(
                f"Expected an owned integer primary-key sequence for {table_name}."
            )
        schema_name, sequence_name = str(sequence).split(".", 1)
        if not _SAFE_IDENTIFIER.fullmatch(schema_name) or not _SAFE_IDENTIFIER.fullmatch(
            sequence_name
        ):
            raise SchemaAdoptionError("An unexpected sequence identifier was found.")
        expected.add(f"{schema_name}.{sequence_name}")
        qualified = (
            f"{preparer.quote_schema(schema_name)}."
            f"{preparer.quote(sequence_name)}"
        )
        state = connection.execute(
            text(f"SELECT last_value, is_called FROM {qualified}")
        ).one()
        sequence_states[f"{schema_name}.{sequence_name}"] = (
            int(state.last_value),
            bool(state.is_called),
        )

    actual_rows = connection.execute(
        text(
            """
            SELECT n.nspname, c.relname
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind = 'S'
            """
        )
    ).all()
    actual = {f"{row.nspname}.{row.relname}" for row in actual_rows}
    if actual != expected:
        raise SchemaAdoptionError(
            "Public sequence inventory differs from the nine ORM primary-key sequences."
        )
    return sequence_states


def _validate_unmodeled_objects(connection: Connection) -> None:
    table_names = ["alembic_version", *APPLICATION_TABLES]
    triggers = connection.execute(
        text(
            """
            SELECT c.relname
            FROM pg_trigger t
            JOIN pg_class c ON c.oid = t.tgrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public'
              AND c.relname = ANY(:table_names)
              AND NOT t.tgisinternal
            """
        ),
        {"table_names": table_names},
    ).scalars().all()
    checks = connection.execute(
        text(
            """
            SELECT r.relname
            FROM pg_constraint c
            JOIN pg_class r ON r.oid = c.conrelid
            JOIN pg_namespace n ON n.oid = r.relnamespace
            WHERE n.nspname = 'public'
              AND r.relname = ANY(:table_names)
              AND c.contype = 'c'
            """
        ),
        {"table_names": table_names},
    ).scalars().all()
    dependent_indexes = connection.execute(
        text(
            """
            SELECT count(*)
            FROM pg_index i
            JOIN pg_attribute a
              ON a.attrelid = i.indrelid AND a.attname = 'decision_basis'
            WHERE i.indrelid = 'public.incidents'::regclass
              AND a.attnum = ANY(i.indkey)
            """
        )
    ).scalar_one()
    dependent_constraints = connection.execute(
        text(
            """
            SELECT count(*)
            FROM pg_constraint c
            JOIN pg_attribute a
              ON a.attrelid = c.conrelid AND a.attname = 'decision_basis'
            WHERE c.conrelid = 'public.incidents'::regclass
              AND c.contype <> 'n'
              AND a.attnum = ANY(c.conkey)
            """
        )
    ).scalar_one()
    dependent_views = connection.execute(
        text(
            """
            SELECT count(*)
            FROM pg_depend d
            JOIN pg_rewrite r ON r.oid = d.objid
            JOIN pg_attribute a
              ON a.attrelid = d.refobjid AND a.attnum = d.refobjsubid
            WHERE d.refobjid = 'public.incidents'::regclass
              AND a.attname = 'decision_basis'
            """
        )
    ).scalar_one()
    if triggers or checks or dependent_indexes or dependent_constraints or dependent_views:
        raise SchemaAdoptionError(
            "Unexpected triggers, check constraints, or decision_basis dependencies "
            "exist in the managed application schema."
        )


def _validate_managed_schema(
    connection: Connection,
    *,
    allow_legacy_decision_basis: bool,
) -> None:
    inspector = inspect(connection)
    actual_tables = set(inspector.get_table_names(schema="public")) - {
        "alembic_version"
    }
    expected_tables = set(APPLICATION_TABLES)
    if actual_tables != expected_tables:
        missing = sorted(expected_tables - actual_tables)
        unexpected = sorted(actual_tables - expected_tables)
        raise SchemaAdoptionError(
            f"Managed table inventory mismatch; missing={missing}, unexpected={unexpected}."
        )

    differences = _managed_schema_differences(connection)
    if allow_legacy_decision_basis:
        expected_difference = (
            len(differences) == 1
            and differences[0][0:4]
            == ("modify_type", None, "incidents", "decision_basis")
            and isinstance(differences[0][5], Text)
            and isinstance(differences[0][6], JSONB)
        )
        if not expected_difference:
            summaries = [
                ".".join(str(part) for part in diff[1:4] if part is not None)
                for diff in differences
            ]
            raise SchemaAdoptionError(
                "Legacy schema differs from the expected schema beyond "
                f"incidents.decision_basis TEXT: {summaries}."
            )
        basis = next(
            column
            for column in inspector.get_columns("incidents", schema="public")
            if column["name"] == "decision_basis"
        )
        if basis["nullable"] or basis["default"] is not None:
            raise SchemaAdoptionError(
                "Legacy incidents.decision_basis must be NOT NULL with no server default."
            )
    elif differences:
        summaries = [
            ".".join(str(part) for part in diff[1:4] if part is not None)
            for diff in differences
        ]
        raise SchemaAdoptionError(
            f"Managed schema does not match ORM metadata: {summaries}."
        )

    _validate_unmodeled_objects(connection)
    _check_sequences(connection)


def _row_counts(connection: Connection) -> dict[str, int]:
    preparer = connection.dialect.identifier_preparer
    counts: dict[str, int] = {}
    for table_name in APPLICATION_TABLES:
        quoted = preparer.quote(table_name)
        counts[table_name] = int(
            connection.execute(
                text(f"SELECT count(*) FROM public.{quoted}")
            ).scalar_one()
        )
    return counts


def _classify_decision_basis(connection: Connection) -> dict[str, int]:
    row = connection.execute(
        text(
            """
            WITH classified AS (
              SELECT decision_basis,
                CASE
                  WHEN decision_basis IS NULL THEN 'sql_null'
                  WHEN decision_basis = '' THEN 'empty'
                  WHEN NOT pg_input_is_valid(decision_basis, 'jsonb') THEN 'invalid_json'
                  ELSE jsonb_typeof(decision_basis::jsonb)
                END AS kind,
                CASE
                  WHEN decision_basis IS NOT NULL
                    AND decision_basis <> ''
                    AND pg_input_is_valid(decision_basis, 'jsonb')
                  THEN decision_basis::jsonb
                END AS payload
              FROM public.incidents
            )
            SELECT count(*) AS total,
              count(*) FILTER (WHERE kind = 'sql_null') AS sql_null,
              count(*) FILTER (WHERE kind = 'empty') AS empty_string,
              count(*) FILTER (WHERE kind = 'object') AS objects,
              count(*) FILTER (WHERE kind = 'array') AS arrays,
              count(*) FILTER (WHERE kind IN ('string', 'number', 'boolean')) AS scalars,
              count(*) FILTER (WHERE kind = 'null') AS json_null,
              count(*) FILTER (WHERE kind = 'invalid_json') AS invalid_json,
              count(*) FILTER (
                WHERE kind = 'object' AND (
                  (payload ? 'defense_score' AND jsonb_typeof(payload->'defense_score') <> 'number')
                  OR (payload ? 'risk_reduction' AND jsonb_typeof(payload->'risk_reduction') <> 'number')
                  OR (payload ? 'operational_cost' AND jsonb_typeof(payload->'operational_cost') <> 'number')
                  OR (payload ? 'service_disruption_cost' AND jsonb_typeof(payload->'service_disruption_cost') <> 'number')
                  OR (payload ? 'graph_attack_surface_reduction' AND jsonb_typeof(payload->'graph_attack_surface_reduction') <> 'number')
                  OR (payload ? 'graph_attack_path_reduction' AND jsonb_typeof(payload->'graph_attack_path_reduction') <> 'number')
                  OR (payload ? 'edges_removed' AND jsonb_typeof(payload->'edges_removed') <> 'number')
                  OR (payload ? 'affected_paths' AND jsonb_typeof(payload->'affected_paths') <> 'number')
                )
              ) AS semantically_incompatible
            FROM classified
            """
        )
    ).mappings().one()
    return {key: int(value) for key, value in row.items()}


def _reject_duplicate_object_keys(connection: Connection) -> None:
    rows = connection.execute(
        text("SELECT decision_basis FROM public.incidents ORDER BY id").execution_options(
            stream_results=True
        )
    )
    duplicate_rows = 0
    for (raw_value,) in rows:
        try:
            value = json.loads(
                raw_value,
                object_pairs_hook=_unique_object,
                parse_int=_JsonNumber,
                parse_float=_JsonNumber,
            )
        except _DuplicateJsonKey:
            duplicate_rows += 1
            continue
        if not isinstance(value, dict):
            raise SchemaAdoptionError(
                "A decision_basis value is not a JSON object."
            )
    if duplicate_rows:
        raise SchemaAdoptionError(
            f"{duplicate_rows} decision_basis row(s) contain duplicate JSON object keys; "
            "JSONB normalization would discard earlier duplicate values."
        )


def _decision_basis_fingerprint(connection: Connection) -> str:
    digest = hashlib.sha256()
    rows = connection.execute(
        text(
            """
            SELECT id, decision_basis::jsonb::text
            FROM public.incidents
            ORDER BY id
            """
        ).execution_options(stream_results=True)
    )
    for row_id, normalized_json in rows:
        digest.update(f"{row_id}\0{normalized_json}\n".encode("utf-8"))
    return digest.hexdigest()


def _validate_data(connection: Connection) -> tuple[dict[str, int], str]:
    classification = _classify_decision_basis(connection)
    invalid = {
        key: value
        for key, value in classification.items()
        if key not in {"total", "objects"} and value
    }
    if invalid or classification["objects"] != classification["total"]:
        raise SchemaAdoptionError(
            "decision_basis contains SQL NULL, invalid JSON, or a non-object JSON "
            f"value; aggregate counts={classification}."
        )
    _reject_duplicate_object_keys(connection)
    return classification, _decision_basis_fingerprint(connection)


def _write_head_revision(connection: Connection) -> None:
    result = connection.execute(
        text(
            """
            UPDATE public.alembic_version
            SET version_num = :head
            WHERE version_num = :legacy
            """
        ),
        {"head": ADOPTED_REVISION, "legacy": LEGACY_REVISION},
    )
    if result.rowcount != 1:
        raise SchemaAdoptionError(
            "Alembic revision changed unexpectedly; refusing to establish the head."
        )


def _lock_managed_tables(connection: Connection) -> None:
    preparer = connection.dialect.identifier_preparer
    names = ("alembic_version",) + APPLICATION_TABLES
    qualified = ", ".join(
        f"public.{preparer.quote(name)}" for name in names
    )
    connection.execute(
        text(f"LOCK TABLE {qualified} IN ACCESS EXCLUSIVE MODE")
    )


def _adopt_in_transaction(
    connection: Connection,
    expected_database: str,
) -> AdoptionResult:
    if not connection.in_transaction():
        raise SchemaAdoptionError(
            "Legacy adoption requires an active transaction."
        )
    database = _require_database(connection, expected_database)
    starting_revision = _current_revision(connection)
    if starting_revision == ADOPTED_REVISION:
        _validate_managed_schema(
            connection, allow_legacy_decision_basis=False
        )
        raise SchemaAdoptionError(
            "The database is already at the adopted revision."
        )
    if starting_revision != LEGACY_REVISION:
        raise SchemaAdoptionError(
            f"Expected starting revision {LEGACY_REVISION}; found {starting_revision}."
        )

    _validate_managed_schema(
        connection, allow_legacy_decision_basis=True
    )
    _lock_managed_tables(connection)
    if _current_revision(connection) != LEGACY_REVISION:
        raise SchemaAdoptionError(
            "Alembic revision changed while the adoption lock was acquired."
        )
    _validate_managed_schema(
        connection, allow_legacy_decision_basis=True
    )

    before_counts = _row_counts(connection)
    _, before_fingerprint = _validate_data(connection)
    before_sequences = _check_sequences(connection)

    connection.exec_driver_sql(
        "ALTER TABLE public.incidents "
        "ALTER COLUMN decision_basis TYPE JSONB "
        "USING decision_basis::jsonb"
    )

    _validate_managed_schema(
        connection, allow_legacy_decision_basis=False
    )
    after_counts = _row_counts(connection)
    if before_counts != after_counts:
        raise SchemaAdoptionError(
            "Application table row counts changed during schema conversion."
        )
    after_fingerprint = _decision_basis_fingerprint(connection)
    if before_fingerprint != after_fingerprint:
        raise SchemaAdoptionError(
            "decision_basis JSONB-normalized values changed during conversion."
        )
    after_sequences = _check_sequences(connection)
    if before_sequences != after_sequences:
        raise SchemaAdoptionError(
            "Application primary-key sequence state changed during conversion."
        )

    _write_head_revision(connection)
    if _current_revision(connection) != ADOPTED_REVISION:
        raise SchemaAdoptionError(
            "Alembic head revision could not be verified in the migration transaction."
        )
    return AdoptionResult(
        database=database,
        starting_revision=starting_revision,
        revision=ADOPTED_REVISION,
        row_counts=after_counts,
        decision_basis_sha256=after_fingerprint,
    )


def adopt_legacy_schema(
    engine: Engine,
    *,
    expected_database: str,
) -> AdoptionResult:
    """Adopt the exact c9023999874c legacy schema in one PostgreSQL transaction."""
    with engine.begin() as connection:
        result = _adopt_in_transaction(connection, expected_database)

    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")
            _require_database(connection, expected_database)
            if _current_revision(connection) != ADOPTED_REVISION:
                raise SchemaAdoptionError(
                    "Committed Alembic revision does not match the adoption head."
                )
            _validate_managed_schema(
                connection, allow_legacy_decision_basis=False
            )
        finally:
            transaction.rollback()
    return result


def _target_configuration(target: str, confirm_application: bool) -> tuple[URL, str]:
    app_url = make_url(get_database_url())
    if app_url.get_backend_name() != "postgresql":
        raise SchemaAdoptionError("DATABASE_URL must use PostgreSQL.")
    if app_url.database != APPLICATION_DATABASE:
        raise SchemaAdoptionError(
            f"DATABASE_URL must target {APPLICATION_DATABASE!r}."
        )
    if target == "application":
        if not confirm_application:
            raise SchemaAdoptionError(
                "Application adoption requires --confirm-application-database-adoption."
            )
        return app_url, APPLICATION_DATABASE
    return app_url.set(database=STAGING_DATABASE), STAGING_DATABASE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely adopt the ThreatMind legacy PostgreSQL schema."
    )
    parser.add_argument(
        "--target",
        choices=("staging", "application"),
        required=True,
    )
    parser.add_argument(
        "--confirm-application-database-adoption",
        action="store_true",
    )
    args = parser.parse_args(argv)
    try:
        url, expected_database = _target_configuration(
            args.target, args.confirm_application_database_adoption
        )
        engine = create_engine(url, pool_pre_ping=True)
        try:
            result = adopt_legacy_schema(
                engine, expected_database=expected_database
            )
        finally:
            engine.dispose()
    except SchemaAdoptionError as exc:
        print(f"Schema adoption refused: {exc}", file=sys.stderr)
        return 1

    print(
        f"Adoption complete: database={result.database}, "
        f"revision={result.revision}, rows={result.row_counts}, "
        f"decision_basis_sha256={result.decision_basis_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
