import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, declarative_base, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class DatabaseConfigurationError(ValueError):
    """Raised when a database-dependent operation lacks configuration."""


def validate_test_database_url(
    test_database_url: str,
    application_database_url: str | None = None,
) -> URL:
    """Validate a dedicated PostgreSQL test database without connecting to it."""
    try:
        test_url = make_url(test_database_url)
    except (ArgumentError, TypeError, ValueError) as exc:
        raise DatabaseConfigurationError(
            "TEST_DATABASE_URL is not a valid SQLAlchemy database URL."
        ) from exc

    if test_url.get_backend_name() != "postgresql":
        raise DatabaseConfigurationError(
            "TEST_DATABASE_URL must use PostgreSQL; SQLite fallback is not allowed."
        )
    if not test_url.database or not test_url.database.lower().endswith("_test"):
        raise DatabaseConfigurationError(
            "TEST_DATABASE_URL must target a dedicated database ending in '_test'."
        )

    if application_database_url:
        try:
            application_url = make_url(application_database_url)
        except (ArgumentError, TypeError, ValueError) as exc:
            raise DatabaseConfigurationError(
                "DATABASE_URL is not a valid SQLAlchemy database URL."
            ) from exc
        if (
            application_url.get_backend_name() == "postgresql"
            and application_url.database == test_url.database
        ):
            raise DatabaseConfigurationError(
                "TEST_DATABASE_URL must not target the application database."
            )

    return test_url


def get_database_url() -> str:
    """Return the configured application database URL or explain how to set it."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise DatabaseConfigurationError(
            "DATABASE_URL is required for database-dependent operations. "
            f"Set it in {PROJECT_ROOT / '.env'} or in the process environment."
        )
    return database_url


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create the application engine only when database access is requested."""
    return create_engine(get_database_url(), pool_pre_ping=True)


def SessionLocal() -> Session:
    """Create a database session without initializing the engine at import time."""
    return sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=get_engine(),
    )()


Base = declarative_base()


def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
        