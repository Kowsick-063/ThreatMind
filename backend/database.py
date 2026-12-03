import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class DatabaseConfigurationError(ValueError):
    """Raised when a database-dependent operation lacks configuration."""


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
        