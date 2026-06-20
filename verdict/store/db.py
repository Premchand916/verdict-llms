"""Database connection and initialization."""
from __future__ import annotations

import os
from pathlib import Path

from sqlmodel import Session, SQLModel, create_engine

_DEFAULT_DB = Path.home() / ".verdict" / "verdict.db"
_engine = None


def _get_engine(db_url: str | None = None):
    global _engine
    if _engine is None or db_url:
        url = db_url or os.getenv("VERDICT_DB_URL") or f"sqlite:///{_DEFAULT_DB}"
        _DEFAULT_DB.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(url, echo=False, connect_args={"check_same_thread": False})
    return _engine


def init_db(db_url: str | None = None) -> None:
    """Create all tables."""
    engine = _get_engine(db_url)
    SQLModel.metadata.create_all(engine)


def get_db(db_url: str | None = None) -> Session:
    """Return a new Session (caller must close)."""
    return Session(_get_engine(db_url))
