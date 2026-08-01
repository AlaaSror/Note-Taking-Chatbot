"""Database engine / session configuration.

SQLite storage: a single file (``data/notes.db``) holds all notes. SQLAlchemy
manages the connection pool and issues SQL under the hood, so the rest of the
application only ever talks to plain Python objects (``Note`` instances) and
never writes raw SQL.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base

# Resolve the database path relative to the project root so the app works
# regardless of the current working directory it is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = os.environ.get("NOTE_AGENT_DB_PATH", str(DATA_DIR / "notes.db"))
DATABASE_URL = f"sqlite:///{DB_PATH}"

# ``check_same_thread=False`` is required because Streamlit may reuse the
# session across callback invocations on the same underlying connection.
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def init_db() -> None:
    """Create all tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session() -> Iterator[Session]:
    """Provide a transactional scope around a series of operations.

    Usage:
        with get_session() as session:
            ...
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
