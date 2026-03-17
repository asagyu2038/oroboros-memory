"""Database initialization and session management for ouroboros-memory.

Handles SQLite database setup at ~/.ouroboros-memory/memory.db,
sqlite-vec extension loading, and virtual table creation for
vector similarity search.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base

logger = logging.getLogger(__name__)

# Default database location
DEFAULT_DB_DIR = Path.home() / ".ouroboros-memory"
DEFAULT_DB_PATH = DEFAULT_DB_DIR / "memory.db"

# Voyage AI voyage-4 embedding dimension
EMBEDDING_DIM = 1024


def get_db_path() -> Path:
    """Get the database path, creating the directory if needed."""
    db_dir = Path(os.environ.get("OUROBOROS_MEMORY_DB_DIR", str(DEFAULT_DB_DIR)))
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir / "memory.db"


def _load_sqlite_vec(dbapi_conn: object, _connection_record: object) -> None:
    """Load the sqlite-vec extension on each new SQLite connection.

    sqlite-vec provides vector similarity search capabilities.
    If the extension is not available, log a warning but continue
    (embedding storage still works, just not similarity search).
    """
    try:
        import sqlite_vec  # type: ignore[import-untyped]

        dbapi_conn.enable_load_extension(True)  # type: ignore[attr-defined]
        sqlite_vec.load(dbapi_conn)
        dbapi_conn.enable_load_extension(False)  # type: ignore[attr-defined]
        logger.debug("sqlite-vec extension loaded successfully")
    except (ImportError, Exception) as exc:
        logger.warning(
            "sqlite-vec extension not available: %s. Vector similarity search will be disabled.",
            exc,
        )


def create_db_engine(db_path: Path | None = None) -> Engine:
    """Create a SQLAlchemy engine for the memory database.

    Args:
        db_path: Optional path to the SQLite database file.
                 Defaults to ~/.ouroboros-memory/memory.db.

    Returns:
        Configured SQLAlchemy Engine with sqlite-vec support.
    """
    if db_path is None:
        db_path = get_db_path()

    engine = create_engine(
        f"sqlite:///{db_path}",
        echo=False,
    )

    # Register sqlite-vec extension loader for every new connection
    event.listen(engine, "connect", _load_sqlite_vec)

    return engine


def init_db(engine: Engine) -> None:
    """Initialize the database schema and sqlite-vec virtual table.

    Creates all tables defined in the models and sets up the
    vec_memory virtual table for vector similarity search.

    Args:
        engine: SQLAlchemy Engine to initialize.
    """
    # Create all SQLAlchemy-managed tables
    Base.metadata.create_all(engine)

    # Create the sqlite-vec virtual table for similarity search
    with engine.connect() as conn:
        try:
            conn.execute(
                text(
                    f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS vec_memory
                    USING vec0(
                        memory_id TEXT PRIMARY KEY,
                        embedding float[{EMBEDDING_DIM}]
                    )
                    """
                )
            )
            conn.commit()
            logger.info("vec_memory virtual table created/verified")
        except Exception as exc:
            logger.warning(
                "Could not create vec_memory virtual table: %s. Vector search will be unavailable.",
                exc,
            )
            conn.rollback()


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to the given engine.

    Args:
        engine: SQLAlchemy Engine to bind sessions to.

    Returns:
        A sessionmaker that produces Session instances.
    """
    return sessionmaker(bind=engine, expire_on_commit=False)


# Module-level convenience: lazily initialized engine and session factory
_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Get or create the module-level database engine."""
    global _engine
    if _engine is None:
        _engine = create_db_engine()
        init_db(_engine)
    return _engine


def get_session() -> Generator[Session, None, None]:
    """Yield a database session, ensuring proper cleanup.

    Usage:
        with next(get_session()) as session:
            ...
    """
    global _session_factory
    if _session_factory is None:
        _session_factory = get_session_factory(get_engine())

    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def forget_by_session(session_id: str, db_session: Session | None = None) -> int:
    """Delete all memories matching a given session ID.

    Removes matching rows from both the memory table and the vec_memory
    virtual table (if it exists) to keep them in sync.

    Args:
        session_id: The Ouroboros session ID whose memories should be deleted.
        db_session: Optional SQLAlchemy session to use. If None, a new
                    session is created from the module-level engine.

    Returns:
        The number of memory rows deleted.

    Raises:
        ValueError: If session_id is empty or None.
    """
    if not session_id:
        raise ValueError("session_id must be a non-empty string")

    from ouroboros_memory.models import Memory

    def _do_forget(sess: Session) -> int:
        # First, collect IDs of memories to delete (needed for vec_memory cleanup)
        memory_ids = [
            row[0] for row in sess.query(Memory.id).filter(Memory.session_id == session_id).all()
        ]

        if not memory_ids:
            logger.info("No memories found for session_id=%r", session_id)
            return 0

        # Delete from vec_memory virtual table (best-effort; may not exist)
        for mem_id in memory_ids:
            try:
                sess.execute(
                    text("DELETE FROM vec_memory WHERE memory_id = :mid"),
                    {"mid": mem_id},
                )
            except Exception as exc:
                logger.debug("Could not delete vec_memory entry for %s: %s", mem_id, exc)

        # Delete from the main memory table
        deleted = (
            sess.query(Memory)
            .filter(Memory.session_id == session_id)
            .delete(synchronize_session="fetch")
        )

        logger.info("Deleted %d memories for session_id=%r", deleted, session_id)
        return deleted

    if db_session is not None:
        return _do_forget(db_session)

    # Use module-level session management
    gen = get_session()
    sess = next(gen)
    try:
        result = _do_forget(sess)
        # Trigger commit via generator protocol
        try:
            next(gen)
        except StopIteration:
            pass
        return result
    except Exception:
        # Trigger rollback via generator protocol
        try:
            gen.throw(Exception("rollback"))
        except (StopIteration, Exception):
            pass
        raise
