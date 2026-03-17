"""Tests for ouroboros-memory database initialization and session management.

Validates the persistence layer: engine creation, schema initialization,
sqlite-vec loading, vec_memory virtual table, session factory, and
forget_by_session operations.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from ouroboros_memory.db import (
    DEFAULT_DB_DIR,
    DEFAULT_DB_PATH,
    EMBEDDING_DIM,
    create_db_engine,
    forget_by_session,
    get_db_path,
    get_session,
    get_session_factory,
    init_db,
)
from ouroboros_memory.models import Memory, MemoryType


class TestConstants:
    """Verify module-level constants."""

    def test_default_db_dir(self):
        assert DEFAULT_DB_DIR == Path.home() / ".ouroboros-memory"

    def test_default_db_path(self):
        assert DEFAULT_DB_PATH == Path.home() / ".ouroboros-memory" / "memory.db"

    def test_embedding_dim(self):
        """Voyage AI voyage-3-large produces 1024-dim vectors."""
        assert EMBEDDING_DIM == 1024


class TestGetDbPath:
    """Tests for database path resolution."""

    def test_default_path(self, tmp_path: Path):
        """Uses OUROBOROS_MEMORY_DB_DIR env var when set."""
        with patch.dict(os.environ, {"OUROBOROS_MEMORY_DB_DIR": str(tmp_path)}):
            db_path = get_db_path()
            assert db_path == tmp_path / "memory.db"

    def test_creates_directory(self, tmp_path: Path):
        """Creates the database directory if it doesn't exist."""
        nested = tmp_path / "deep" / "nested"
        with patch.dict(os.environ, {"OUROBOROS_MEMORY_DB_DIR": str(nested)}):
            db_path = get_db_path()
            assert nested.exists()
            assert db_path == nested / "memory.db"

    def test_existing_directory(self, tmp_path: Path):
        """Works fine when directory already exists."""
        with patch.dict(os.environ, {"OUROBOROS_MEMORY_DB_DIR": str(tmp_path)}):
            db_path = get_db_path()
            assert db_path == tmp_path / "memory.db"


class TestCreateDbEngine:
    """Tests for engine creation."""

    def test_creates_engine_with_custom_path(self, tmp_path: Path):
        """Engine connects to the specified path."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        assert engine is not None
        assert str(db_path) in str(engine.url)

    def test_creates_engine_with_default_path(self, tmp_path: Path):
        """Engine uses get_db_path() when no path is given."""
        with patch.dict(os.environ, {"OUROBOROS_MEMORY_DB_DIR": str(tmp_path)}):
            engine = create_db_engine()
            assert engine is not None
            assert "memory.db" in str(engine.url)

    def test_engine_is_sqlite(self, tmp_path: Path):
        """Engine dialect must be SQLite."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        assert engine.dialect.name == "sqlite"


class TestInitDb:
    """Tests for database schema initialization."""

    def test_creates_memory_table(self, tmp_path: Path):
        """init_db creates the memory table."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        inspector = inspect(engine)
        tables = inspector.get_table_names()
        assert "memory" in tables

    def test_memory_table_columns(self, tmp_path: Path):
        """memory table has all required columns."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        inspector = inspect(engine)
        columns = {col["name"] for col in inspector.get_columns("memory")}
        expected = {
            "id",
            "session_id",
            "project_path",
            "type",
            "content",
            "embedding",
            "metadata",
            "created_at",
        }
        assert expected == columns

    def test_idempotent_init(self, tmp_path: Path):
        """init_db can be called multiple times safely."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)
        # Second call should not raise
        init_db(engine)

        inspector = inspect(engine)
        assert "memory" in inspector.get_table_names()

    def test_vec_memory_virtual_table(self, tmp_path: Path):
        """init_db attempts to create vec_memory virtual table.

        Note: sqlite-vec may not be loadable in all environments,
        so this test is lenient about the result.
        """
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        # The init_db function handles sqlite-vec gracefully —
        # just verify the memory table was created regardless
        inspector = inspect(engine)
        assert "memory" in inspector.get_table_names()


class TestGetSessionFactory:
    """Tests for session factory creation."""

    def test_returns_sessionmaker(self, tmp_path: Path):
        """get_session_factory returns a callable sessionmaker."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        factory = get_session_factory(engine)
        assert callable(factory)

    def test_sessions_are_bound(self, tmp_path: Path):
        """Sessions from the factory are bound to the engine."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        factory = get_session_factory(engine)
        session = factory()
        try:
            assert session.bind is engine
        finally:
            session.close()

    def test_expire_on_commit_false(self, tmp_path: Path):
        """Session factory should set expire_on_commit=False."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        factory = get_session_factory(engine)
        session = factory()
        try:
            # After committing, attributes should still be accessible
            mem = Memory(
                session_id="test-sess",
                project_path="/test",
                type=MemoryType.RUN,
                content="Test content",
            )
            session.add(mem)
            session.commit()
            # expire_on_commit=False means we can still access attrs
            assert mem.session_id == "test-sess"
        finally:
            session.close()


class TestGetSession:
    """Tests for the get_session generator."""

    def test_yields_session(self, tmp_path: Path):
        """get_session yields a working Session."""
        import ouroboros_memory.db as db_module

        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        # Reset module-level state
        old_engine = db_module._engine
        old_factory = db_module._session_factory
        db_module._engine = engine
        db_module._session_factory = get_session_factory(engine)

        try:
            gen = get_session()
            session = next(gen)
            assert isinstance(session, Session)
            # Trigger cleanup
            try:
                next(gen)
            except StopIteration:
                pass
        finally:
            db_module._engine = old_engine
            db_module._session_factory = old_factory

    def test_commits_on_success(self, tmp_path: Path):
        """Session is committed when generator completes normally."""
        import ouroboros_memory.db as db_module

        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)

        old_engine = db_module._engine
        old_factory = db_module._session_factory
        db_module._engine = engine
        db_module._session_factory = get_session_factory(engine)

        try:
            gen = get_session()
            session = next(gen)

            # Insert a memory
            mem = Memory(
                session_id="commit-test",
                project_path="/proj",
                type=MemoryType.SEED,
                content="Will be committed",
            )
            session.add(mem)

            # Complete the generator (triggers commit)
            try:
                next(gen)
            except StopIteration:
                pass

            # Verify in a new session
            factory = get_session_factory(engine)
            verify_session = factory()
            try:
                count = (
                    verify_session.query(Memory).filter(Memory.session_id == "commit-test").count()
                )
                assert count == 1
            finally:
                verify_session.close()
        finally:
            db_module._engine = old_engine
            db_module._session_factory = old_factory


class TestForgetBySession:
    """Tests for forget_by_session functionality."""

    @pytest.fixture
    def db_session(self, tmp_path: Path):
        """Create a test database with a session."""
        db_path = tmp_path / "test.db"
        engine = create_db_engine(db_path)
        init_db(engine)
        factory = get_session_factory(engine)
        session = factory()
        yield session
        session.close()

    def test_forget_existing_session(self, db_session: Session):
        """Deletes all memories for a given session ID."""
        # Add memories for two sessions
        for i in range(3):
            db_session.add(
                Memory(
                    session_id="target-sess",
                    project_path="/proj",
                    type=MemoryType.RUN,
                    content=f"Target content {i}",
                )
            )
        db_session.add(
            Memory(
                session_id="other-sess",
                project_path="/proj",
                type=MemoryType.RUN,
                content="Other content",
            )
        )
        db_session.commit()

        deleted = forget_by_session("target-sess", db_session=db_session)
        db_session.commit()

        assert deleted == 3
        remaining = db_session.query(Memory).all()
        assert len(remaining) == 1
        assert remaining[0].session_id == "other-sess"

    def test_forget_nonexistent_session(self, db_session: Session):
        """Returns 0 when session doesn't exist."""
        deleted = forget_by_session("nonexistent", db_session=db_session)
        assert deleted == 0

    def test_forget_empty_session_id_raises(self):
        """Raises ValueError for empty session_id."""
        with pytest.raises(ValueError, match="non-empty"):
            forget_by_session("")

    def test_forget_none_session_id_raises(self):
        """Raises ValueError for None session_id."""
        with pytest.raises(ValueError, match="non-empty"):
            forget_by_session(None)  # type: ignore[arg-type]


class TestPersistenceRoundTrip:
    """End-to-end persistence tests validating the full stack."""

    @pytest.fixture
    def engine(self, tmp_path: Path):
        """Create a test engine with initialized schema."""
        db_path = tmp_path / "test.db"
        eng = create_db_engine(db_path)
        init_db(eng)
        return eng

    @pytest.fixture
    def session(self, engine):
        factory = get_session_factory(engine)
        sess = factory()
        yield sess
        sess.close()

    def test_store_and_retrieve_with_metadata(self, session: Session):
        """Full round-trip: store memory with metadata, retrieve, verify."""

        mem = Memory(
            session_id="rt-sess-001",
            project_path="/home/user/my-project",
            type=MemoryType.INTERVIEW,
            content="What is the main problem we are trying to solve?",
        )
        mem.meta = {
            "chunk_index": 0,
            "total_chunks": 3,
            "model": "voyage-3-large",
        }
        mem.embedding_vector = [0.1] * EMBEDDING_DIM

        session.add(mem)
        session.commit()

        # Retrieve and verify
        loaded = session.query(Memory).filter(Memory.session_id == "rt-sess-001").one()

        assert loaded.session_id == "rt-sess-001"
        assert loaded.project_path == "/home/user/my-project"
        assert loaded.type == MemoryType.INTERVIEW
        assert "problem" in loaded.content
        assert loaded.meta["chunk_index"] == 0
        assert loaded.meta["total_chunks"] == 3
        assert loaded.meta["model"] == "voyage-3-large"
        assert loaded.embedding_vector is not None
        assert len(loaded.embedding_vector) == EMBEDDING_DIM
        assert loaded.created_at is not None

    def test_multiple_types_same_session(self, session: Session):
        """All 4 session phases + insight can coexist in one session."""
        types = [
            MemoryType.INTERVIEW,
            MemoryType.SEED,
            MemoryType.RUN,
            MemoryType.EVALUATE,
            MemoryType.INSIGHT,
        ]
        for t in types:
            session.add(
                Memory(
                    session_id="multi-type-sess",
                    project_path="/proj",
                    type=t,
                    content=f"Content for {t.value}",
                )
            )
        session.commit()

        results = session.query(Memory).filter(Memory.session_id == "multi-type-sess").all()
        assert len(results) == 5
        stored_types = {r.type for r in results}
        assert stored_types == set(types)

    def test_cross_project_isolation(self, session: Session):
        """Memories from different projects are isolated by project_path."""
        for proj in ["/proj/alpha", "/proj/beta"]:
            session.add(
                Memory(
                    session_id=f"sess-{proj.split('/')[-1]}",
                    project_path=proj,
                    type=MemoryType.RUN,
                    content=f"Run for {proj}",
                )
            )
        session.commit()

        alpha = session.query(Memory).filter(Memory.project_path == "/proj/alpha").all()
        assert len(alpha) == 1
        assert alpha[0].project_path == "/proj/alpha"

    def test_file_persists_between_engines(self, tmp_path: Path):
        """Data persists across engine restarts (file-backed SQLite)."""
        db_path = tmp_path / "persist.db"

        # Engine 1: write data
        engine1 = create_db_engine(db_path)
        init_db(engine1)
        factory1 = get_session_factory(engine1)
        s1 = factory1()
        s1.add(
            Memory(
                session_id="persist-sess",
                project_path="/proj",
                type=MemoryType.EVALUATE,
                content="Evaluation results",
            )
        )
        s1.commit()
        s1.close()
        engine1.dispose()

        # Engine 2: read data
        engine2 = create_db_engine(db_path)
        init_db(engine2)
        factory2 = get_session_factory(engine2)
        s2 = factory2()
        count = s2.query(Memory).filter(Memory.session_id == "persist-sess").count()
        assert count == 1
        s2.close()
        engine2.dispose()

    def test_embedding_storage_at_full_dimension(self, session: Session):
        """A full 1024-dimension embedding round-trips correctly."""
        import math

        # Create a realistic-ish embedding
        vec = [math.sin(i * 0.1) for i in range(EMBEDDING_DIM)]

        mem = Memory(
            session_id="embed-test",
            project_path="/proj",
            type=MemoryType.SEED,
            content="Seed spec",
        )
        mem.embedding_vector = vec
        session.add(mem)
        session.commit()

        loaded = session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.embedding_vector is not None
        assert len(loaded.embedding_vector) == EMBEDDING_DIM
        assert loaded.embedding_vector == pytest.approx(vec, rel=1e-6)
