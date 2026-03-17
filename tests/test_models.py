"""Tests for ouroboros-memory database models.

Validates the single memory table with type field discrimination
for interview, seed, run, evaluate, and insight types.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType


@pytest.fixture
def engine():
    """Create an in-memory SQLite engine for testing."""
    eng = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def session(engine):
    """Create a test database session."""
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    sess = factory()
    yield sess
    sess.close()


class TestMemoryType:
    """Tests for the MemoryType enum."""

    def test_all_types_present(self):
        """All five memory types must exist."""
        assert set(MemoryType) == {
            MemoryType.INTERVIEW,
            MemoryType.SEED,
            MemoryType.RUN,
            MemoryType.EVALUATE,
            MemoryType.INSIGHT,
        }

    def test_type_values(self):
        """Type values must be lowercase strings matching the spec."""
        assert MemoryType.INTERVIEW.value == "interview"
        assert MemoryType.SEED.value == "seed"
        assert MemoryType.RUN.value == "run"
        assert MemoryType.EVALUATE.value == "evaluate"
        assert MemoryType.INSIGHT.value == "insight"

    def test_type_is_str_enum(self):
        """MemoryType should be usable as a string."""
        assert isinstance(MemoryType.INTERVIEW, str)
        assert MemoryType.INTERVIEW == "interview"


class TestMemoryTable:
    """Tests for the Memory table schema."""

    def test_table_exists(self, engine):
        """The memory table should be created."""
        inspector = inspect(engine)
        assert "memory" in inspector.get_table_names()

    def test_single_table(self, engine):
        """There should be exactly one user table (single table pattern)."""
        inspector = inspect(engine)
        tables = [t for t in inspector.get_table_names() if not t.startswith("sqlite_")]
        assert tables == ["memory"]

    def test_columns(self, engine):
        """All required columns must be present."""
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

    def test_indexes(self, engine):
        """Required indexes must exist."""
        inspector = inspect(engine)
        indexes = {idx["name"] for idx in inspector.get_indexes("memory")}
        # Composite indexes
        assert "ix_memory_project_type" in indexes
        assert "ix_memory_session_type" in indexes
        # Single-column indexes
        assert "ix_memory_session_id" in indexes
        assert "ix_memory_project_path" in indexes
        assert "ix_memory_type" in indexes


class TestMemoryModel:
    """Tests for Memory model CRUD operations."""

    def test_create_memory_with_defaults(self, session: Session):
        """Creating a memory should auto-generate id and created_at."""
        mem = Memory(
            session_id="sess-001",
            project_path="/home/user/project",
            type=MemoryType.INTERVIEW,
            content="What problem are we solving?",
        )
        session.add(mem)
        session.flush()

        assert mem.id is not None
        # Validate UUID format
        uuid.UUID(mem.id)
        assert mem.created_at is not None

    def test_create_all_types(self, session: Session):
        """All five memory types can be stored in the same table."""
        types_data = [
            (MemoryType.INTERVIEW, "Interview content"),
            (MemoryType.SEED, "Seed specification"),
            (MemoryType.RUN, "Run execution log"),
            (MemoryType.EVALUATE, "Evaluation results"),
            (MemoryType.INSIGHT, "Friction pattern detected"),
        ]

        for mem_type, content in types_data:
            mem = Memory(
                session_id="sess-002",
                project_path="/home/user/project",
                type=mem_type,
                content=content,
            )
            session.add(mem)

        session.flush()

        # All five should be in the same table
        count = session.query(Memory).count()
        assert count == 5

    def test_filter_by_type(self, session: Session):
        """Filtering by type discriminator works correctly."""
        for mem_type in MemoryType:
            session.add(
                Memory(
                    session_id="sess-003",
                    project_path="/proj",
                    type=mem_type,
                    content=f"Content for {mem_type.value}",
                )
            )
        session.flush()

        interviews = session.query(Memory).filter(Memory.type == MemoryType.INTERVIEW).all()
        assert len(interviews) == 1
        assert interviews[0].content == "Content for interview"

        insights = session.query(Memory).filter(Memory.type == MemoryType.INSIGHT).all()
        assert len(insights) == 1
        assert insights[0].content == "Content for insight"

    def test_filter_by_project_and_type(self, session: Session):
        """Hybrid filter by project_path and type works (mirrors recall_context query)."""
        # Two projects, each with different types
        for proj in ["/proj/a", "/proj/b"]:
            for mem_type in [MemoryType.INTERVIEW, MemoryType.SEED]:
                session.add(
                    Memory(
                        session_id="sess-004",
                        project_path=proj,
                        type=mem_type,
                        content=f"{proj} {mem_type.value}",
                    )
                )
        session.flush()

        results = (
            session.query(Memory)
            .filter(Memory.project_path == "/proj/a", Memory.type == MemoryType.SEED)
            .all()
        )
        assert len(results) == 1
        assert results[0].content == "/proj/a seed"

    def test_embedding_vector_property(self, session: Session):
        """Embedding vector serialization/deserialization works."""
        vec = [0.1, 0.2, 0.3, 0.4, 0.5]
        mem = Memory(
            session_id="sess-005",
            project_path="/proj",
            type=MemoryType.RUN,
            content="Run output",
        )
        mem.embedding_vector = vec
        session.add(mem)
        session.flush()

        loaded = session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.embedding_vector == pytest.approx(vec)

    def test_embedding_vector_none(self):
        """Embedding can be None (not yet computed)."""
        mem = Memory(
            session_id="sess-006",
            project_path="/proj",
            type=MemoryType.EVALUATE,
            content="Eval content",
        )
        assert mem.embedding_vector is None

    def test_metadata_property(self, session: Session):
        """Metadata JSON serialization/deserialization works."""
        meta = {"model": "voyage-4", "chunk_index": 0, "total_chunks": 3}
        mem = Memory(
            session_id="sess-007",
            project_path="/proj",
            type=MemoryType.INSIGHT,
            content="Friction pattern",
        )
        mem.meta = meta
        session.add(mem)
        session.flush()

        loaded = session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.meta == meta

    def test_metadata_defaults_empty(self):
        """Metadata defaults to empty dict when not set."""
        mem = Memory(
            session_id="sess-008",
            project_path="/proj",
            type=MemoryType.SEED,
            content="Seed content",
        )
        assert mem.meta == {}

    def test_repr(self):
        """String representation includes key fields."""
        mem = Memory(
            id="test-uuid",
            session_id="sess-009",
            project_path="/proj",
            type=MemoryType.INTERVIEW,
            content="test",
        )
        r = repr(mem)
        assert "test-uuid" in r
        assert "interview" in r
        assert "sess-009" in r

    def test_session_id_filter(self, session: Session):
        """Can retrieve all memories for a given session across types."""
        target_session = "sess-010"
        other_session = "sess-011"

        for mem_type in MemoryType:
            session.add(
                Memory(
                    session_id=target_session,
                    project_path="/proj",
                    type=mem_type,
                    content=f"target {mem_type.value}",
                )
            )
            session.add(
                Memory(
                    session_id=other_session,
                    project_path="/proj",
                    type=mem_type,
                    content=f"other {mem_type.value}",
                )
            )
        session.flush()

        results = session.query(Memory).filter(Memory.session_id == target_session).all()
        assert len(results) == 5
        assert all(r.session_id == target_session for r in results)

    def test_delete_by_session(self, session: Session):
        """Can delete all memories for a session (forget tool support)."""
        session.add(
            Memory(
                session_id="sess-del",
                project_path="/proj",
                type=MemoryType.RUN,
                content="to delete",
            )
        )
        session.add(
            Memory(
                session_id="sess-keep",
                project_path="/proj",
                type=MemoryType.RUN,
                content="to keep",
            )
        )
        session.flush()

        session.query(Memory).filter(Memory.session_id == "sess-del").delete()
        session.flush()

        remaining = session.query(Memory).all()
        assert len(remaining) == 1
        assert remaining[0].session_id == "sess-keep"

    def test_delete_by_project(self, session: Session):
        """Can wipe all memories for a project (forget tool support)."""
        session.add(
            Memory(
                session_id="sess-x",
                project_path="/proj/delete-me",
                type=MemoryType.SEED,
                content="bye",
            )
        )
        session.add(
            Memory(
                session_id="sess-y",
                project_path="/proj/keep-me",
                type=MemoryType.SEED,
                content="stay",
            )
        )
        session.flush()

        session.query(Memory).filter(Memory.project_path == "/proj/delete-me").delete()
        session.flush()

        remaining = session.query(Memory).all()
        assert len(remaining) == 1
        assert remaining[0].project_path == "/proj/keep-me"
