"""Tests for ouroboros-memory operations (forget_all, etc.)."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.operations import forget_all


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


def _add_memory(
    session: Session,
    project_path: str,
    session_id: str = "sess-001",
    mem_type: MemoryType = MemoryType.RUN,
    content: str = "test content",
) -> Memory:
    """Helper to add a memory record."""
    mem = Memory(
        session_id=session_id,
        project_path=project_path,
        type=mem_type,
        content=content,
    )
    session.add(mem)
    session.flush()
    return mem


class TestForgetAll:
    """Tests for the forget_all operation."""

    def test_forget_all_deletes_all_for_project(self, session: Session):
        """All memories for the target project are deleted."""
        _add_memory(session, "/proj/target", content="a")
        _add_memory(session, "/proj/target", content="b")
        _add_memory(session, "/proj/other", content="c")

        result = forget_all(session, "/proj/target")

        assert result["deleted_count"] == 2
        assert result["project_path"] == "/proj/target"

        remaining = session.query(Memory).all()
        assert len(remaining) == 1
        assert remaining[0].project_path == "/proj/other"

    def test_forget_all_empty_project(self, session: Session):
        """Forgetting a project with no memories returns zero and no error."""
        _add_memory(session, "/proj/exists")

        result = forget_all(session, "/proj/nonexistent")

        assert result["deleted_count"] == 0
        assert result["vec_cleaned"] is False

        # Original data untouched
        assert session.query(Memory).count() == 1

    def test_forget_all_multiple_types(self, session: Session):
        """Memories of all types for the project are deleted."""
        for mem_type in MemoryType:
            _add_memory(
                session,
                "/proj/multi",
                mem_type=mem_type,
                content=f"content-{mem_type.value}",
            )
        _add_memory(session, "/proj/safe")

        result = forget_all(session, "/proj/multi")

        assert result["deleted_count"] == 5
        remaining = session.query(Memory).all()
        assert len(remaining) == 1
        assert remaining[0].project_path == "/proj/safe"

    def test_forget_all_multiple_sessions(self, session: Session):
        """Memories across different sessions but same project are all deleted."""
        _add_memory(session, "/proj/x", session_id="sess-1")
        _add_memory(session, "/proj/x", session_id="sess-2")
        _add_memory(session, "/proj/x", session_id="sess-3")

        result = forget_all(session, "/proj/x")

        assert result["deleted_count"] == 3
        assert session.query(Memory).count() == 0

    def test_forget_all_vec_cleaned_false_when_no_vec_table(self, session: Session):
        """vec_cleaned is False when vec_memory table doesn't exist."""
        _add_memory(session, "/proj/novec")

        result = forget_all(session, "/proj/novec")

        # Without sqlite-vec, vec_memory table doesn't exist
        # _clean_vec_memory should handle gracefully
        assert result["deleted_count"] == 1
        assert result["vec_cleaned"] is False

    def test_forget_all_returns_correct_structure(self, session: Session):
        """Return dict has all expected keys."""
        _add_memory(session, "/proj/struct")

        result = forget_all(session, "/proj/struct")

        assert "deleted_count" in result
        assert "project_path" in result
        assert "vec_cleaned" in result
        assert isinstance(result["deleted_count"], int)
        assert isinstance(result["project_path"], str)
        assert isinstance(result["vec_cleaned"], bool)

    def test_forget_all_exact_path_match(self, session: Session):
        """Only exact project_path matches are deleted (no prefix matching)."""
        _add_memory(session, "/proj/abc")
        _add_memory(session, "/proj/abc/sub")
        _add_memory(session, "/proj/abcdef")

        result = forget_all(session, "/proj/abc")

        assert result["deleted_count"] == 1
        remaining = session.query(Memory).count()
        assert remaining == 2
