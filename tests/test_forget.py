"""Tests for the forget MCP tool handler.

Validates parameter routing (session_id, project, wipe_all),
deletion behavior, and confirmation/result response format.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.forget import (
    ForgetResult,
    forget_all,
    forget_by_project,
    forget_by_session,
    handle_forget,
)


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


def _seed_memories(session: Session) -> None:
    """Populate the database with test data across sessions and projects."""
    data = [
        ("sess-1", "/proj/alpha", MemoryType.INTERVIEW, "alpha interview"),
        ("sess-1", "/proj/alpha", MemoryType.SEED, "alpha seed"),
        ("sess-1", "/proj/alpha", MemoryType.RUN, "alpha run"),
        ("sess-2", "/proj/alpha", MemoryType.EVALUATE, "alpha eval sess2"),
        ("sess-3", "/proj/beta", MemoryType.INTERVIEW, "beta interview"),
        ("sess-3", "/proj/beta", MemoryType.INSIGHT, "beta insight"),
    ]
    for sid, proj, mtype, content in data:
        session.add(
            Memory(
                session_id=sid,
                project_path=proj,
                type=mtype,
                content=content,
            )
        )
    session.flush()


class TestForgetBySession:
    """Tests for forget_by_session."""

    def test_delete_existing_session(self, session: Session):
        """Deleting a session with memories returns correct count."""
        _seed_memories(session)

        result = forget_by_session(session, "sess-1")
        session.flush()

        assert isinstance(result, ForgetResult)
        assert result.success is True
        assert result.deleted_count == 3
        assert "sess-1" in result.scope
        assert "3" in result.message

        # Verify remaining
        remaining = session.query(Memory).all()
        assert len(remaining) == 3
        assert all(m.session_id != "sess-1" for m in remaining)

    def test_delete_nonexistent_session(self, session: Session):
        """Deleting a session with no memories returns 0 deleted."""
        _seed_memories(session)

        result = forget_by_session(session, "sess-nonexistent")
        assert result.success is True
        assert result.deleted_count == 0
        assert "Nothing to delete" in result.message

    def test_delete_session_preserves_others(self, session: Session):
        """Deleting one session does not affect other sessions."""
        _seed_memories(session)

        forget_by_session(session, "sess-3")
        session.flush()

        remaining = session.query(Memory).all()
        assert len(remaining) == 4
        session_ids = {m.session_id for m in remaining}
        assert session_ids == {"sess-1", "sess-2"}

    def test_idempotent_double_delete(self, session: Session):
        """Calling forget twice for the same session is safe."""
        _seed_memories(session)

        first = forget_by_session(session, "sess-1")
        session.flush()
        second = forget_by_session(session, "sess-1")

        assert first.deleted_count == 3
        assert second.deleted_count == 0


class TestForgetByProject:
    """Tests for forget_by_project."""

    def test_delete_existing_project(self, session: Session):
        """Deleting a project with memories returns correct count."""
        _seed_memories(session)

        result = forget_by_project(session, "/proj/alpha")
        session.flush()

        assert result.success is True
        assert result.deleted_count == 4  # 3 from sess-1 + 1 from sess-2
        assert "/proj/alpha" in result.scope

        remaining = session.query(Memory).all()
        assert len(remaining) == 2
        assert all(m.project_path == "/proj/beta" for m in remaining)

    def test_delete_nonexistent_project(self, session: Session):
        """Deleting a project with no memories returns 0 deleted."""
        _seed_memories(session)

        result = forget_by_project(session, "/proj/nonexistent")
        assert result.success is True
        assert result.deleted_count == 0
        assert "Nothing to delete" in result.message

    def test_delete_project_preserves_others(self, session: Session):
        """Deleting one project does not affect other projects."""
        _seed_memories(session)

        forget_by_project(session, "/proj/beta")
        session.flush()

        remaining = session.query(Memory).all()
        assert len(remaining) == 4
        assert all(m.project_path == "/proj/alpha" for m in remaining)


class TestForgetAll:
    """Tests for forget_all (wipe everything)."""

    def test_wipe_all(self, session: Session):
        """Wiping all memories deletes everything."""
        _seed_memories(session)

        result = forget_all(session)
        session.flush()

        assert result.success is True
        assert result.deleted_count == 6
        assert "all memories" in result.scope

        remaining = session.query(Memory).all()
        assert len(remaining) == 0

    def test_wipe_empty_db(self, session: Session):
        """Wiping an empty database returns 0 deleted."""
        result = forget_all(session)
        assert result.success is True
        assert result.deleted_count == 0
        assert "already empty" in result.message


class TestHandleForget:
    """Tests for the handle_forget router function."""

    def test_routes_to_session(self, session: Session):
        """handle_forget routes session_id to forget_by_session."""
        _seed_memories(session)

        result = handle_forget(session, session_id="sess-1")

        assert result["success"] is True
        assert result["deleted_count"] == 3
        assert "sess-1" in result["scope"]

    def test_routes_to_project(self, session: Session):
        """handle_forget routes project to forget_by_project."""
        _seed_memories(session)

        result = handle_forget(session, project="/proj/beta")

        assert result["success"] is True
        assert result["deleted_count"] == 2
        assert "/proj/beta" in result["scope"]

    def test_routes_to_wipe_all(self, session: Session):
        """handle_forget routes wipe_all=True to forget_all."""
        _seed_memories(session)

        result = handle_forget(session, wipe_all=True)

        assert result["success"] is True
        assert result["deleted_count"] == 6
        assert "all memories" in result["scope"]

    def test_wipe_all_takes_priority(self, session: Session):
        """wipe_all=True takes priority over session_id and project."""
        _seed_memories(session)

        result = handle_forget(session, session_id="sess-1", project="/proj/alpha", wipe_all=True)

        assert result["success"] is True
        assert result["deleted_count"] == 6  # all wiped, not just sess-1
        assert "all memories" in result["scope"]

    def test_session_id_priority_over_project(self, session: Session):
        """session_id takes priority over project when both provided."""
        _seed_memories(session)

        result = handle_forget(session, session_id="sess-1", project="/proj/beta")

        assert result["success"] is True
        assert result["deleted_count"] == 3  # only sess-1, not beta
        assert "sess-1" in result["scope"]

    def test_no_params_returns_error(self, session: Session):
        """Calling handle_forget with no params returns error guidance."""
        result = handle_forget(session)

        assert result["success"] is False
        assert result["deleted_count"] == 0
        assert "No target specified" in result["message"]
        assert "session_id" in result["message"]
        assert "project" in result["message"]
        assert "wipe_all" in result["message"]

    def test_result_dict_keys(self, session: Session):
        """Result dict always has the expected keys."""
        _seed_memories(session)

        result = handle_forget(session, session_id="sess-1")

        assert set(result.keys()) == {"success", "deleted_count", "scope", "message"}
        assert isinstance(result["success"], bool)
        assert isinstance(result["deleted_count"], int)
        assert isinstance(result["scope"], str)
        assert isinstance(result["message"], str)
