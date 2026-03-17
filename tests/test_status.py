"""Tests for the status MCP tool."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.status import format_status, get_status


@pytest.fixture
def db_session(tmp_path):
    """Create an in-memory SQLite database with the schema for testing."""
    db_path = tmp_path / "test_memory.db"
    engine = create_engine(f"sqlite:///{db_path}", echo=False)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()
    engine.dispose()


def _make_memory(
    session_id: str,
    project_path: str,
    mem_type: MemoryType = MemoryType.RUN,
    content: str = "test content",
    created_at: datetime | None = None,
) -> Memory:
    """Helper to create a Memory object."""
    mem = Memory(
        session_id=session_id,
        project_path=project_path,
        type=mem_type,
        content=content,
        created_at=created_at or datetime.now(timezone.utc),
    )
    return mem


class TestGetStatus:
    """Tests for get_status function."""

    def test_empty_database(self, db_session: Session):
        """Status of an empty database returns zero counts."""
        status = get_status(db_session)

        assert status["total_sessions"] == 0
        assert status["total_memories"] == 0
        assert status["per_project"] == []
        assert status["last_stored_at"] is None
        assert isinstance(status["storage_bytes"], int)

    def test_single_session(self, db_session: Session):
        """Status with one session and one memory."""
        mem = _make_memory("sess-1", "/project/a")
        db_session.add(mem)
        db_session.flush()

        status = get_status(db_session)

        assert status["total_sessions"] == 1
        assert status["total_memories"] == 1
        assert len(status["per_project"]) == 1
        assert status["per_project"][0]["project_path"] == "/project/a"
        assert status["per_project"][0]["session_count"] == 1
        assert status["per_project"][0]["memory_count"] == 1
        assert status["last_stored_at"] is not None

    def test_multiple_sessions_same_project(self, db_session: Session):
        """Multiple sessions under the same project counted correctly."""
        db_session.add(_make_memory("sess-1", "/project/a", MemoryType.INTERVIEW))
        db_session.add(_make_memory("sess-1", "/project/a", MemoryType.SEED))
        db_session.add(_make_memory("sess-2", "/project/a", MemoryType.RUN))
        db_session.flush()

        status = get_status(db_session)

        assert status["total_sessions"] == 2
        assert status["total_memories"] == 3
        assert len(status["per_project"]) == 1
        assert status["per_project"][0]["session_count"] == 2
        assert status["per_project"][0]["memory_count"] == 3

    def test_multiple_projects(self, db_session: Session):
        """Sessions across multiple projects counted separately."""
        db_session.add(_make_memory("sess-1", "/project/a"))
        db_session.add(_make_memory("sess-2", "/project/b"))
        db_session.add(_make_memory("sess-3", "/project/b"))
        db_session.flush()

        status = get_status(db_session)

        assert status["total_sessions"] == 3
        assert status["total_memories"] == 3
        assert len(status["per_project"]) == 2

        # Projects should be sorted alphabetically
        assert status["per_project"][0]["project_path"] == "/project/a"
        assert status["per_project"][0]["session_count"] == 1
        assert status["per_project"][1]["project_path"] == "/project/b"
        assert status["per_project"][1]["session_count"] == 2

    def test_last_stored_at_reflects_latest(self, db_session: Session):
        """last_stored_at should be the most recent created_at."""
        early = datetime(2025, 1, 1, tzinfo=timezone.utc)
        late = datetime(2025, 6, 15, 12, 30, 0, tzinfo=timezone.utc)

        db_session.add(_make_memory("sess-1", "/project/a", created_at=early))
        db_session.add(_make_memory("sess-2", "/project/a", created_at=late))
        db_session.flush()

        status = get_status(db_session)

        assert status["last_stored_at"] is not None
        assert "2025-06-15" in status["last_stored_at"]

    def test_all_memory_types(self, db_session: Session):
        """All memory types are counted correctly."""
        for mt in MemoryType:
            db_session.add(_make_memory("sess-1", "/project/a", mem_type=mt))
        db_session.flush()

        status = get_status(db_session)

        assert status["total_sessions"] == 1
        assert status["total_memories"] == 5  # 5 MemoryType variants
        assert status["per_project"][0]["memory_count"] == 5


class TestFormatStatus:
    """Tests for format_status function."""

    def test_format_empty(self):
        """Format empty status nicely."""
        status = {
            "total_sessions": 0,
            "total_memories": 0,
            "per_project": [],
            "storage_bytes": 0,
            "last_stored_at": None,
        }
        output = format_status(status)

        assert "Total sessions: 0" in output
        assert "Total memories: 0" in output
        assert "0 B" in output
        assert "never" in output

    def test_format_with_data(self):
        """Format status with projects."""
        status = {
            "total_sessions": 3,
            "total_memories": 10,
            "per_project": [
                {"project_path": "/a", "session_count": 1, "memory_count": 4},
                {"project_path": "/b", "session_count": 2, "memory_count": 6},
            ],
            "storage_bytes": 1048576,  # 1 MB
            "last_stored_at": "2025-06-15T12:30:00+00:00",
        }
        output = format_status(status)

        assert "Total sessions: 3" in output
        assert "Total memories: 10" in output
        assert "1.0 MB" in output
        assert "2025-06-15T12:30:00+00:00" in output
        assert "/a" in output
        assert "/b" in output
        assert "Per-project breakdown:" in output

    def test_format_singular_memory(self):
        """Singular 'memory' when count is 1."""
        status = {
            "total_sessions": 1,
            "total_memories": 1,
            "per_project": [
                {"project_path": "/a", "session_count": 1, "memory_count": 1},
            ],
            "storage_bytes": 512,
            "last_stored_at": "2025-01-01T00:00:00+00:00",
        }
        output = format_status(status)
        assert "1 memory" in output

    def test_format_plural_memories(self):
        """Plural 'memories' when count > 1."""
        status = {
            "total_sessions": 1,
            "total_memories": 5,
            "per_project": [
                {"project_path": "/a", "session_count": 1, "memory_count": 5},
            ],
            "storage_bytes": 2048,
            "last_stored_at": "2025-01-01T00:00:00+00:00",
        }
        output = format_status(status)
        assert "5 memories" in output
