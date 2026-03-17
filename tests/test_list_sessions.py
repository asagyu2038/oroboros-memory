"""Tests for the list_sessions MCP tool handler."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.list_sessions import handle_list_sessions


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Create an in-memory SQLite database session for testing."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()


def _add_memory(
    session: Session,
    *,
    session_id: str = "sess-1",
    project_path: str = "/projects/alpha",
    mem_type: MemoryType = MemoryType.INTERVIEW,
    content: str = "test content",
    created_at: datetime | None = None,
) -> Memory:
    """Helper to add a memory record."""
    m = Memory(
        session_id=session_id,
        project_path=project_path,
        type=mem_type,
        content=content,
        created_at=created_at or datetime.now(timezone.utc),
    )
    session.add(m)
    session.flush()
    return m


class TestListSessionsEmpty:
    """Tests when memory database is empty."""

    def test_empty_db_returns_empty_list(self, db_session: Session):
        result = handle_list_sessions(db_session)
        assert result["success"] is True
        assert result["sessions"] == []
        assert result["total_count"] == 0
        assert "No sessions found" in result["message"]

    def test_empty_db_with_project_filter(self, db_session: Session):
        result = handle_list_sessions(db_session, project_path="/nonexistent")
        assert result["success"] is True
        assert result["sessions"] == []
        assert result["total_count"] == 0


class TestListSessionsBasic:
    """Tests for basic session listing."""

    def test_single_session_single_memory(self, db_session: Session):
        _add_memory(db_session, session_id="sess-1", mem_type=MemoryType.INTERVIEW)

        result = handle_list_sessions(db_session)

        assert result["success"] is True
        assert result["total_count"] == 1
        assert len(result["sessions"]) == 1

        sess = result["sessions"][0]
        assert sess["session_id"] == "sess-1"
        assert sess["project_path"] == "/projects/alpha"
        assert sess["memory_count"] == 1
        assert sess["types"] == ["interview"]
        assert sess["earliest"] is not None
        assert sess["latest"] is not None

    def test_single_session_multiple_types(self, db_session: Session):
        now = datetime.now(timezone.utc)
        _add_memory(db_session, session_id="sess-1", mem_type=MemoryType.INTERVIEW, created_at=now)
        _add_memory(
            db_session,
            session_id="sess-1",
            mem_type=MemoryType.SEED,
            created_at=now + timedelta(minutes=5),
        )
        _add_memory(
            db_session,
            session_id="sess-1",
            mem_type=MemoryType.RUN,
            created_at=now + timedelta(minutes=10),
        )

        result = handle_list_sessions(db_session)

        assert result["total_count"] == 1
        sess = result["sessions"][0]
        assert sess["memory_count"] == 3
        assert sess["types"] == ["interview", "run", "seed"]

    def test_multiple_sessions(self, db_session: Session):
        now = datetime.now(timezone.utc)
        _add_memory(db_session, session_id="sess-1", created_at=now)
        _add_memory(
            db_session,
            session_id="sess-2",
            created_at=now + timedelta(hours=1),
        )
        _add_memory(
            db_session,
            session_id="sess-3",
            project_path="/projects/beta",
            created_at=now + timedelta(hours=2),
        )

        result = handle_list_sessions(db_session)

        assert result["total_count"] == 3
        assert len(result["sessions"]) == 3
        # Ordered by most recent first
        assert result["sessions"][0]["session_id"] == "sess-3"
        assert result["sessions"][1]["session_id"] == "sess-2"
        assert result["sessions"][2]["session_id"] == "sess-1"


class TestListSessionsFiltering:
    """Tests for filtering by project_path and session_type."""

    def test_filter_by_project_path(self, db_session: Session):
        _add_memory(db_session, session_id="sess-1", project_path="/projects/alpha")
        _add_memory(db_session, session_id="sess-2", project_path="/projects/beta")
        _add_memory(db_session, session_id="sess-3", project_path="/projects/alpha")

        result = handle_list_sessions(db_session, project_path="/projects/alpha")

        assert result["total_count"] == 2
        session_ids = {s["session_id"] for s in result["sessions"]}
        assert session_ids == {"sess-1", "sess-3"}

    def test_filter_by_session_type(self, db_session: Session):
        _add_memory(db_session, session_id="sess-1", mem_type=MemoryType.INTERVIEW)
        _add_memory(db_session, session_id="sess-1", mem_type=MemoryType.SEED)
        _add_memory(db_session, session_id="sess-2", mem_type=MemoryType.RUN)

        result = handle_list_sessions(db_session, session_type="interview")

        assert result["total_count"] == 1
        assert result["sessions"][0]["session_id"] == "sess-1"
        # Only the filtered type should appear
        assert result["sessions"][0]["types"] == ["interview"]
        # Only 1 memory of the filtered type
        assert result["sessions"][0]["memory_count"] == 1

    def test_filter_by_both(self, db_session: Session):
        _add_memory(
            db_session,
            session_id="sess-1",
            project_path="/projects/alpha",
            mem_type=MemoryType.INTERVIEW,
        )
        _add_memory(
            db_session,
            session_id="sess-2",
            project_path="/projects/beta",
            mem_type=MemoryType.INTERVIEW,
        )
        _add_memory(
            db_session,
            session_id="sess-3",
            project_path="/projects/alpha",
            mem_type=MemoryType.RUN,
        )

        result = handle_list_sessions(
            db_session,
            project_path="/projects/alpha",
            session_type="interview",
        )

        assert result["total_count"] == 1
        assert result["sessions"][0]["session_id"] == "sess-1"

    def test_invalid_session_type(self, db_session: Session):
        result = handle_list_sessions(db_session, session_type="bogus")

        assert result["success"] is False
        assert "Invalid session_type" in result["message"]
        assert result["sessions"] == []


class TestListSessionsPagination:
    """Tests for pagination (limit and offset)."""

    def test_limit(self, db_session: Session):
        now = datetime.now(timezone.utc)
        for i in range(5):
            _add_memory(
                db_session,
                session_id=f"sess-{i}",
                created_at=now + timedelta(hours=i),
            )

        result = handle_list_sessions(db_session, limit=2)

        assert result["total_count"] == 5
        assert len(result["sessions"]) == 2
        # Most recent first
        assert result["sessions"][0]["session_id"] == "sess-4"
        assert result["sessions"][1]["session_id"] == "sess-3"

    def test_offset(self, db_session: Session):
        now = datetime.now(timezone.utc)
        for i in range(5):
            _add_memory(
                db_session,
                session_id=f"sess-{i}",
                created_at=now + timedelta(hours=i),
            )

        result = handle_list_sessions(db_session, limit=2, offset=2)

        assert result["total_count"] == 5
        assert len(result["sessions"]) == 2
        assert result["sessions"][0]["session_id"] == "sess-2"
        assert result["sessions"][1]["session_id"] == "sess-1"

    def test_offset_past_end(self, db_session: Session):
        _add_memory(db_session, session_id="sess-1")

        result = handle_list_sessions(db_session, offset=100)

        assert result["success"] is True
        assert result["sessions"] == []
        assert result["total_count"] == 1

    def test_limit_clamped(self, db_session: Session):
        """Limit is clamped to 1-200."""
        _add_memory(db_session, session_id="sess-1")

        # Zero or negative should be clamped to 1
        result = handle_list_sessions(db_session, limit=0)
        assert result["success"] is True

        # Over 200 should be clamped
        result = handle_list_sessions(db_session, limit=999)
        assert result["success"] is True


class TestListSessionsTimeRange:
    """Tests for earliest/latest time range in results."""

    def test_time_range_single_memory(self, db_session: Session):
        now = datetime.now(timezone.utc)
        _add_memory(db_session, session_id="sess-1", created_at=now)

        result = handle_list_sessions(db_session)
        sess = result["sessions"][0]

        assert sess["earliest"] == sess["latest"]

    def test_time_range_multiple_memories(self, db_session: Session):
        early = datetime(2025, 1, 1, tzinfo=timezone.utc)
        late = datetime(2025, 6, 15, tzinfo=timezone.utc)

        _add_memory(db_session, session_id="sess-1", created_at=early)
        _add_memory(
            db_session,
            session_id="sess-1",
            mem_type=MemoryType.SEED,
            created_at=late,
        )

        result = handle_list_sessions(db_session)
        sess = result["sessions"][0]

        # SQLite may not preserve timezone info, so compare date portions
        assert sess["earliest"].startswith("2025-01-01T00:00:00")
        assert sess["latest"].startswith("2025-06-15T00:00:00")
