"""Tests for lazy storage detection and trigger.

Tests the detection logic that identifies unstored sessions by comparing
available session artifacts against the vector database index, and the
lazy store trigger that automatically persists them during recall_context.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.lazy_store import (
    DetectionResult,
    UnstoredSession,
    detect_unstored_sessions,
    find_unstored_sessions,
    get_stored_session_ids,
    get_stored_session_phases,
    lazy_store_unstored_sessions,
    list_ouroboros_sessions,
)
from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.ouroboros_reader import SessionArtifact, SessionInfo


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
    content: str,
    session_id: str = "sess-001",
    project_path: str = "/proj/test",
    mem_type: MemoryType = MemoryType.RUN,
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


def _create_ouroboros_db(sessions: list[dict], db_dir: str) -> Path:
    """Create a fake Ouroboros database with normalized schema.

    Args:
        sessions: List of dicts with keys: id, project_path, and
                  artifacts (list of dicts with phase, content).
        db_dir: Temp directory to put the DB in.

    Returns:
        Path to the created SQLite DB file.
    """
    db_path = Path(db_dir) / ".ouroboros" / "ouroboros.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT,
            created_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE session_artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            phase TEXT,
            content TEXT
        )
    """)

    for sess in sessions:
        conn.execute(
            "INSERT INTO sessions (id, project_path, created_at) VALUES (?, ?, ?)",
            (sess["id"], sess.get("project_path", "/proj/test"), "2025-01-01T00:00:00"),
        )
        for artifact in sess.get("artifacts", []):
            conn.execute(
                "INSERT INTO session_artifacts (session_id, phase, content) VALUES (?, ?, ?)",
                (sess["id"], artifact["phase"], artifact["content"]),
            )

    conn.commit()
    conn.close()
    return db_path


# ──────────────────────────────────────────────────────────────────
# Tests for get_stored_session_phases
# ──────────────────────────────────────────────────────────────────


class TestGetStoredSessionPhases:
    """Tests for get_stored_session_phases."""

    def test_empty_db_returns_empty_dict(self, session: Session):
        result = get_stored_session_phases(session)
        assert result == {}

    def test_returns_phases_per_session(self, session: Session):
        _add_memory(session, "c1", session_id="sa", mem_type=MemoryType.INTERVIEW)
        _add_memory(session, "c2", session_id="sa", mem_type=MemoryType.SEED)
        _add_memory(session, "c3", session_id="sb", mem_type=MemoryType.RUN)

        result = get_stored_session_phases(session)
        assert result == {
            "sa": {"interview", "seed"},
            "sb": {"run"},
        }

    def test_excludes_insight_type(self, session: Session):
        """Insight memories should not count as session phases."""
        _add_memory(session, "insight data", session_id="sa", mem_type=MemoryType.INSIGHT)
        _add_memory(session, "run data", session_id="sa", mem_type=MemoryType.RUN)

        result = get_stored_session_phases(session)
        assert result == {"sa": {"run"}}

    def test_filters_by_project_path(self, session: Session):
        _add_memory(
            session, "c1", session_id="sa", project_path="/proj/a", mem_type=MemoryType.INTERVIEW
        )
        _add_memory(
            session, "c2", session_id="sb", project_path="/proj/b", mem_type=MemoryType.SEED
        )

        result = get_stored_session_phases(session, project_path="/proj/a")
        assert "sa" in result
        assert "sb" not in result

    def test_multiple_chunks_same_phase_deduped(self, session: Session):
        """Multiple chunks for the same phase should appear once."""
        _add_memory(session, "chunk1", session_id="sa", mem_type=MemoryType.INTERVIEW)
        _add_memory(session, "chunk2", session_id="sa", mem_type=MemoryType.INTERVIEW)

        result = get_stored_session_phases(session)
        assert result == {"sa": {"interview"}}


# ──────────────────────────────────────────────────────────────────
# Tests for get_stored_session_ids (backward compat)
# ──────────────────────────────────────────────────────────────────


class TestGetStoredSessionIds:
    """Tests for get_stored_session_ids."""

    def test_empty_db_returns_empty_set(self, session: Session):
        result = get_stored_session_ids(session)
        assert result == set()

    def test_returns_distinct_session_ids(self, session: Session):
        _add_memory(session, "chunk 1", session_id="sess-a")
        _add_memory(session, "chunk 2", session_id="sess-a")
        _add_memory(session, "chunk 3", session_id="sess-b")

        result = get_stored_session_ids(session)
        assert result == {"sess-a", "sess-b"}

    def test_filters_by_project_path(self, session: Session):
        _add_memory(session, "c1", session_id="sa", project_path="/proj/x")
        _add_memory(session, "c2", session_id="sb", project_path="/proj/y")

        result = get_stored_session_ids(session, project_path="/proj/x")
        assert result == {"sa"}

    def test_no_filter_returns_all(self, session: Session):
        _add_memory(session, "c1", session_id="sa", project_path="/proj/x")
        _add_memory(session, "c2", session_id="sb", project_path="/proj/y")

        result = get_stored_session_ids(session)
        assert result == {"sa", "sb"}


# ──────────────────────────────────────────────────────────────────
# Tests for list_ouroboros_sessions
# ──────────────────────────────────────────────────────────────────


class TestListOuroborosSessions:
    """Tests for list_ouroboros_sessions."""

    def test_no_db_returns_empty(self):
        """When Ouroboros DB doesn't exist, return empty list."""
        result = list_ouroboros_sessions("/nonexistent/path")
        assert result == []

    def test_normalized_schema_lists_sessions(self, tmp_path):
        """Should list sessions from normalized sessions + session_artifacts tables."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-1",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "Interview data"},
                        {"phase": "seed", "content": "Seed data"},
                        {"phase": "run", "content": "Run data"},
                        {"phase": "evaluate", "content": "Eval data"},
                    ],
                },
                {
                    "id": "sess-2",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "Another interview"},
                    ],
                },
            ],
            str(tmp_path),
        )

        result = list_ouroboros_sessions(str(tmp_path), db_path=db_path)

        assert len(result) == 2

        sess1 = next(r for r in result if r["session_id"] == "sess-1")
        assert sorted(sess1["phases"]) == ["evaluate", "interview", "run", "seed"]
        assert sess1["is_complete"] is True

        sess2 = next(r for r in result if r["session_id"] == "sess-2")
        assert sess2["phases"] == ["interview"]
        assert sess2["is_complete"] is False

    def test_empty_content_excluded(self, tmp_path):
        """Phases with empty content should not be listed."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-empty",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "Real content"},
                        {"phase": "seed", "content": ""},
                        {"phase": "run", "content": "   "},
                    ],
                },
            ],
            str(tmp_path),
        )

        result = list_ouroboros_sessions(str(tmp_path), db_path=db_path)

        assert len(result) == 1
        assert result[0]["phases"] == ["interview"]

    def test_denormalized_schema(self, tmp_path):
        """Should list sessions from a denormalized sessions table."""
        db_path = Path(tmp_path) / ".ouroboros" / "ouroboros.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                project_path TEXT,
                interview TEXT,
                seed TEXT,
                run TEXT,
                evaluate TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
            ("sess-d1", str(tmp_path), "interview content", "seed content", "", "eval content"),
        )
        conn.commit()
        conn.close()

        result = list_ouroboros_sessions(str(tmp_path), db_path=db_path)

        assert len(result) == 1
        assert sorted(result[0]["phases"]) == ["evaluate", "interview", "seed"]
        assert result[0]["is_complete"] is False

    def test_runs_table_schema(self, tmp_path):
        """Should list sessions from a runs table."""
        db_path = Path(tmp_path) / ".ouroboros" / "ouroboros.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE runs (
                id TEXT PRIMARY KEY,
                project_path TEXT,
                interview TEXT,
                seed_content TEXT,
                run TEXT,
                evaluate_output TEXT
            )
        """)
        conn.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
            ("run-1", str(tmp_path), "interview text", "seed text", "run text", "eval text"),
        )
        conn.commit()
        conn.close()

        result = list_ouroboros_sessions(str(tmp_path), db_path=db_path)

        assert len(result) == 1
        assert result[0]["session_id"] == "run-1"
        assert result[0]["is_complete"] is True


# ──────────────────────────────────────────────────────────────────
# Tests for UnstoredSession and DetectionResult dataclasses
# ──────────────────────────────────────────────────────────────────


class TestDataClasses:
    """Tests for UnstoredSession and DetectionResult."""

    def test_unstored_session_defaults(self):
        u = UnstoredSession(session_id="s1", project_path="/p")
        assert u.available_phases == []
        assert u.stored_phases == []
        assert u.missing_phases == []
        assert u.is_complete is False

    def test_detection_result_defaults(self):
        r = DetectionResult()
        assert r.has_unstored is False
        assert r.unstored_sessions == []
        assert r.fully_stored_count == 0

    def test_detection_result_has_unstored(self):
        r = DetectionResult(
            unstored_sessions=[
                UnstoredSession(session_id="s1", project_path="/p", missing_phases=["interview"])
            ]
        )
        assert r.has_unstored is True

    def test_detection_result_to_dict(self):
        r = DetectionResult(
            unstored_sessions=[
                UnstoredSession(
                    session_id="s1",
                    project_path="/p",
                    available_phases=["interview", "seed"],
                    stored_phases=["interview"],
                    missing_phases=["seed"],
                    is_complete=False,
                )
            ],
            fully_stored_count=3,
            total_ouroboros_sessions=4,
            project_path="/p",
            ouroboros_db_found=True,
            message="Found 1 unstored session(s)",
        )

        d = r.to_dict()
        assert d["has_unstored"] is True
        assert d["unstored_count"] == 1
        assert d["fully_stored_count"] == 3
        assert d["total_ouroboros_sessions"] == 4
        assert d["ouroboros_db_found"] is True
        assert len(d["unstored_sessions"]) == 1
        assert d["unstored_sessions"][0]["session_id"] == "s1"
        assert d["unstored_sessions"][0]["missing_phases"] == ["seed"]


# ──────────────────────────────────────────────────────────────────
# Tests for detect_unstored_sessions
# ──────────────────────────────────────────────────────────────────


class TestDetectUnstoredSessions:
    """Tests for detect_unstored_sessions — core detection logic."""

    @patch("ouroboros_memory.lazy_store.detect_git_root", return_value=None)
    def test_no_project_path_returns_error(self, mock_git, session: Session):
        """Should return error when project path can't be determined."""
        result = detect_unstored_sessions(session)
        assert result.has_unstored is False
        assert "project path" in result.message.lower()

    @patch("ouroboros_memory.lazy_store.find_ouroboros_db", return_value=None)
    def test_no_ouroboros_db(self, mock_find, session: Session):
        """Should report DB not found when Ouroboros DB is missing."""
        result = detect_unstored_sessions(session, project_path="/proj/test")
        assert result.ouroboros_db_found is False
        assert result.has_unstored is False
        assert "not found" in result.message.lower()

    def test_all_sessions_stored(self, session: Session, tmp_path):
        """When all Ouroboros sessions are already stored, should report fully stored."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-1",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "Interview data"},
                        {"phase": "seed", "content": "Seed data"},
                    ],
                },
            ],
            str(tmp_path),
        )

        # Store all phases in the memory DB
        _add_memory(
            session,
            "interview chunk",
            session_id="sess-1",
            project_path=str(tmp_path),
            mem_type=MemoryType.INTERVIEW,
        )
        _add_memory(
            session,
            "seed chunk",
            session_id="sess-1",
            project_path=str(tmp_path),
            mem_type=MemoryType.SEED,
        )

        result = detect_unstored_sessions(
            session, project_path=str(tmp_path), ouroboros_db_path=db_path
        )

        assert result.ouroboros_db_found is True
        assert result.has_unstored is False
        assert result.fully_stored_count == 1
        assert result.total_ouroboros_sessions == 1
        assert "fully stored" in result.message.lower()

    def test_completely_unstored_session(self, session: Session, tmp_path):
        """Should detect a session with no stored phases."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-new",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "New interview"},
                        {"phase": "seed", "content": "New seed"},
                        {"phase": "run", "content": "New run"},
                        {"phase": "evaluate", "content": "New eval"},
                    ],
                },
            ],
            str(tmp_path),
        )

        result = detect_unstored_sessions(
            session, project_path=str(tmp_path), ouroboros_db_path=db_path
        )

        assert result.has_unstored is True
        assert len(result.unstored_sessions) == 1
        assert result.unstored_sessions[0].session_id == "sess-new"
        assert sorted(result.unstored_sessions[0].missing_phases) == [
            "evaluate",
            "interview",
            "run",
            "seed",
        ]
        assert result.unstored_sessions[0].stored_phases == []
        assert result.unstored_sessions[0].is_complete is True

    def test_partially_stored_session(self, session: Session, tmp_path):
        """Should detect missing phases for a partially stored session."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-partial",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "Interview data"},
                        {"phase": "seed", "content": "Seed data"},
                        {"phase": "run", "content": "Run data"},
                        {"phase": "evaluate", "content": "Eval data"},
                    ],
                },
            ],
            str(tmp_path),
        )

        # Store only interview and seed
        _add_memory(
            session,
            "interview chunk",
            session_id="sess-partial",
            project_path=str(tmp_path),
            mem_type=MemoryType.INTERVIEW,
        )
        _add_memory(
            session,
            "seed chunk",
            session_id="sess-partial",
            project_path=str(tmp_path),
            mem_type=MemoryType.SEED,
        )

        result = detect_unstored_sessions(
            session, project_path=str(tmp_path), ouroboros_db_path=db_path
        )

        assert result.has_unstored is True
        assert len(result.unstored_sessions) == 1

        unstored = result.unstored_sessions[0]
        assert unstored.session_id == "sess-partial"
        assert sorted(unstored.stored_phases) == ["interview", "seed"]
        assert sorted(unstored.missing_phases) == ["evaluate", "run"]
        assert sorted(unstored.available_phases) == ["evaluate", "interview", "run", "seed"]

    def test_mix_of_stored_and_unstored(self, session: Session, tmp_path):
        """Should correctly separate fully stored from unstored sessions."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-stored",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "Stored interview"},
                    ],
                },
                {
                    "id": "sess-new",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "run", "content": "New run"},
                    ],
                },
            ],
            str(tmp_path),
        )

        # Store only the first session
        _add_memory(
            session,
            "interview",
            session_id="sess-stored",
            project_path=str(tmp_path),
            mem_type=MemoryType.INTERVIEW,
        )

        result = detect_unstored_sessions(
            session, project_path=str(tmp_path), ouroboros_db_path=db_path
        )

        assert result.total_ouroboros_sessions == 2
        assert result.fully_stored_count == 1
        assert len(result.unstored_sessions) == 1
        assert result.unstored_sessions[0].session_id == "sess-new"

    def test_empty_ouroboros_db(self, session: Session, tmp_path):
        """Should handle an Ouroboros DB with no sessions."""
        db_path = _create_ouroboros_db([], str(tmp_path))

        result = detect_unstored_sessions(
            session, project_path=str(tmp_path), ouroboros_db_path=db_path
        )

        assert result.ouroboros_db_found is True
        assert result.has_unstored is False
        assert result.total_ouroboros_sessions == 0
        assert "no sessions" in result.message.lower()

    def test_message_includes_counts(self, session: Session, tmp_path):
        """Summary message should include session and phase counts."""
        db_path = _create_ouroboros_db(
            [
                {
                    "id": "sess-a",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "interview", "content": "a"},
                        {"phase": "seed", "content": "b"},
                    ],
                },
                {
                    "id": "sess-b",
                    "project_path": str(tmp_path),
                    "artifacts": [
                        {"phase": "run", "content": "c"},
                    ],
                },
            ],
            str(tmp_path),
        )

        result = detect_unstored_sessions(
            session, project_path=str(tmp_path), ouroboros_db_path=db_path
        )

        assert "2 unstored" in result.message
        assert "3 missing phase" in result.message
        assert "2 total" in result.message


# ──────────────────────────────────────────────────────────────────
# Tests for find_unstored_sessions (backward-compat wrapper)
# ──────────────────────────────────────────────────────────────────


class TestFindUnstoredSessions:
    """Tests for find_unstored_sessions."""

    @patch("ouroboros_memory.lazy_store.detect_git_root", return_value=None)
    def test_no_git_root_returns_empty(self, mock_git, session: Session):
        result = find_unstored_sessions(session)
        assert result == []

    @patch("ouroboros_memory.lazy_store.find_ouroboros_db", return_value=None)
    def test_no_ouroboros_db_returns_empty(self, mock_find, session: Session):
        result = find_unstored_sessions(session, project_path="/proj/test")
        assert result == []

    @patch("ouroboros_memory.lazy_store.read_latest_session", return_value=None)
    @patch("ouroboros_memory.lazy_store.find_ouroboros_db", return_value=Path("/fake/db"))
    def test_no_sessions_in_ouroboros_returns_empty(self, mock_find, mock_read, session: Session):
        result = find_unstored_sessions(session, project_path="/proj/test")
        assert result == []

    @patch("ouroboros_memory.lazy_store.read_latest_session")
    @patch("ouroboros_memory.lazy_store.find_ouroboros_db", return_value=Path("/fake/db"))
    def test_already_stored_session_returns_empty(self, mock_find, mock_read, session: Session):
        _add_memory(session, "existing", session_id="sess-existing", project_path="/proj/test")

        mock_read.return_value = SessionInfo(
            session_id="sess-existing",
            project_path="/proj/test",
            is_complete=True,
        )

        result = find_unstored_sessions(session, project_path="/proj/test")
        assert result == []

    @patch("ouroboros_memory.lazy_store.read_latest_session")
    @patch("ouroboros_memory.lazy_store.find_ouroboros_db", return_value=Path("/fake/db"))
    def test_unstored_session_returned(self, mock_find, mock_read, session: Session):
        new_session = SessionInfo(
            session_id="sess-new",
            project_path="/proj/test",
            is_complete=True,
        )
        new_session.artifacts["interview"] = SessionArtifact(
            session_id="sess-new",
            phase="interview",
            content="Interview content here",
        )
        mock_read.return_value = new_session

        result = find_unstored_sessions(session, project_path="/proj/test")
        assert len(result) == 1
        assert result[0].session_id == "sess-new"


# ──────────────────────────────────────────────────────────────────
# Tests for lazy_store_unstored_sessions
# ──────────────────────────────────────────────────────────────────


class TestLazyStoreUnstoredSessions:
    """Tests for lazy_store_unstored_sessions end-to-end."""

    @patch("ouroboros_memory.lazy_store.find_unstored_sessions", return_value=[])
    def test_no_unstored_returns_empty(self, mock_find, session: Session):
        results = lazy_store_unstored_sessions(session)
        assert results == []

    @patch("ouroboros_memory.lazy_store.find_unstored_sessions")
    @patch("ouroboros_memory.tools.store_session.handle_store_session")
    def test_stores_unstored_session(self, mock_store, mock_find, session: Session):
        new_session = SessionInfo(
            session_id="sess-lazy",
            project_path="/proj/test",
            is_complete=True,
        )
        new_session.artifacts["interview"] = SessionArtifact(
            session_id="sess-lazy",
            phase="interview",
            content="Interview transcript content that is meaningful.",
        )
        new_session.artifacts["seed"] = SessionArtifact(
            session_id="sess-lazy",
            phase="seed",
            content="Seed specification content for the project.",
        )
        mock_find.return_value = [new_session]

        mock_store.return_value = {
            "success": True,
            "session_id": "sess-lazy",
            "project_path": "/proj/test",
            "phases_stored": {"interview": 1, "seed": 1},
            "phases_skipped": [],
            "total_chunks": 2,
            "message": "Stored successfully",
        }

        results = lazy_store_unstored_sessions(session, project_path="/proj/test")

        assert len(results) == 1
        assert results[0]["success"] is True
        assert results[0]["total_chunks"] == 2

        mock_store.assert_called_once()
        call_kwargs = mock_store.call_args
        assert call_kwargs.kwargs["session_id"] == "sess-lazy"
        assert call_kwargs.kwargs["skip_existing"] is True
        assert "interview" in call_kwargs.kwargs["artifacts"]
        assert "seed" in call_kwargs.kwargs["artifacts"]

    @patch("ouroboros_memory.lazy_store.find_unstored_sessions")
    def test_empty_artifacts_skipped(self, mock_find, session: Session):
        empty_session = SessionInfo(
            session_id="sess-empty",
            project_path="/proj/test",
            is_complete=False,
        )
        mock_find.return_value = [empty_session]

        results = lazy_store_unstored_sessions(session, project_path="/proj/test")
        assert results == []

    @patch("ouroboros_memory.lazy_store.find_unstored_sessions")
    @patch("ouroboros_memory.tools.store_session.handle_store_session")
    def test_store_failure_captured(self, mock_store, mock_find, session: Session):
        new_session = SessionInfo(
            session_id="sess-fail",
            project_path="/proj/test",
        )
        new_session.artifacts["run"] = SessionArtifact(
            session_id="sess-fail",
            phase="run",
            content="Some run content.",
        )
        mock_find.return_value = [new_session]
        mock_store.side_effect = RuntimeError("DB error")

        results = lazy_store_unstored_sessions(session, project_path="/proj/test")

        assert len(results) == 1
        assert results[0]["success"] is False
        assert "DB error" in results[0]["error"]

    @patch("ouroboros_memory.lazy_store.find_unstored_sessions")
    def test_find_failure_returns_empty(self, mock_find, session: Session):
        mock_find.side_effect = RuntimeError("Reader error")

        results = lazy_store_unstored_sessions(session, project_path="/proj/test")
        assert results == []

    @patch("ouroboros_memory.lazy_store.find_unstored_sessions")
    @patch("ouroboros_memory.tools.store_session.handle_store_session")
    def test_skip_embedding_passed_through(self, mock_store, mock_find, session: Session):
        new_session = SessionInfo(
            session_id="sess-no-embed",
            project_path="/proj/test",
        )
        new_session.artifacts["evaluate"] = SessionArtifact(
            session_id="sess-no-embed",
            phase="evaluate",
            content="Evaluation results here.",
        )
        mock_find.return_value = [new_session]
        mock_store.return_value = {
            "success": True,
            "session_id": "sess-no-embed",
            "project_path": "/proj/test",
            "phases_stored": {"evaluate": 1},
            "phases_skipped": [],
            "total_chunks": 1,
            "message": "OK",
        }

        lazy_store_unstored_sessions(session, project_path="/proj/test", skip_embedding=True)

        call_kwargs = mock_store.call_args
        assert call_kwargs.kwargs["skip_embedding"] is True


# ──────────────────────────────────────────────────────────────────
# Tests for integration with recall_context
# ──────────────────────────────────────────────────────────────────


class TestLazyStoreIntegrationWithRecall:
    """Tests that lazy store integrates correctly with recall_context."""

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions")
    @patch.dict("os.environ", {}, clear=True)
    def test_recall_calls_lazy_store(self, mock_lazy, session: Session):
        from ouroboros_memory.tools.recall import recall_context

        mock_lazy.return_value = []

        _add_memory(session, "test content for recall")
        result = recall_context(session, "test content")

        mock_lazy.assert_called_once()
        assert result["success"] is True

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions")
    @patch.dict("os.environ", {}, clear=True)
    def test_recall_includes_lazy_store_info(self, mock_lazy, session: Session):
        from ouroboros_memory.tools.recall import recall_context

        mock_lazy.return_value = [
            {
                "success": True,
                "session_id": "sess-auto",
                "project_path": "/proj/test",
                "phases_stored": {"interview": 2, "seed": 1},
                "phases_skipped": [],
                "total_chunks": 3,
                "message": "Stored",
            }
        ]

        _add_memory(session, "recall with lazy store data")
        result = recall_context(session, "recall with lazy")

        assert result["success"] is True
        assert "lazy_stored_sessions" in result
        assert len(result["lazy_stored_sessions"]) == 1
        assert result["lazy_stored_sessions"][0]["session_id"] == "sess-auto"
        assert result["lazy_stored_sessions"][0]["total_chunks"] == 3
        assert "Auto-stored" in result["message"]

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions")
    @patch.dict("os.environ", {}, clear=True)
    def test_recall_no_lazy_info_when_nothing_stored(self, mock_lazy, session: Session):
        from ouroboros_memory.tools.recall import recall_context

        mock_lazy.return_value = []

        _add_memory(session, "normal recall")
        result = recall_context(session, "normal recall")

        assert "lazy_stored_sessions" not in result

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions")
    @patch.dict("os.environ", {}, clear=True)
    def test_recall_continues_on_lazy_store_failure(self, mock_lazy, session: Session):
        from ouroboros_memory.tools.recall import recall_context

        mock_lazy.side_effect = RuntimeError("Lazy store exploded")

        _add_memory(session, "recall despite failure")
        result = recall_context(session, "recall despite")

        assert result["success"] is True
        assert result["total_results"] >= 1

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions")
    @patch.dict("os.environ", {}, clear=True)
    def test_recall_passes_project_path_to_lazy_store(self, mock_lazy, session: Session):
        from ouroboros_memory.tools.recall import recall_context

        mock_lazy.return_value = []

        _add_memory(session, "project filtered", project_path="/my/proj")
        recall_context(session, "project", project_path="/my/proj")

        mock_lazy.assert_called_once_with(
            session,
            project_path="/my/proj",
        )

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions")
    @patch.dict("os.environ", {}, clear=True)
    def test_lazy_store_failure_result_not_included(self, mock_lazy, session: Session):
        from ouroboros_memory.tools.recall import recall_context

        mock_lazy.return_value = [
            {
                "success": False,
                "session_id": "sess-fail",
                "project_path": "/proj/test",
                "error": "some error",
            }
        ]

        _add_memory(session, "test data")
        result = recall_context(session, "test data")

        assert "lazy_stored_sessions" not in result
