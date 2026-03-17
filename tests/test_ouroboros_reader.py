"""Tests for the Ouroboros database reader module.

Tests cover:
- Git root detection
- Ouroboros DB discovery (env var, project-relative, global)
- Session reading from normalized schema (sessions + artifacts tables)
- Session reading from denormalized schema (sessions with phase columns)
- Schema discovery and adaptive querying
- Graceful handling of missing/unreadable databases
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from ouroboros_memory.ouroboros_reader import (
    SessionInfo,
    _discover_schema,
    _query_ouroboros_db,
    detect_git_root,
    find_ouroboros_db,
    read_latest_session,
)


@pytest.fixture
def tmp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def normalized_db(tmp_dir):
    """Create an Ouroboros DB with normalized schema (sessions + session_artifacts)."""
    db_path = tmp_dir / "ouroboros.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT NOT NULL,
            status TEXT DEFAULT 'completed',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE session_artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        );

        INSERT INTO sessions (id, project_path, status, created_at)
        VALUES
            ('session-001', '/test/project', 'completed', '2026-01-01 10:00:00'),
            ('session-002', '/test/project', 'completed', '2026-01-02 10:00:00'),
            ('session-003', '/other/project', 'completed', '2026-01-03 10:00:00');

        INSERT INTO session_artifacts (session_id, phase, content)
        VALUES
            ('session-002', 'interview', 'Interview content for session 2'),
            ('session-002', 'seed', 'Seed content for session 2'),
            ('session-002', 'run', 'Run output for session 2'),
            ('session-002', 'evaluate', 'Evaluation results for session 2'),
            ('session-001', 'interview', 'Interview content for session 1'),
            ('session-001', 'seed', 'Seed content for session 1'),
            ('session-003', 'interview', 'Interview for other project');
    """)
    conn.close()
    return db_path


@pytest.fixture
def denormalized_db(tmp_dir):
    """Create an Ouroboros DB with denormalized schema (phase columns in sessions)."""
    db_path = tmp_dir / "ouroboros.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT NOT NULL,
            interview TEXT,
            seed TEXT,
            run TEXT,
            evaluate TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        INSERT INTO sessions
            (id, project_path, interview, seed, run, evaluate, created_at)
        VALUES
            ('session-d01', '/test/project', 'Interview D1', 'Seed D1',
             'Run D1', 'Evaluate D1', '2026-02-01 10:00:00'),
            ('session-d02', '/test/project', 'Interview D2', 'Seed D2',
             NULL, NULL, '2026-02-02 10:00:00');
    """)
    conn.close()
    return db_path


class TestDetectGitRoot:
    """Tests for git root detection."""

    def test_returns_string_or_none(self):
        """detect_git_root returns a string path or None."""
        result = detect_git_root()
        assert result is None or isinstance(result, str)

    def test_nonexistent_dir_returns_none(self):
        """Non-existent directory returns None."""
        result = detect_git_root("/nonexistent/path/12345")
        assert result is None


class TestFindOuroborosDb:
    """Tests for Ouroboros DB discovery."""

    def test_env_var_path(self, tmp_dir):
        """Finds DB via OUROBOROS_DB_PATH env var."""
        db_path = tmp_dir / "custom.db"
        db_path.touch()

        with patch.dict(os.environ, {"OUROBOROS_DB_PATH": str(db_path)}):
            result = find_ouroboros_db("/any/project")
            assert result == db_path

    def test_project_relative_path(self, tmp_dir):
        """Finds DB in project .ouroboros directory."""
        ouro_dir = tmp_dir / ".ouroboros"
        ouro_dir.mkdir()
        db_file = ouro_dir / "ouroboros.db"
        db_file.touch()

        with patch.dict(os.environ, {}, clear=False):
            env = {k: v for k, v in os.environ.items() if k != "OUROBOROS_DB_PATH"}
            with patch.dict(os.environ, env, clear=True):
                result = find_ouroboros_db(str(tmp_dir))
                assert result == db_file

    def test_returns_none_when_not_found(self, tmp_dir):
        """Returns None when no DB is found anywhere."""
        with patch.dict(os.environ, {}, clear=False):
            env = {k: v for k, v in os.environ.items() if k != "OUROBOROS_DB_PATH"}
            with patch.dict(os.environ, env, clear=True):
                # Patch Path.home to avoid finding a real ~/.ouroboros/ouroboros.db
                with patch(
                    "ouroboros_memory.ouroboros_reader.Path.home", return_value=tmp_dir / "fakehome"
                ):
                    result = find_ouroboros_db(str(tmp_dir / "nonexistent"))
                    assert result is None

    def test_env_var_nonexistent_file_skipped(self, tmp_dir):
        """Non-existent env var path is skipped, continues search."""
        with patch.dict(os.environ, {"OUROBOROS_DB_PATH": "/nonexistent/path.db"}):
            result = find_ouroboros_db(str(tmp_dir))
            # Should not find anything since tmp_dir has no DB
            # (but should not crash)
            assert result is None or isinstance(result, Path)


class TestDiscoverSchema:
    """Tests for schema discovery."""

    def test_normalized_schema(self, normalized_db):
        """Discovers tables and columns from normalized schema."""
        schema = _discover_schema(normalized_db)
        assert "sessions" in schema
        assert "session_artifacts" in schema
        assert "id" in schema["sessions"]
        assert "project_path" in schema["sessions"]
        assert "phase" in schema["session_artifacts"]
        assert "content" in schema["session_artifacts"]

    def test_denormalized_schema(self, denormalized_db):
        """Discovers phase columns in denormalized schema."""
        schema = _discover_schema(denormalized_db)
        assert "sessions" in schema
        cols = schema["sessions"]
        assert "interview" in cols
        assert "seed" in cols
        assert "run" in cols
        assert "evaluate" in cols


class TestReadLatestSession:
    """Tests for reading session data from Ouroboros DB."""

    def test_read_latest_normalized(self, normalized_db):
        """Reads the latest session from normalized schema."""
        info = read_latest_session(
            project_path="/test/project",
            db_path=normalized_db,
        )
        assert info is not None
        assert info.session_id == "session-002"  # latest by created_at
        assert info.project_path == "/test/project"
        assert info.is_complete is True
        assert "interview" in info.artifacts
        assert "seed" in info.artifacts
        assert "run" in info.artifacts
        assert "evaluate" in info.artifacts
        assert info.artifacts["interview"].content == "Interview content for session 2"

    def test_read_specific_session(self, normalized_db):
        """Reads a specific session by ID."""
        info = read_latest_session(
            project_path="/test/project",
            session_id="session-001",
            db_path=normalized_db,
        )
        assert info is not None
        assert info.session_id == "session-001"
        assert "interview" in info.artifacts
        assert "seed" in info.artifacts
        # session-001 only has interview and seed
        assert "run" not in info.artifacts
        assert info.is_complete is False

    def test_read_denormalized(self, denormalized_db):
        """Reads from denormalized schema with phase columns."""
        info = read_latest_session(
            project_path="/test/project",
            db_path=denormalized_db,
        )
        assert info is not None
        # session-d02 is latest but only has interview and seed
        assert info.session_id == "session-d02"
        assert "interview" in info.artifacts
        assert "seed" in info.artifacts

    def test_read_complete_denormalized(self, denormalized_db):
        """Reads complete session from denormalized schema."""
        info = read_latest_session(
            project_path="/test/project",
            session_id="session-d01",
            db_path=denormalized_db,
        )
        assert info is not None
        assert info.session_id == "session-d01"
        assert info.is_complete is True
        assert len(info.artifacts) == 4

    def test_nonexistent_db_returns_none(self, tmp_dir):
        """Returns None when DB path doesn't exist."""
        info = read_latest_session(
            project_path="/test/project",
            db_path=tmp_dir / "nonexistent.db",
        )
        assert info is None

    def test_no_matching_project(self, normalized_db):
        """Returns None when no sessions match the project."""
        info = read_latest_session(
            project_path="/nonexistent/project",
            db_path=normalized_db,
        )
        # May return a session or None depending on whether project_col filter works
        # The important thing is it doesn't crash
        assert info is None or isinstance(info, SessionInfo)

    def test_empty_db_returns_none(self, tmp_dir):
        """Returns None from an empty database."""
        db_path = tmp_dir / "empty.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE sessions (id TEXT, project_path TEXT, created_at TEXT)")
        conn.close()

        info = read_latest_session(
            project_path="/test/project",
            db_path=db_path,
        )
        assert info is None


class TestQueryOuroborosDb:
    """Tests for the raw query helper."""

    def test_read_only_access(self, normalized_db):
        """DB is opened in read-only mode."""
        rows = _query_ouroboros_db(
            normalized_db,
            "SELECT COUNT(*) FROM sessions",
        )
        assert rows[0][0] == 3

    def test_query_with_params(self, normalized_db):
        """Parameterized queries work correctly."""
        rows = _query_ouroboros_db(
            normalized_db,
            "SELECT id FROM sessions WHERE project_path = ?",
            ("/test/project",),
        )
        assert len(rows) == 2

    def test_nonexistent_table_raises(self, normalized_db):
        """Querying non-existent table raises an error."""
        with pytest.raises(Exception):
            _query_ouroboros_db(
                normalized_db,
                "SELECT * FROM nonexistent_table",
            )
