"""Tests for store_session auto-select behavior (AC 2).

Tests verify that store_session auto-selects the latest completed session
by git root path when called without parameters (no session_id, no artifacts,
no project_path).

Covers:
- Git root detection as project_path fallback
- Latest session auto-selection from Ouroboros DB
- Full end-to-end: no params → git root → find DB → read latest → store
- Graceful fallback when git root is unavailable
- Project-scoped session selection (only sessions for THIS git root)
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.store_session import (
    _resolve_project_path,
    handle_store_session,
)


@pytest.fixture
def db_session():
    """Create an in-memory SQLite database session for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()


@pytest.fixture
def ouroboros_db_dir():
    """Create a temporary directory with a mock Ouroboros DB (normalized schema).

    The DB has multiple sessions for different projects so we can verify
    project-scoped auto-selection.
    """
    with tempfile.TemporaryDirectory() as tmp:
        project_dir = Path(tmp) / "myproject"
        project_dir.mkdir()
        ouro_dir = project_dir / ".ouroboros"
        ouro_dir.mkdir()
        db_path = ouro_dir / "ouroboros.db"

        # Use the actual temp path as project_path so filtering works
        proj_path = str(project_dir)

        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                project_path TEXT NOT NULL,
                status TEXT DEFAULT 'completed',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE session_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                phase TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)

        # Old session for this project
        conn.execute(
            "INSERT INTO sessions (id, project_path, status, created_at) VALUES (?, ?, ?, ?)",
            ("old-session", proj_path, "completed", "2026-01-01 10:00:00"),
        )
        conn.executemany(
            "INSERT INTO session_artifacts (session_id, phase, content) VALUES (?, ?, ?)",
            [
                ("old-session", "interview", "Old interview content for project."),
                ("old-session", "seed", "Old seed content for project."),
            ],
        )

        # Latest session for this project (should be auto-selected)
        conn.execute(
            "INSERT INTO sessions (id, project_path, status, created_at) VALUES (?, ?, ?, ?)",
            ("latest-session", proj_path, "completed", "2026-03-15 10:00:00"),
        )
        conn.executemany(
            "INSERT INTO session_artifacts (session_id, phase, content) VALUES (?, ?, ?)",
            [
                (
                    "latest-session",
                    "interview",
                    "Latest interview content for the project requirements.",
                ),
                ("latest-session", "seed", "Latest seed with goal and constraints for building."),
                ("latest-session", "run", "Latest run execution log with steps performed."),
                ("latest-session", "evaluate", "Latest evaluation results and quality assessment."),
            ],
        )

        # Session for a different project (should NOT be selected)
        conn.execute(
            "INSERT INTO sessions (id, project_path, status, created_at) VALUES (?, ?, ?, ?)",
            ("other-project-session", "/other/project", "completed", "2026-03-16 10:00:00"),
        )
        conn.executemany(
            "INSERT INTO session_artifacts (session_id, phase, content) VALUES (?, ?, ?)",
            [
                ("other-project-session", "interview", "Other project interview content."),
                ("other-project-session", "seed", "Other project seed specification."),
            ],
        )

        conn.commit()
        conn.close()

        yield {
            "project_dir": proj_path,
            "db_path": str(db_path),
        }


class TestAutoSelectLatestSession:
    """Tests that store_session auto-selects the latest session by git root."""

    def test_no_params_uses_git_root_and_selects_latest(self, db_session, ouroboros_db_dir):
        """Calling store_session() with no params auto-detects git root
        and selects the latest completed session for that project."""
        project_dir = ouroboros_db_dir["project_dir"]

        # Mock git root detection to return our temp project dir
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=project_dir,
        ):
            # Mock find_ouroboros_db to find our test DB
            with patch(
                "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                return_value=Path(ouroboros_db_dir["db_path"]),
            ):
                result = handle_store_session(
                    db_session,
                    # No project_path, no session_id, no artifacts
                    skip_embedding=True,
                )
                db_session.commit()

        assert result["success"] is True
        assert result["session_id"] == "latest-session"
        assert result["project_path"] == project_dir
        assert result["total_chunks"] > 0
        # All 4 phases should be stored from latest-session
        assert "interview" in result["phases_stored"]
        assert "seed" in result["phases_stored"]
        assert "run" in result["phases_stored"]
        assert "evaluate" in result["phases_stored"]

    def test_auto_select_filters_by_project_path(self, db_session, ouroboros_db_dir):
        """Auto-select only considers sessions for the detected git root,
        not sessions from other projects."""
        project_dir = ouroboros_db_dir["project_dir"]

        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=project_dir,
        ):
            with patch(
                "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                return_value=Path(ouroboros_db_dir["db_path"]),
            ):
                result = handle_store_session(
                    db_session,
                    skip_embedding=True,
                )
                db_session.commit()

        # Should NOT select 'other-project-session' even though it's newer
        assert result["session_id"] == "latest-session"
        assert result["session_id"] != "other-project-session"

    def test_auto_select_stores_correct_content(self, db_session, ouroboros_db_dir):
        """Verifies the actual Memory records contain content from the
        latest session, not older ones."""
        project_dir = ouroboros_db_dir["project_dir"]

        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=project_dir,
        ):
            with patch(
                "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                return_value=Path(ouroboros_db_dir["db_path"]),
            ):
                handle_store_session(
                    db_session,
                    skip_embedding=True,
                )
                db_session.commit()

        # Check Memory rows in our memory DB
        memories = db_session.query(Memory).filter(Memory.session_id == "latest-session").all()
        assert len(memories) > 0

        # Verify content comes from the latest session, not old
        all_content = " ".join(m.content for m in memories)
        assert "Latest" in all_content
        assert "Old" not in all_content

        # Check all 4 types are present
        types_found = {m.type for m in memories}
        assert MemoryType.INTERVIEW in types_found
        assert MemoryType.SEED in types_found
        assert MemoryType.RUN in types_found
        assert MemoryType.EVALUATE in types_found


class TestAutoSelectProjectPathResolution:
    """Tests for project path resolution in auto-select mode."""

    def test_resolve_project_path_prefers_git_root(self):
        """_resolve_project_path prefers git root over cwd."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value="/detected/git/root",
        ):
            result = _resolve_project_path(None)
            assert result == "/detected/git/root"

    def test_resolve_project_path_falls_back_to_cwd(self):
        """When git root is unavailable, falls back to cwd."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=None,
        ):
            result = _resolve_project_path(None)
            assert result == os.path.abspath(os.getcwd())

    def test_explicit_project_path_overrides_git_root(self):
        """Explicit project_path takes precedence over git root detection."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value="/should/not/be/used",
        ) as mock_detect:
            result = _resolve_project_path("/explicit/path")
            assert result == "/explicit/path"
            # Git root detection should NOT be called
            mock_detect.assert_not_called()

    def test_relative_explicit_path_made_absolute(self):
        """Explicit relative paths are resolved to absolute."""
        result = _resolve_project_path("relative/path")
        assert os.path.isabs(result)
        assert result.endswith("relative/path")


class TestAutoSelectIdempotency:
    """Tests that repeated auto-select calls are idempotent."""

    def test_second_autoselect_skips_already_stored(self, db_session, ouroboros_db_dir):
        """Calling store_session() twice without params skips on second call."""
        project_dir = ouroboros_db_dir["project_dir"]

        def do_store():
            with patch(
                "ouroboros_memory.tools.store_session.detect_git_root",
                return_value=project_dir,
            ):
                with patch(
                    "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                    return_value=Path(ouroboros_db_dir["db_path"]),
                ):
                    result = handle_store_session(
                        db_session,
                        skip_embedding=True,
                    )
                    db_session.commit()
                    return result

        # First call stores everything
        result1 = do_store()
        assert result1["success"] is True
        assert result1["total_chunks"] > 0
        assert result1["phases_skipped"] == []

        # Second call should skip all phases (already stored)
        result2 = do_store()
        assert result2["success"] is True
        assert result2["total_chunks"] == 0
        assert len(result2["phases_skipped"]) == 4
        assert "already fully stored" in result2["message"]


class TestAutoSelectEdgeCases:
    """Edge cases for auto-select behavior."""

    def test_no_ouroboros_db_returns_guidance(self, db_session):
        """When no Ouroboros DB exists, returns helpful guidance."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value="/some/project",
        ):
            result = handle_store_session(
                db_session,
                skip_embedding=True,
            )

        assert result["success"] is False
        assert "No Ouroboros session found" in result["message"]
        assert "artifacts" in result["message"]

    def test_no_git_root_uses_cwd(self, db_session):
        """When not in a git repo, falls back to cwd for project_path."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=None,
        ):
            result = handle_store_session(
                db_session,
                skip_embedding=True,
            )

        # Should use cwd as project_path
        assert result["project_path"] == os.path.abspath(os.getcwd())
        # Will fail to find Ouroboros DB but with correct project_path
        assert result["success"] is False

    def test_empty_ouroboros_db_returns_none(self, db_session):
        """When Ouroboros DB has no sessions, returns failure."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ouroboros.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript("""
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY,
                    project_path TEXT NOT NULL,
                    created_at TEXT
                );
                CREATE TABLE session_artifacts (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT,
                    phase TEXT,
                    content TEXT
                );
            """)
            conn.close()

            with patch(
                "ouroboros_memory.tools.store_session.detect_git_root",
                return_value="/empty/project",
            ):
                with patch(
                    "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                    return_value=db_path,
                ):
                    result = handle_store_session(
                        db_session,
                        skip_embedding=True,
                    )

            assert result["success"] is False

    def test_session_id_provided_skips_autoselect(self, db_session, ouroboros_db_dir):
        """When session_id is explicitly provided, it uses that session
        instead of auto-selecting the latest."""
        project_dir = ouroboros_db_dir["project_dir"]

        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=project_dir,
        ):
            with patch(
                "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                return_value=Path(ouroboros_db_dir["db_path"]),
            ):
                result = handle_store_session(
                    db_session,
                    session_id="old-session",
                    skip_embedding=True,
                )
                db_session.commit()

        # Should store old-session, not latest-session
        assert result["session_id"] == "old-session"
        assert result["success"] is True
        # old-session only has interview and seed
        assert "interview" in result["phases_stored"]
        assert "seed" in result["phases_stored"]
        assert "run" not in result["phases_stored"]
        assert "evaluate" not in result["phases_stored"]

    def test_project_path_stored_in_memory_records(self, db_session, ouroboros_db_dir):
        """Memory records use the resolved git root as project_path."""
        project_dir = ouroboros_db_dir["project_dir"]

        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=project_dir,
        ):
            with patch(
                "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
                return_value=Path(ouroboros_db_dir["db_path"]),
            ):
                handle_store_session(
                    db_session,
                    skip_embedding=True,
                )
                db_session.commit()

        memories = db_session.query(Memory).all()
        assert len(memories) > 0
        for mem in memories:
            assert mem.project_path == project_dir
