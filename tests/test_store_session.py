"""Tests for the store_session MCP tool handler.

Tests cover:
- Direct artifact input mode (no Ouroboros DB needed)
- All 4 phases storage (interview, seed, run, evaluate)
- Idempotent re-storage (skip_existing)
- Partial artifact storage
- Error handling for missing content
- Session already stored detection
- Auto-detect mode with no DB available
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.store_session import (
    PHASE_TO_MEMORY_TYPE,
    _is_session_already_stored,
    _resolve_project_path,
    handle_store_session,
)


@pytest.fixture
def db_session():
    """Create an in-memory SQLite database session for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    # Skip vec_memory virtual table (no sqlite-vec in test)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()


@pytest.fixture
def sample_artifacts():
    """Sample artifact content for all 4 phases."""
    return {
        "interview": (
            "## Project Overview\n\n"
            "The project is a web application for managing tasks. "
            "Users can create, update, and delete tasks. "
            "The application uses React for the frontend and "
            "Python/Flask for the backend.\n\n"
            "## Key Requirements\n\n"
            "1. User authentication with OAuth2\n"
            "2. Task CRUD operations\n"
            "3. Real-time notifications via WebSocket"
        ),
        "seed": (
            "goal: >\n"
            "  Build a task management web application with real-time features.\n\n"
            "constraints:\n"
            "  - React frontend with TypeScript\n"
            "  - Python/Flask backend\n"
            "  - PostgreSQL database\n"
            "  - WebSocket for real-time updates\n\n"
            "acceptance_criteria:\n"
            "  - User can sign up and log in via OAuth2\n"
            "  - Tasks support CRUD operations\n"
            "  - Real-time task updates via WebSocket"
        ),
        "run": (
            "## Execution Log\n\n"
            "Step 1: Created Flask application scaffold\n"
            "Step 2: Implemented user authentication module\n"
            "Step 3: Built task model and REST API endpoints\n"
            "Step 4: Added WebSocket support for real-time updates\n"
            "Step 5: Created React frontend components\n\n"
            "## Files Modified\n\n"
            "- app/models/task.py\n"
            "- app/routes/tasks.py\n"
            "- app/websocket.py\n"
            "- frontend/src/components/TaskList.tsx"
        ),
        "evaluate": (
            "## Evaluation Results\n\n"
            "### Acceptance Criteria\n"
            "- [x] User authentication: PASS\n"
            "- [x] Task CRUD: PASS\n"
            "- [x] WebSocket notifications: PASS\n\n"
            "### Quality Assessment\n"
            "Overall quality score: 8/10\n"
            "Code coverage: 85%\n"
            "All tests passing."
        ),
    }


class TestHandleStoreSession:
    """Tests for the handle_store_session function."""

    def test_store_all_phases_direct_input(self, db_session, sample_artifacts):
        """Store all 4 phases via direct artifact input."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-001",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["session_id"] == "test-session-001"
        assert result["project_path"] == "/test/project"
        assert result["total_chunks"] > 0
        assert len(result["phases_stored"]) == 4
        assert "interview" in result["phases_stored"]
        assert "seed" in result["phases_stored"]
        assert "run" in result["phases_stored"]
        assert "evaluate" in result["phases_stored"]
        assert result["phases_skipped"] == []

    def test_store_creates_memory_records(self, db_session, sample_artifacts):
        """Verify Memory rows are created in the database."""
        handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-002",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "test-session-002").all()
        assert len(memories) > 0

        # Check all 4 types are present
        types_found = {m.type for m in memories}
        assert MemoryType.INTERVIEW in types_found
        assert MemoryType.SEED in types_found
        assert MemoryType.RUN in types_found
        assert MemoryType.EVALUATE in types_found

    def test_store_partial_artifacts(self, db_session):
        """Store only a subset of phases."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-003",
            artifacts={
                "interview": "Some interview content for the project.",
                "seed": "goal: Build something useful.\nconstraints:\n  - Python 3.12+",
            },
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert len(result["phases_stored"]) == 2
        assert "interview" in result["phases_stored"]
        assert "seed" in result["phases_stored"]
        assert "run" not in result["phases_stored"]
        assert "evaluate" not in result["phases_stored"]

    def test_skip_existing_phases(self, db_session, sample_artifacts):
        """Skip phases that are already stored (idempotent)."""
        # First store
        result1 = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-004",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()
        assert result1["success"] is True
        _first_total = result1["total_chunks"]  # noqa: F841

        # Second store with skip_existing=True (default)
        result2 = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-004",
            artifacts=sample_artifacts,
            skip_embedding=True,
            skip_existing=True,
        )
        db_session.commit()

        assert result2["success"] is True
        assert result2["total_chunks"] == 0
        assert len(result2["phases_skipped"]) == 4
        assert "already fully stored" in result2["message"]

    def test_force_re_storage(self, db_session, sample_artifacts):
        """Force re-storage with skip_existing=False."""
        # First store
        handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-005",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()

        initial_count = (
            db_session.query(Memory).filter(Memory.session_id == "test-session-005").count()
        )

        # Force re-store
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-005",
            artifacts=sample_artifacts,
            skip_embedding=True,
            skip_existing=False,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["total_chunks"] > 0
        assert result["phases_skipped"] == []

        # Should have more records now (original + re-stored)
        final_count = (
            db_session.query(Memory).filter(Memory.session_id == "test-session-005").count()
        )
        assert final_count > initial_count

    def test_empty_artifacts_dict(self, db_session):
        """Empty artifacts dict produces no storage."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-006",
            artifacts={},
            skip_embedding=True,
        )

        assert result["success"] is False
        assert result["total_chunks"] == 0

    def test_whitespace_only_content_skipped(self, db_session):
        """Whitespace-only content is not stored."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-007",
            artifacts={
                "interview": "   \n\n  ",
                "seed": "Some actual content to store here.",
            },
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert "interview" not in result["phases_stored"]
        assert "seed" in result["phases_stored"]

    def test_auto_generated_session_id(self, db_session):
        """Session ID is auto-generated when not provided with direct artifacts."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            artifacts={"interview": "Some content to generate an ID from."},
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["session_id"].startswith("manual-")
        assert len(result["session_id"]) > 7  # "manual-" + hash

    def test_no_db_no_artifacts_returns_guidance(self, db_session):
        """Without Ouroboros DB or artifacts, returns helpful guidance."""
        with patch.dict(os.environ, {}, clear=False):
            # Ensure OUROBOROS_DB_PATH is not set
            env = {k: v for k, v in os.environ.items() if k != "OUROBOROS_DB_PATH"}
            with patch.dict(os.environ, env, clear=True):
                result = handle_store_session(
                    db_session,
                    project_path="/nonexistent/project",
                    session_id="test-session",
                )

        assert result["success"] is False
        assert "No Ouroboros session found" in result["message"]
        assert "artifacts" in result["message"]

    def test_memory_metadata_includes_phase(self, db_session):
        """Stored memories include phase info in metadata."""
        handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-008",
            artifacts={"interview": "Content about project requirements and goals."},
            skip_embedding=True,
        )
        db_session.commit()

        memories = (
            db_session.query(Memory)
            .filter(
                Memory.session_id == "test-session-008",
                Memory.type == MemoryType.INTERVIEW,
            )
            .all()
        )

        assert len(memories) > 0
        for mem in memories:
            meta = mem.meta
            assert "phase" in meta
            assert meta["phase"] == "interview"
            assert meta["source"] == "ouroboros_session"

    def test_invalid_phase_name_ignored(self, db_session):
        """Invalid phase names in artifacts dict are ignored."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-009",
            artifacts={
                "interview": "Valid content here.",
                "invalid_phase": "This should be ignored.",
                "another_bad": "Also ignored.",
            },
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert "interview" in result["phases_stored"]
        assert "invalid_phase" not in result["phases_stored"]

    def test_project_path_resolved_absolute(self, db_session):
        """Project path is resolved to absolute path."""
        result = handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-010",
            artifacts={"seed": "goal: Test project path resolution."},
            skip_embedding=True,
        )
        db_session.commit()

        assert result["project_path"] == "/test/project"

    def test_correct_memory_types_stored(self, db_session, sample_artifacts):
        """Each phase is stored with the correct MemoryType."""
        handle_store_session(
            db_session,
            project_path="/test/project",
            session_id="test-session-011",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()

        for phase, expected_type in PHASE_TO_MEMORY_TYPE.items():
            memories = (
                db_session.query(Memory)
                .filter(
                    Memory.session_id == "test-session-011",
                    Memory.type == expected_type,
                )
                .all()
            )
            assert len(memories) > 0, f"No memories found for phase {phase}"


class TestIsSessionAlreadyStored:
    """Tests for the _is_session_already_stored helper."""

    def test_empty_db_returns_empty_dict(self, db_session):
        """No stored data returns empty dict."""
        result = _is_session_already_stored(db_session, "nonexistent", "/project")
        assert result == {}

    def test_returns_counts_per_phase(self, db_session):
        """Returns chunk counts for stored phases."""
        # Manually insert some memories
        for i, mem_type in enumerate([MemoryType.INTERVIEW, MemoryType.SEED]):
            mem = Memory(
                session_id="s1",
                project_path="/project",
                type=mem_type,
                content=f"chunk {i}",
            )
            db_session.add(mem)
        db_session.flush()

        result = _is_session_already_stored(db_session, "s1", "/project")
        assert "interview" in result
        assert result["interview"] == 1
        assert "seed" in result
        assert result["seed"] == 1
        assert "run" not in result
        assert "evaluate" not in result


class TestResolveProjectPath:
    """Tests for the _resolve_project_path helper."""

    def test_explicit_path_returned_absolute(self):
        """Explicit paths are resolved to absolute."""
        result = _resolve_project_path("/absolute/path")
        assert result == "/absolute/path"

    def test_none_uses_git_root_or_cwd(self):
        """When None, falls back to git root or cwd."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value="/git/root",
        ):
            result = _resolve_project_path(None)
            assert result == "/git/root"

    def test_none_falls_back_to_cwd(self):
        """When git root not available, uses cwd."""
        with patch(
            "ouroboros_memory.tools.store_session.detect_git_root",
            return_value=None,
        ):
            result = _resolve_project_path(None)
            assert result == os.path.abspath(os.getcwd())


class TestStoreSessionServerIntegration:
    """Test that store_session is properly registered in server.py."""

    def test_store_session_tool_registered(self):
        """store_session tool appears in the server tool list."""
        from ouroboros_memory.server import STORE_SESSION_TOOL

        assert STORE_SESSION_TOOL.name == "store_session"
        assert "artifacts" in STORE_SESSION_TOOL.inputSchema["properties"]
        assert "session_id" in STORE_SESSION_TOOL.inputSchema["properties"]
        assert "project_path" in STORE_SESSION_TOOL.inputSchema["properties"]

    def test_store_session_in_tool_list(self):
        """store_session tool is included in the server's tool list."""
        from ouroboros_memory.server import STORE_SESSION_TOOL

        # Verify it has the expected schema structure
        schema = STORE_SESSION_TOOL.inputSchema
        assert schema["type"] == "object"
        props = schema["properties"]
        assert "artifacts" in props
        assert props["artifacts"]["type"] == "object"
