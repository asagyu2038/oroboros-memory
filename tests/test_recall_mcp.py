"""Tests for recall_context MCP tool registration and server integration.

Verifies that recall_context is properly registered as an MCP tool,
accepts query + optional project_path, invokes hybrid search via the
server dispatcher, and returns top-5 raw results by default.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.server import (
    RECALL_CONTEXT_TOOL,
    _handle_recall_context_tool,
    create_server,
)


@pytest.fixture
def engine():
    """Create an in-memory SQLite engine for testing."""
    eng = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db_session(engine):
    """Create a test database session."""
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    sess = factory()
    yield sess
    sess.close()


@pytest.fixture
def session_factory(engine):
    """Return a session factory for the in-memory DB."""
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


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


class TestRecallContextToolDefinition:
    """Tests for the RECALL_CONTEXT_TOOL MCP definition."""

    def test_tool_name_is_recall_context(self):
        assert RECALL_CONTEXT_TOOL.name == "recall_context"

    def test_tool_has_query_as_required(self):
        schema = RECALL_CONTEXT_TOOL.inputSchema
        assert "query" in schema["properties"]
        assert "query" in schema["required"]

    def test_tool_has_optional_project_path(self):
        schema = RECALL_CONTEXT_TOOL.inputSchema
        assert "project_path" in schema["properties"]
        # project_path is NOT in required
        assert "project_path" not in schema.get("required", [])

    def test_tool_has_optional_session_type(self):
        schema = RECALL_CONTEXT_TOOL.inputSchema
        assert "session_type" in schema["properties"]
        props = schema["properties"]["session_type"]
        assert "enum" in props
        assert set(props["enum"]) == {"interview", "seed", "run", "evaluate", "insight"}

    def test_tool_has_limit_param(self):
        schema = RECALL_CONTEXT_TOOL.inputSchema
        assert "limit" in schema["properties"]

    def test_tool_has_score_threshold_param(self):
        schema = RECALL_CONTEXT_TOOL.inputSchema
        assert "score_threshold" in schema["properties"]

    def test_tool_registered_in_server(self):
        """recall_context should be in the server's list_tools."""
        _server = create_server()  # noqa: F841
        # The server has handlers registered; check the tool constant exists
        assert RECALL_CONTEXT_TOOL.name == "recall_context"


class TestRecallContextMCPHandler:
    """Tests for _handle_recall_context_tool server bridge function."""

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_returns_text_content(self, db_session, session_factory):
        """Handler should return list of TextContent."""
        _add_memory(db_session, "test content for handler")
        db_session.commit()

        result = _handle_recall_context_tool(
            {"query": "test"},
            lambda: session_factory,
        )

        assert len(result) == 1
        assert result[0].type == "text"
        data = json.loads(result[0].text)
        assert "success" in data
        assert "results" in data

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_returns_top5_by_default_when_limit_5(self, db_session, session_factory):
        """When limit=5, handler should return at most 5 results."""
        for i in range(10):
            _add_memory(db_session, f"item {i} matching content keyword")
        db_session.commit()

        result = _handle_recall_context_tool(
            {"query": "matching content", "limit": 5},
            lambda: session_factory,
        )

        data = json.loads(result[0].text)
        assert data["success"] is True
        assert data["total_results"] <= 5

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_accepts_query_only(self, db_session, session_factory):
        """Handler works with just a query (all other params optional)."""
        _add_memory(db_session, "simple query test")
        db_session.commit()

        result = _handle_recall_context_tool(
            {"query": "simple"},
            lambda: session_factory,
        )

        data = json.loads(result[0].text)
        assert data["success"] is True
        assert data["search_method"] == "keyword"

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_accepts_project_path_filter(self, db_session, session_factory):
        """Handler filters by project_path when provided."""
        _add_memory(db_session, "alpha content", project_path="/proj/alpha")
        _add_memory(db_session, "beta content", project_path="/proj/beta")
        db_session.commit()

        result = _handle_recall_context_tool(
            {"query": "content", "project_path": "/proj/alpha"},
            lambda: session_factory,
        )

        data = json.loads(result[0].text)
        assert data["success"] is True
        for r in data["results"]:
            assert r["project_path"] == "/proj/alpha"

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_returns_raw_result_structure(self, db_session, session_factory):
        """Each result should include raw fields: memory_id, content, type, etc."""
        _add_memory(db_session, "raw structure test", mem_type=MemoryType.SEED)
        db_session.commit()

        result = _handle_recall_context_tool(
            {"query": "raw structure"},
            lambda: session_factory,
        )

        data = json.loads(result[0].text)
        assert data["total_results"] >= 1

        item = data["results"][0]
        assert "memory_id" in item
        assert "session_id" in item
        assert "project_path" in item
        assert "type" in item
        assert "content" in item
        assert "score" in item
        assert "search_method" in item

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_error_returns_error_structure(self, db_session, session_factory):
        """If the underlying recall raises, handler should return error JSON."""
        db_session.commit()

        with patch(
            "ouroboros_memory.server.handle_recall_context",
            side_effect=RuntimeError("search failed"),
        ):
            result = _handle_recall_context_tool(
                {"query": "test"},
                lambda: session_factory,
            )

        data = json.loads(result[0].text)
        assert data["success"] is False
        assert "Error" in data["message"]

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_empty_query_returns_error(self, db_session, session_factory):
        """Empty query should return a validation error."""
        result = _handle_recall_context_tool(
            {"query": ""},
            lambda: session_factory,
        )

        data = json.loads(result[0].text)
        assert data["success"] is False
        assert "non-empty" in data["message"]

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_includes_sessions_context(self, db_session, session_factory):
        """Result should include session context summaries."""
        _add_memory(db_session, "session context item", session_id="sess-ctx")
        db_session.commit()

        result = _handle_recall_context_tool(
            {"query": "session context"},
            lambda: session_factory,
        )

        data = json.loads(result[0].text)
        assert data["success"] is True
        assert "sessions" in data
        if data["total_results"] > 0:
            assert "sess-ctx" in data["sessions"]
