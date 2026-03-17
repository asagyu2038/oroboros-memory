"""Tests for recall_context chunk-level semantic search.

Tests the recall tool handler with keyword fallback (no Voyage AI key needed),
vector search path with mocked embeddings, session context building,
and input validation.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.recall import (
    HYBRID_SEARCH_DEFAULT_LIMIT,
    _build_session_context,
    _fallback_keyword_search,
    _serialize_embedding,
    handle_recall_context,
    hybrid_search,
    recall_context,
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


def _add_memory(
    session: Session,
    content: str,
    session_id: str = "sess-001",
    project_path: str = "/proj/test",
    mem_type: MemoryType = MemoryType.RUN,
    embedding: list[float] | None = None,
    metadata: dict | None = None,
) -> Memory:
    """Helper to add a memory record."""
    mem = Memory(
        session_id=session_id,
        project_path=project_path,
        type=mem_type,
        content=content,
    )
    if embedding is not None:
        mem.embedding_vector = embedding
    if metadata is not None:
        mem.meta = metadata
    session.add(mem)
    session.flush()
    return mem


class TestRecallContextInputValidation:
    """Tests for input validation in recall_context."""

    def test_empty_query_returns_error(self, session: Session):
        """Empty query string should return an error."""
        result = recall_context(session, "")
        assert result["success"] is False
        assert "non-empty" in result["message"]
        assert result["total_results"] == 0

    def test_whitespace_query_returns_error(self, session: Session):
        """Whitespace-only query should return an error."""
        result = recall_context(session, "   ")
        assert result["success"] is False

    def test_invalid_session_type_returns_error(self, session: Session):
        """Invalid session_type should return an error with valid types."""
        result = recall_context(session, "test query", session_type="invalid")
        assert result["success"] is False
        assert "Invalid session_type" in result["message"]
        assert "interview" in result["message"]

    def test_limit_clamped_to_valid_range(self, session: Session):
        """Limit values are clamped to 1–100."""
        _add_memory(session, "test content")

        # limit=0 should become limit=1
        result = recall_context(session, "test", limit=0)
        assert result["success"] is True

        # limit=500 should become limit=100
        result = recall_context(session, "test", limit=500)
        assert result["success"] is True


class TestKeywordFallbackSearch:
    """Tests for keyword-based fallback search."""

    def test_keyword_search_finds_matching_content(self, session: Session):
        """Keyword search should find memories containing query terms."""
        _add_memory(session, "database migration strategy for PostgreSQL")
        _add_memory(session, "authentication flow using OAuth2")
        _add_memory(session, "database schema design patterns")

        results = _fallback_keyword_search(session, "database")
        assert len(results) == 2
        assert all("database" in r["content"].lower() for r in results)

    def test_keyword_search_returns_correct_fields(self, session: Session):
        """Each result should have all required fields."""
        _add_memory(session, "test content here", session_id="sess-42")

        results = _fallback_keyword_search(session, "test")
        assert len(results) == 1

        result = results[0]
        assert "memory_id" in result
        assert result["session_id"] == "sess-42"
        assert result["project_path"] == "/proj/test"
        assert result["content"] == "test content here"
        assert result["search_method"] == "keyword"
        assert result["score"] is None  # No similarity score for keyword

    def test_keyword_search_filters_by_project(self, session: Session):
        """Project path filter should scope keyword search."""
        _add_memory(session, "deployment guide", project_path="/proj/a")
        _add_memory(session, "deployment steps", project_path="/proj/b")

        results = _fallback_keyword_search(session, "deployment", project_path="/proj/a")
        assert len(results) == 1
        assert results[0]["project_path"] == "/proj/a"

    def test_keyword_search_filters_by_type(self, session: Session):
        """Session type filter should scope keyword search."""
        _add_memory(session, "test content", mem_type=MemoryType.INTERVIEW)
        _add_memory(session, "test content", mem_type=MemoryType.RUN)

        results = _fallback_keyword_search(session, "test", session_type="interview")
        assert len(results) == 1
        assert results[0]["type"] == "interview"

    def test_keyword_search_respects_limit(self, session: Session):
        """Keyword search should respect the limit parameter."""
        for i in range(10):
            _add_memory(session, f"item {i} matching query")

        results = _fallback_keyword_search(session, "matching", limit=3)
        assert len(results) == 3

    def test_keyword_search_no_matches(self, session: Session):
        """No matches should return empty results."""
        _add_memory(session, "unrelated content about cats")

        results = _fallback_keyword_search(session, "xyznonexistent")
        assert len(results) == 0

    def test_keyword_search_multiple_keywords_or(self, session: Session):
        """Multiple keywords should match with OR logic."""
        _add_memory(session, "database migration")
        _add_memory(session, "authentication flow")
        _add_memory(session, "unrelated topic")

        results = _fallback_keyword_search(session, "database authentication")
        assert len(results) == 2


class TestRecallContextWithKeywordFallback:
    """Tests for recall_context using keyword fallback (no VOYAGE_API_KEY)."""

    @patch.dict("os.environ", {}, clear=True)
    def test_falls_back_to_keyword_without_api_key(self, session: Session):
        """Without VOYAGE_API_KEY, should use keyword search."""
        _add_memory(session, "API endpoint for user authentication")

        result = recall_context(session, "authentication")

        assert result["success"] is True
        assert result["search_method"] == "keyword"
        assert result["total_results"] >= 1
        assert result["results"][0]["search_method"] == "keyword"

    @patch.dict("os.environ", {}, clear=True)
    def test_returns_session_context(self, session: Session):
        """Results should include parent session context."""
        _add_memory(
            session,
            "chunk about API design",
            session_id="sess-context",
            mem_type=MemoryType.INTERVIEW,
        )
        _add_memory(
            session,
            "another chunk about seed spec",
            session_id="sess-context",
            mem_type=MemoryType.SEED,
        )

        result = recall_context(session, "API design")

        assert result["success"] is True
        assert "sess-context" in result["sessions"]

        session_ctx = result["sessions"]["sess-context"]
        assert session_ctx["session_id"] == "sess-context"
        assert session_ctx["total_chunks"] == 2
        assert "interview" in session_ctx["types"]
        assert "seed" in session_ctx["types"]
        assert session_ctx["chunks_in_results"] >= 1

    @patch.dict("os.environ", {}, clear=True)
    def test_empty_results_message(self, session: Session):
        """Empty results should have a descriptive message."""
        result = recall_context(
            session,
            "nonexistent query xyz",
            project_path="/proj/missing",
        )

        assert result["success"] is True
        assert result["total_results"] == 0
        assert "No matching" in result["message"]
        assert "/proj/missing" in result["message"]

    @patch.dict("os.environ", {}, clear=True)
    def test_project_filter_applied(self, session: Session):
        """Project filter narrows results."""
        _add_memory(session, "deploy script", project_path="/proj/a")
        _add_memory(session, "deploy config", project_path="/proj/b")

        result = recall_context(session, "deploy", project_path="/proj/a")

        assert result["success"] is True
        assert all(r["project_path"] == "/proj/a" for r in result["results"])

    @patch.dict("os.environ", {}, clear=True)
    def test_type_filter_applied(self, session: Session):
        """Type filter narrows results."""
        _add_memory(session, "evaluation result", mem_type=MemoryType.EVALUATE)
        _add_memory(session, "evaluation metric", mem_type=MemoryType.RUN)

        result = recall_context(session, "evaluation", session_type="evaluate")

        assert result["success"] is True
        assert all(r["type"] == "evaluate" for r in result["results"])


class TestBuildSessionContext:
    """Tests for _build_session_context helper."""

    def test_empty_results_returns_empty_dict(self, session: Session):
        """No results should produce empty sessions dict."""
        result = _build_session_context(session, [])
        assert result == {}

    def test_builds_context_for_single_session(self, session: Session):
        """Session context includes type summary and chunk counts."""
        mem1 = _add_memory(session, "chunk 1", session_id="s1", mem_type=MemoryType.INTERVIEW)
        mem2 = _add_memory(session, "chunk 2", session_id="s1", mem_type=MemoryType.SEED)

        fake_results = [
            {"session_id": "s1", "memory_id": mem1.id},
            {"session_id": "s1", "memory_id": mem2.id},
        ]

        ctx = _build_session_context(session, fake_results)

        assert "s1" in ctx
        assert ctx["s1"]["total_chunks"] == 2
        assert ctx["s1"]["chunks_in_results"] == 2
        assert "interview" in ctx["s1"]["types"]
        assert "seed" in ctx["s1"]["types"]

    def test_builds_context_for_multiple_sessions(self, session: Session):
        """Multiple sessions in results get separate context entries."""
        _add_memory(session, "a1", session_id="sa")
        _add_memory(session, "b1", session_id="sb")

        fake_results = [
            {"session_id": "sa"},
            {"session_id": "sb"},
        ]

        ctx = _build_session_context(session, fake_results)

        assert len(ctx) == 2
        assert "sa" in ctx
        assert "sb" in ctx


class TestSerializeEmbedding:
    """Tests for embedding serialization to binary format."""

    def test_serialize_returns_bytes(self):
        """Serialized embedding should be bytes."""
        vec = [1.0, 2.0, 3.0]
        result = _serialize_embedding(vec)
        assert isinstance(result, bytes)

    def test_serialize_correct_length(self):
        """Serialized length should be 4 bytes per float."""
        vec = [0.1] * 1024
        result = _serialize_embedding(vec)
        assert len(result) == 1024 * 4

    def test_serialize_roundtrip(self):
        """Serialize then deserialize should produce the same values."""
        import struct

        vec = [0.1, 0.5, -0.3, 1.0]
        blob = _serialize_embedding(vec)
        restored = list(struct.unpack(f"<{len(vec)}f", blob))
        assert restored == pytest.approx(vec, abs=1e-6)


class TestHandleRecallContext:
    """Tests for the MCP tool handler wrapper."""

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_delegates_to_recall_context(self, session: Session):
        """handle_recall_context should delegate to recall_context."""
        _add_memory(session, "testing handler delegation")

        result = handle_recall_context(
            session,
            query="testing",
        )

        assert result["success"] is True
        assert isinstance(result["results"], list)
        assert isinstance(result["sessions"], dict)

    @patch.dict("os.environ", {}, clear=True)
    def test_handler_passes_all_params(self, session: Session):
        """All parameters should be forwarded correctly."""
        _add_memory(
            session,
            "specific content",
            project_path="/my/proj",
            mem_type=MemoryType.SEED,
        )

        result = handle_recall_context(
            session,
            query="specific",
            project_path="/my/proj",
            session_type="seed",
            limit=5,
            score_threshold=0.0,
        )

        assert result["success"] is True


class TestVectorSearchPath:
    """Tests for the vector search code path using mocked embeddings."""

    @patch("ouroboros_memory.tools.recall.embed_query")
    def test_vector_search_attempted_when_api_key_set(self, mock_embed, session: Session):
        """When embed_query returns a vector, vector search is attempted."""
        # Mock returns a fake embedding
        mock_embed.return_value = [0.1] * 1024

        _add_memory(session, "test vector search")

        # Vector search will fail (no vec_memory table in test), falls back
        result = recall_context(session, "test vector")

        mock_embed.assert_called_once_with("test vector")
        # Falls back to keyword because vec_memory table doesn't exist in test
        assert result["success"] is True
        assert result["search_method"] == "keyword"

    @patch("ouroboros_memory.tools.recall.embed_query")
    def test_embed_failure_falls_back_to_keyword(self, mock_embed, session: Session):
        """If embedding fails, should fall back to keyword search."""
        mock_embed.side_effect = RuntimeError("API error")

        _add_memory(session, "fallback content")

        result = recall_context(session, "fallback")

        assert result["success"] is True
        assert result["search_method"] == "keyword"
        assert result["total_results"] >= 1


class TestRecallContextResultStructure:
    """Tests for the result structure of recall_context."""

    @patch.dict("os.environ", {}, clear=True)
    def test_result_has_all_required_keys(self, session: Session):
        """Result dict should contain all required top-level keys."""
        _add_memory(session, "structure test")

        result = recall_context(session, "structure")

        assert "success" in result
        assert "results" in result
        assert "sessions" in result
        assert "total_results" in result
        assert "search_method" in result
        assert "message" in result

    @patch.dict("os.environ", {}, clear=True)
    def test_result_item_has_all_required_keys(self, session: Session):
        """Each result item should have all required fields."""
        _add_memory(session, "detailed result test")

        result = recall_context(session, "detailed")
        assert result["total_results"] >= 1

        item = result["results"][0]
        required_keys = {
            "memory_id",
            "session_id",
            "project_path",
            "type",
            "content",
            "metadata",
            "created_at",
            "score",
            "search_method",
        }
        assert required_keys.issubset(set(item.keys()))

    @patch.dict("os.environ", {}, clear=True)
    def test_session_context_has_all_required_keys(self, session: Session):
        """Session context entries should have all required fields."""
        _add_memory(session, "session context test", session_id="s-ctx")

        result = recall_context(session, "session context")
        assert "s-ctx" in result["sessions"]

        ctx = result["sessions"]["s-ctx"]
        required_keys = {
            "session_id",
            "total_chunks",
            "types",
            "project_paths",
            "earliest",
            "latest",
            "chunks_in_results",
        }
        assert required_keys.issubset(set(ctx.keys()))


class TestHybridSearch:
    """Tests for hybrid_search combining metadata filtering with semantic similarity."""

    def test_default_limit_is_5(self):
        """Hybrid search default limit constant should be 5."""
        assert HYBRID_SEARCH_DEFAULT_LIMIT == 5

    @patch.dict("os.environ", {}, clear=True)
    def test_returns_list_of_results(self, session: Session):
        """hybrid_search should return a list of result dicts."""
        _add_memory(session, "hybrid search test content")

        results = hybrid_search(session, "hybrid search")
        assert isinstance(results, list)
        assert len(results) >= 1

    @patch.dict("os.environ", {}, clear=True)
    def test_default_limit_caps_at_5(self, session: Session):
        """Without explicit limit, hybrid_search returns at most 5 results."""
        for i in range(10):
            _add_memory(session, f"item {i} relevant content")

        results = hybrid_search(session, "relevant content")
        assert len(results) <= 5

    @patch.dict("os.environ", {}, clear=True)
    def test_explicit_limit_overrides_default(self, session: Session):
        """Explicit limit should override the default of 5."""
        for i in range(10):
            _add_memory(session, f"item {i} matching data")

        results = hybrid_search(session, "matching data", limit=8)
        assert len(results) <= 8

    @patch.dict("os.environ", {}, clear=True)
    def test_filters_by_project_path_git_root(self, session: Session):
        """project_path filter scopes results to a single git root."""
        _add_memory(session, "frontend build setup", project_path="/repo/frontend")
        _add_memory(session, "backend build setup", project_path="/repo/backend")
        _add_memory(session, "frontend deploy config", project_path="/repo/frontend")

        results = hybrid_search(session, "build setup", project_path="/repo/frontend")
        assert len(results) >= 1
        assert all(r["project_path"] == "/repo/frontend" for r in results)

    @patch.dict("os.environ", {}, clear=True)
    def test_filters_by_session_type(self, session: Session):
        """session_type filter narrows results to a specific memory type."""
        _add_memory(session, "interview notes about API", mem_type=MemoryType.INTERVIEW)
        _add_memory(session, "seed spec about API", mem_type=MemoryType.SEED)
        _add_memory(session, "run output about API", mem_type=MemoryType.RUN)

        results = hybrid_search(session, "API", session_type="interview")
        assert len(results) >= 1
        assert all(r["type"] == "interview" for r in results)

    @patch.dict("os.environ", {}, clear=True)
    def test_combined_project_and_type_filter(self, session: Session):
        """Both project_path and session_type filters should apply together."""
        _add_memory(
            session,
            "deploy script review",
            project_path="/repo/a",
            mem_type=MemoryType.RUN,
        )
        _add_memory(
            session,
            "deploy script review",
            project_path="/repo/b",
            mem_type=MemoryType.RUN,
        )
        _add_memory(
            session,
            "deploy interview notes",
            project_path="/repo/a",
            mem_type=MemoryType.INTERVIEW,
        )

        results = hybrid_search(
            session,
            "deploy",
            project_path="/repo/a",
            session_type="run",
        )
        assert len(results) == 1
        assert results[0]["project_path"] == "/repo/a"
        assert results[0]["type"] == "run"

    @patch.dict("os.environ", {}, clear=True)
    def test_no_matches_returns_empty_list(self, session: Session):
        """When nothing matches, return an empty list."""
        _add_memory(session, "unrelated content about cats")

        results = hybrid_search(session, "xyznonexistent", project_path="/nonexistent/path")
        assert results == []

    @patch.dict("os.environ", {}, clear=True)
    def test_result_fields_present(self, session: Session):
        """Each result should contain all required fields."""
        _add_memory(
            session,
            "field check content",
            session_id="sess-fields",
            project_path="/proj/fields",
            mem_type=MemoryType.EVALUATE,
        )

        results = hybrid_search(session, "field check")
        assert len(results) >= 1

        item = results[0]
        required_keys = {
            "memory_id",
            "session_id",
            "project_path",
            "type",
            "content",
            "metadata",
            "created_at",
            "score",
            "search_method",
        }
        assert required_keys.issubset(set(item.keys()))
        assert item["session_id"] == "sess-fields"
        assert item["project_path"] == "/proj/fields"
        assert item["type"] == "evaluate"

    @patch.dict("os.environ", {}, clear=True)
    def test_keyword_fallback_when_no_api_key(self, session: Session):
        """Without VOYAGE_API_KEY, hybrid_search uses keyword fallback."""
        _add_memory(session, "keyword fallback content")

        results = hybrid_search(session, "keyword fallback")
        assert len(results) >= 1
        assert all(r["search_method"] == "keyword" for r in results)

    @patch("ouroboros_memory.tools.recall.embed_query")
    def test_falls_back_on_embed_failure(self, mock_embed, session: Session):
        """If embed_query raises, hybrid_search falls back to keyword."""
        mock_embed.side_effect = RuntimeError("API unreachable")
        _add_memory(session, "embed failure fallback content")

        results = hybrid_search(session, "embed failure fallback")
        assert len(results) >= 1
        assert all(r["search_method"] == "keyword" for r in results)

    @patch("ouroboros_memory.tools.recall.embed_query")
    def test_falls_back_on_vector_search_failure(self, mock_embed, session: Session):
        """If _vector_search raises (no vec_memory table), falls back to keyword."""
        mock_embed.return_value = [0.1] * 1024
        _add_memory(session, "vector failure fallback data")

        # In test DB there's no vec_memory table, so _vector_search will fail
        results = hybrid_search(session, "vector failure fallback")
        assert len(results) >= 1
        assert all(r["search_method"] == "keyword" for r in results)

    @patch.dict("os.environ", {}, clear=True)
    def test_limit_clamped_to_valid_range(self, session: Session):
        """Limit should be clamped between 1 and 100."""
        _add_memory(session, "clamp test content")

        # limit=0 should become 1
        results = hybrid_search(session, "clamp test", limit=0)
        assert len(results) <= 1

        # limit=500 should become 100
        results = hybrid_search(session, "clamp test", limit=500)
        assert len(results) <= 100

    @patch.dict("os.environ", {}, clear=True)
    def test_recall_context_delegates_to_hybrid_search(self, session: Session):
        """recall_context should use hybrid_search internally."""
        _add_memory(session, "delegation test content")

        result = recall_context(session, "delegation test")
        assert result["success"] is True
        # Verify it still works through the delegation
        assert result["total_results"] >= 1

    @patch.dict("os.environ", {}, clear=True)
    def test_multiple_projects_only_returns_filtered(self, session: Session):
        """With multiple projects, filtering isolates one git root's memories."""
        projects = ["/repo/alpha", "/repo/beta", "/repo/gamma"]
        for proj in projects:
            for i in range(3):
                _add_memory(
                    session,
                    f"migration strategy step {i} for project",
                    project_path=proj,
                    session_id=f"sess-{proj.split('/')[-1]}",
                )

        results = hybrid_search(session, "migration strategy", project_path="/repo/beta")
        assert len(results) >= 1
        assert all(r["project_path"] == "/repo/beta" for r in results)

    @patch.dict("os.environ", {}, clear=True)
    def test_results_from_different_sessions(self, session: Session):
        """hybrid_search can return results spanning multiple sessions."""
        _add_memory(
            session,
            "auth flow design",
            session_id="sess-1",
            project_path="/proj/x",
        )
        _add_memory(
            session,
            "auth token validation",
            session_id="sess-2",
            project_path="/proj/x",
        )

        results = hybrid_search(session, "auth", project_path="/proj/x")
        assert len(results) == 2
        session_ids = {r["session_id"] for r in results}
        assert session_ids == {"sess-1", "sess-2"}


class TestTypeFilterAllTypes:
    """AC 4: recall_context supports type filter for all 5 memory types."""

    @pytest.fixture(autouse=True)
    def _seed_all_types(self, session: Session):
        """Seed one memory of each type with a common keyword."""
        for mtype in MemoryType:
            _add_memory(
                session,
                f"shared keyword content for {mtype.value} phase",
                mem_type=mtype,
                session_id=f"sess-{mtype.value}",
            )

    @pytest.mark.parametrize(
        "type_filter",
        ["interview", "seed", "run", "evaluate", "insight"],
    )
    @patch.dict("os.environ", {}, clear=True)
    def test_recall_context_filters_single_type(self, session: Session, type_filter: str):
        """recall_context with session_type returns only that type."""
        result = recall_context(session, "shared keyword", session_type=type_filter)

        assert result["success"] is True
        assert result["total_results"] >= 1
        for r in result["results"]:
            assert r["type"] == type_filter, f"Expected type '{type_filter}', got '{r['type']}'"

    @pytest.mark.parametrize(
        "type_filter",
        ["interview", "seed", "run", "evaluate", "insight"],
    )
    @patch.dict("os.environ", {}, clear=True)
    def test_hybrid_search_filters_single_type(self, session: Session, type_filter: str):
        """hybrid_search with session_type returns only that type."""
        results = hybrid_search(session, "shared keyword", session_type=type_filter)

        assert len(results) >= 1
        for r in results:
            assert r["type"] == type_filter

    @patch.dict("os.environ", {}, clear=True)
    def test_no_filter_returns_all_types(self, session: Session):
        """Without session_type, all 5 types are returned."""
        result = recall_context(session, "shared keyword", limit=100)

        assert result["success"] is True
        types_returned = {r["type"] for r in result["results"]}
        assert types_returned == {"interview", "seed", "run", "evaluate", "insight"}

    @patch.dict("os.environ", {}, clear=True)
    def test_invalid_type_returns_error(self, session: Session):
        """Invalid session_type returns error with valid type list."""
        result = recall_context(session, "test", session_type="bogus")

        assert result["success"] is False
        assert "Invalid session_type" in result["message"]
        # All valid types mentioned in error message
        for valid_type in ("interview", "seed", "run", "evaluate", "insight"):
            assert valid_type in result["message"]

    @patch.dict("os.environ", {}, clear=True)
    def test_type_filter_with_project_filter(self, session: Session):
        """Type and project filters combine correctly."""
        # Add extra memory in a different project
        _add_memory(
            session,
            "shared keyword content in other project",
            mem_type=MemoryType.INTERVIEW,
            project_path="/proj/other",
        )

        result = recall_context(
            session,
            "shared keyword",
            session_type="interview",
            project_path="/proj/test",
        )

        assert result["success"] is True
        for r in result["results"]:
            assert r["type"] == "interview"
            assert r["project_path"] == "/proj/test"

    @patch.dict("os.environ", {}, clear=True)
    def test_type_filter_no_match_returns_empty(self, session: Session):
        """Type filter with no matching content returns empty results."""
        result = recall_context(
            session,
            "xyznonexistent",
            session_type="insight",
        )

        assert result["success"] is True
        assert result["total_results"] == 0

    @patch.dict("os.environ", {}, clear=True)
    def test_message_includes_type_when_no_results(self, session: Session):
        """No-results message mentions the type filter."""
        result = recall_context(
            session,
            "xyznonexistent",
            session_type="evaluate",
        )

        assert "evaluate" in result["message"]
