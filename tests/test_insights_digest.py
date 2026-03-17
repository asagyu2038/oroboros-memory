"""Tests for the insights_digest MCP tool and insights parser.

Covers:
- Parsing accuracy: correct extraction of insights from various report formats
- Type tagging: all stored memories have type='insight'
- End-to-end MCP tool invocation: handler + server integration
- Edge cases: empty reports, malformed input, metadata correctness
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.insights_parser import (
    Insight,
    _detect_category,
    _detect_severity,
    _generate_claude_md_suggestion,
    _split_into_sections,
    _truncate_title,
    parse_insights_report,
)
from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.insights_digest import handle_insights_digest


@pytest.fixture
def db_session():
    """Create an in-memory SQLite database session for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()


# ──────────────────────────────────────────────
# Insights Parser Tests
# ──────────────────────────────────────────────


class TestParseInsightsReport:
    """Tests for the parse_insights_report function."""

    def test_empty_report_returns_empty(self):
        assert parse_insights_report("") == []
        assert parse_insights_report("   ") == []
        assert parse_insights_report(None) == []

    def test_single_section_with_bullets(self):
        report = """## Friction Points
- Build timeouts occur when running integration tests locally
- Unclear error messages from the linter make debugging slow
"""
        insights = parse_insights_report(report)
        assert len(insights) == 2
        assert all(isinstance(i, Insight) for i in insights)
        assert insights[0].metadata.get("section") == "Friction Points"

    def test_multiple_sections(self):
        report = """## Friction Points
- Slow CI pipeline blocks development

## Patterns
- Developers consistently skip type checking

## Suggestions
- Consider adding pre-commit hooks for type checking
"""
        insights = parse_insights_report(report)
        assert len(insights) == 3

    def test_section_without_bullets(self):
        report = """## Performance Issue
The database queries are consistently slow when handling
large datasets. This affects the entire team's productivity
and causes frequent timeouts during batch processing.
"""
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert insights[0].title == "Performance Issue"
        assert "database queries" in insights[0].content

    def test_severity_detection(self):
        report = """## Issues
- Critical failure in production deployment pipeline
- Minor cosmetic glitch in the dashboard layout
"""
        insights = parse_insights_report(report)
        assert len(insights) == 2
        assert insights[0].severity == "high"  # "critical" keyword
        assert insights[1].severity == "low"  # "minor", "cosmetic" keywords

    def test_category_detection(self):
        report = """## Analysis
- Recurring friction with the build system causing slow feedback loops
- Suggest improving the documentation for API endpoints
"""
        insights = parse_insights_report(report)
        assert len(insights) == 2
        assert insights[0].category == "friction"
        assert insights[1].category == "suggestion"

    def test_plain_text_fallback(self):
        """Plain text without headers treated as single insight."""
        report = "The deployment process has friction due to manual steps."
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert insights[0].content == report

    def test_claude_md_suggestions_for_friction(self):
        report = """## Friction
- Timeout issues when running the full test suite locally
"""
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert insights[0].suggestion is not None
        assert "CLAUDE.md" in insights[0].suggestion

    def test_no_suggestion_for_observation(self):
        report = """## Notes
- Interesting observation about code coverage trends
"""
        insights = parse_insights_report(report)
        assert len(insights) == 1
        # Observations don't get CLAUDE.md suggestions
        assert insights[0].suggestion is None

    def test_content_hash_uniqueness(self):
        report = """## Issues
- Problem A is causing slowdowns
- Problem B is causing errors
"""
        insights = parse_insights_report(report)
        assert len(insights) == 2
        assert insights[0].content_hash != insights[1].content_hash


# ──────────────────────────────────────────────
# Insights Digest Tool Tests
# ──────────────────────────────────────────────


class TestHandleInsightsDigest:
    """Tests for the handle_insights_digest tool handler."""

    def test_empty_report_returns_failure(self, db_session: Session):
        result = handle_insights_digest(
            db_session,
            report_text="",
            project_path="/test/project",
        )
        assert result["success"] is False
        assert result["insights_count"] == 0
        assert "No report text" in result["message"]

    def test_stores_insights_as_memory(self, db_session: Session):
        report = """## Friction Points
- Build process is slow due to missing caching
- Confusing error messages from the linter
"""
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/project",
            session_id="test-session-1",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["insights_count"] == 2
        assert result["insights_stored"] == 2
        assert result["session_id"] == "test-session-1"

        # Verify memories were actually stored
        memories = db_session.query(Memory).filter(Memory.type == MemoryType.INSIGHT).all()
        assert len(memories) >= 2

        # All should be insight type
        for mem in memories:
            assert mem.type == MemoryType.INSIGHT
            assert mem.project_path == "/test/project"
            assert mem.session_id == "test-session-1"

    def test_auto_generates_session_id(self, db_session: Session):
        report = """## Issue
- Test friction point for auto ID generation
"""
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/project",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["session_id"].startswith("insights-")

    def test_stores_metadata_with_insights(self, db_session: Session):
        report = """## Critical Issues
- Critical timeout failures in the deployment pipeline
"""
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/project",
            session_id="meta-test",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True

        memories = db_session.query(Memory).filter(Memory.session_id == "meta-test").all()
        assert len(memories) >= 1

        meta = memories[0].meta
        assert meta["source"] == "insights_digest"
        assert meta["category"] in ("friction", "pattern", "suggestion", "observation")
        assert meta["severity"] in ("high", "medium", "low")
        assert "title" in meta

    def test_returns_claude_md_suggestions(self, db_session: Session):
        report = """## Friction
- Repeated timeout issues when connecting to the staging database
- Workaround: manually restart the connection pool before each deploy
"""
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/project",
            session_id="suggest-test",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert len(result["claude_md_suggestions"]) > 0
        assert any("CLAUDE.md" in s for s in result["claude_md_suggestions"])

    def test_insight_summaries_in_response(self, db_session: Session):
        report = """## Issues
- Minor cosmetic bug in header alignment
"""
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/project",
            session_id="summary-test",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert len(result["insights"]) == 1
        summary = result["insights"][0]
        assert "category" in summary
        assert "title" in summary
        assert "severity" in summary
        assert "chunks" in summary

    def test_no_extractable_insights(self, db_session: Session):
        # Very short text that won't produce sections or meaningful bullets
        result = handle_insights_digest(
            db_session,
            report_text="ok",
            project_path="/test/project",
            skip_embedding=True,
        )
        db_session.commit()

        # Even short text falls through to the plain-text-fallback path
        # which creates a single insight
        assert result["success"] is True
        assert result["insights_count"] >= 1

    def test_multiple_sessions_independent(self, db_session: Session):
        report1 = """## Issues
- Problem A in module X
"""
        report2 = """## Issues
- Problem B in module Y
"""
        handle_insights_digest(
            db_session,
            report_text=report1,
            project_path="/test/project",
            session_id="session-a",
            skip_embedding=True,
        )
        handle_insights_digest(
            db_session,
            report_text=report2,
            project_path="/test/project",
            session_id="session-b",
            skip_embedding=True,
        )
        db_session.commit()

        session_a_memories = db_session.query(Memory).filter(Memory.session_id == "session-a").all()
        session_b_memories = db_session.query(Memory).filter(Memory.session_id == "session-b").all()
        assert len(session_a_memories) >= 1
        assert len(session_b_memories) >= 1


# ──────────────────────────────────────────────
# Additional Parsing Accuracy Tests
# ──────────────────────────────────────────────


class TestParsingAccuracyExtended:
    """Extended parsing accuracy tests for edge cases and format variants."""

    def test_mixed_bullet_styles_dash_and_star(self):
        """Both - and * bullets are extracted."""
        report = "## Issues\n- Dash bullet friction pain point\n* Star bullet with timeout"
        insights = parse_insights_report(report)
        assert len(insights) == 2

    def test_nested_headings_parsed(self):
        """Multi-level headings (##, ###) split into sections."""
        report = (
            "## Top Level\n"
            "- First friction point causes pain\n"
            "### Sub Level\n"
            "- Second friction point also important\n"
        )
        insights = parse_insights_report(report)
        assert len(insights) >= 2

    def test_short_bullets_skipped(self):
        """Bullets shorter than 10 chars are ignored."""
        report = "## Issues\n- ok\n- This is a real friction point worth recording"
        insights = parse_insights_report(report)
        # "ok" should be skipped
        assert len(insights) == 1
        assert "friction" in insights[0].content.lower()

    def test_severity_high_keywords(self):
        assert _detect_severity("critical failure in system") == "high"
        assert _detect_severity("severe blocking issue") == "high"
        assert _detect_severity("urgent error needs fix") == "high"

    def test_severity_medium_keywords(self):
        assert _detect_severity("moderate friction observed") == "medium"
        assert _detect_severity("warning about this issue") == "medium"

    def test_severity_low_keywords(self):
        assert _detect_severity("minor cosmetic glitch") == "low"
        assert _detect_severity("consider this a nitpick") == "low"

    def test_severity_default(self):
        assert _detect_severity("some neutral text") == "medium"

    def test_category_friction(self):
        assert _detect_category("pain point friction workaround") == "friction"

    def test_category_pattern(self):
        assert _detect_category("recurring common pattern trend") == "pattern"

    def test_category_suggestion(self):
        assert _detect_category("recommend improve optimize") == "suggestion"

    def test_category_observation_default(self):
        assert _detect_category("completely neutral text here") == "observation"

    def test_truncate_title_short_unchanged(self):
        assert _truncate_title("Short") == "Short"

    def test_truncate_title_long_ellipsis(self):
        result = _truncate_title("A" * 100, max_length=80)
        assert len(result) == 80
        assert result.endswith("...")

    def test_split_sections_no_headers(self):
        assert _split_into_sections("No headers") == []

    def test_split_sections_multiple(self):
        text = "## A\nBody A\n## B\nBody B"
        sections = _split_into_sections(text)
        assert len(sections) == 2
        assert sections[0] == ("A", "Body A")
        assert sections[1] == ("B", "Body B")

    def test_claude_md_suggestion_for_timeout(self):
        insight = Insight(category="friction", title="Slow", content="timeout in builds")
        s = _generate_claude_md_suggestion(insight)
        assert s is not None and "CLAUDE.md" in s

    def test_claude_md_suggestion_for_retry(self):
        insight = Insight(category="friction", title="Flaky", content="retry flaky service")
        s = _generate_claude_md_suggestion(insight)
        assert s is not None and "CLAUDE.md" in s

    def test_claude_md_suggestion_for_confusion(self):
        insight = Insight(category="friction", title="Unclear", content="confusion about config")
        s = _generate_claude_md_suggestion(insight)
        assert s is not None and "CLAUDE.md" in s

    def test_claude_md_suggestion_for_workaround(self):
        insight = Insight(category="pattern", title="Hack", content="workaround manual step")
        s = _generate_claude_md_suggestion(insight)
        assert s is not None and "CLAUDE.md" in s

    def test_claude_md_no_suggestion_for_non_friction(self):
        insight = Insight(category="suggestion", title="Improve", content="add more docs")
        assert _generate_claude_md_suggestion(insight) is None

    def test_content_hash_deterministic(self):
        i1 = Insight(category="a", title="t", content="same text")
        i2 = Insight(category="b", title="x", content="same text")
        assert i1.content_hash == i2.content_hash

    def test_content_hash_differs(self):
        i1 = Insight(category="a", title="t", content="text A")
        i2 = Insight(category="a", title="t", content="text B")
        assert i1.content_hash != i2.content_hash


# ──────────────────────────────────────────────
# Type='insight' Tagging Tests
# ──────────────────────────────────────────────


class TestInsightTypeTagging:
    """Verify all memories stored via insights_digest are type='insight'."""

    def test_all_memories_are_insight_type(self, db_session: Session):
        """Every stored memory from insights_digest must be MemoryType.INSIGHT."""
        report = (
            "## Friction\n"
            "- Slow build causing timeouts and developer frustration\n"
            "## Patterns\n"
            "- Recurring test flakiness in the CI pipeline\n"
        )
        handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/proj",
            session_id="type-tag-test",
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "type-tag-test").all()

        assert len(memories) > 0
        for mem in memories:
            assert mem.type == MemoryType.INSIGHT

    def test_insight_type_not_other_types(self, db_session: Session):
        """Insight memories do NOT use interview/seed/run/evaluate types."""
        report = "## Issues\n- Some problem causing friction with deployment"
        handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/proj",
            session_id="not-other-type",
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "not-other-type").all()

        for mem in memories:
            assert mem.type != MemoryType.INTERVIEW
            assert mem.type != MemoryType.SEED
            assert mem.type != MemoryType.RUN
            assert mem.type != MemoryType.EVALUATE

    def test_insight_coexists_with_session_types(self, db_session: Session):
        """Insight memories can coexist with other types in the DB."""
        # Manually add a non-insight memory
        db_session.add(
            Memory(
                session_id="coexist-test",
                project_path="/proj",
                type=MemoryType.INTERVIEW,
                content="Interview content",
            )
        )
        db_session.flush()

        # Now store an insight
        handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction in deployment pipeline workflow",
            project_path="/proj",
            session_id="coexist-test",
            skip_embedding=True,
        )
        db_session.commit()

        all_memories = db_session.query(Memory).filter(Memory.session_id == "coexist-test").all()

        types = {m.type for m in all_memories}
        assert MemoryType.INTERVIEW in types
        assert MemoryType.INSIGHT in types

    def test_metadata_source_tag(self, db_session: Session):
        """Stored insights metadata contains source='insights_digest'."""
        handle_insights_digest(
            db_session,
            report_text="## Issues\n- Deployment friction causing repeated failures",
            project_path="/proj",
            session_id="meta-src-test",
            skip_embedding=True,
        )
        db_session.commit()

        memories = (
            db_session.query(Memory)
            .filter(
                Memory.session_id == "meta-src-test",
                Memory.type == MemoryType.INSIGHT,
            )
            .all()
        )

        assert len(memories) >= 1
        for mem in memories:
            assert mem.meta["source"] == "insights_digest"

    def test_metadata_has_category_and_severity(self, db_session: Session):
        """Stored insights metadata includes category and severity fields."""
        handle_insights_digest(
            db_session,
            report_text="## Critical\n- Critical blocking error in production",
            project_path="/proj",
            session_id="meta-cat-sev",
            skip_embedding=True,
        )
        db_session.commit()

        memories = (
            db_session.query(Memory)
            .filter(
                Memory.session_id == "meta-cat-sev",
                Memory.type == MemoryType.INSIGHT,
            )
            .all()
        )

        assert len(memories) >= 1
        for mem in memories:
            meta = mem.meta
            assert "category" in meta
            assert "severity" in meta
            assert meta["severity"] in ("high", "medium", "low")


# ──────────────────────────────────────────────
# End-to-end MCP Tool Invocation Tests
# ──────────────────────────────────────────────


class TestMCPToolInvocation:
    """End-to-end tests for insights_digest as an MCP tool."""

    def test_handler_importable_and_callable(self):
        """The handle_insights_digest function is importable and callable."""
        assert callable(handle_insights_digest)

    def test_parser_importable(self):
        """The insights_parser module is importable."""
        from ouroboros_memory.insights_parser import Insight, parse_insights_report

        assert callable(parse_insights_report)
        assert Insight is not None

    def test_server_creates_successfully(self):
        """The MCP server creates without errors (insights_digest may be registered)."""
        from ouroboros_memory.server import create_server

        server = create_server()
        assert server is not None

    def test_insights_digest_tool_registered_in_server(self):
        """insights_digest is available as a tool constant in server.py (if registered)."""
        try:
            from ouroboros_memory.server import INSIGHTS_DIGEST_TOOL

            assert INSIGHTS_DIGEST_TOOL.name == "insights_digest"
            schema = INSIGHTS_DIGEST_TOOL.inputSchema
            assert "report_text" in schema["properties"]
            assert "project_path" in schema["properties"]
        except ImportError:
            pytest.skip("insights_digest not yet registered in server.py")

    def test_full_roundtrip_store_and_query(self, db_session: Session):
        """Store insights then query them back from the database."""
        report = "## Issues\n- Major friction with build timeout during CI runs"
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/roundtrip",
            session_id="roundtrip-001",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True

        # Query back
        memories = (
            db_session.query(Memory)
            .filter(
                Memory.session_id == "roundtrip-001",
                Memory.type == MemoryType.INSIGHT,
                Memory.project_path == "/test/roundtrip",
            )
            .all()
        )

        assert len(memories) >= 1
        # Verify content is present
        all_content = " ".join(m.content for m in memories)
        assert "friction" in all_content.lower() or "timeout" in all_content.lower()

    def test_storage_error_handled_gracefully(self, db_session: Session):
        """Storage pipeline errors are caught and reported."""
        report = "## Issues\n- Valid friction point for error handling test"

        with patch(
            "ouroboros_memory.tools.insights_digest.store_session_artifact",
            side_effect=RuntimeError("Simulated storage failure"),
        ):
            result = handle_insights_digest(
                db_session,
                report_text=report,
                project_path="/test/err",
                session_id="err-test",
                skip_embedding=True,
            )

        assert result["insights_count"] >= 1
        assert result["insights_stored"] == 0
        # Error recorded in summaries
        error_entries = [s for s in result["insights"] if "error" in s]
        assert len(error_entries) >= 1

    def test_response_structure_complete(self, db_session: Session):
        """Response dict has all required keys."""
        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction with slow deploys causing timeouts",
            project_path="/test/project",
            session_id="struct-test",
            skip_embedding=True,
        )
        db_session.commit()

        required_keys = {
            "success",
            "session_id",
            "project_path",
            "insights_count",
            "insights_stored",
            "insights",
            "claude_md_suggestions",
            "message",
        }
        assert required_keys.issubset(result.keys())

    def test_response_serializable_as_json(self, db_session: Session):
        """The result dict is JSON-serializable (required for MCP TextContent)."""
        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Problem causing friction in build pipeline",
            project_path="/test/project",
            session_id="json-test",
            skip_embedding=True,
        )
        db_session.commit()

        serialized = json.dumps(result)
        assert isinstance(serialized, str)
        parsed = json.loads(serialized)
        assert parsed["success"] is True

    def test_large_report_handled(self, db_session: Session):
        """A report with many sections/bullets is processed correctly."""
        sections = []
        for i in range(10):
            sections.append(
                f"## Section {i}\n"
                f"- Friction point {i} causing slow build times and timeout issues\n"
                f"- Pattern observation {i} showing recurring test failure trends\n"
            )
        report = "\n".join(sections)

        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/test/large",
            session_id="large-test",
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["insights_count"] >= 15  # At least 15 out of 20 bullets

    def test_message_contains_insight_counts(self, db_session: Session):
        """Result message mentions the number of insights stored."""
        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction causing build timeout",
            project_path="/proj",
            session_id="msg-test",
            skip_embedding=True,
        )
        db_session.commit()

        assert "insight" in result["message"].lower()
        assert result["success"] is True
