"""Unit tests for /insights report parser and friction pattern storage.

Tests parsing logic, pattern extraction, and CLAUDE.md suggestion generation
with mocked dependencies (embedder, pipeline, DB) to isolate each component.

Sub-AC 4 of AC 15: focused on mock-based isolation testing.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.insights_parser import (
    Insight,
    _detect_category,
    _detect_severity,
    _generate_claude_md_suggestion,
    _parse_section,
    parse_insights_report,
)
from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.tools.insights_digest import handle_insights_digest


@pytest.fixture
def db_session():
    """In-memory SQLite database session for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()


# ---------------------------------------------------------------------------
# Parsing Logic: structured extraction from various report formats
# ---------------------------------------------------------------------------


class TestParsingLogicIsolated:
    """Test the parser in isolation, verifying correct structure extraction."""

    def test_markdown_with_all_four_categories(self):
        """Parser extracts all four categories from a well-structured report."""
        report = """\
## Friction Points
- Timeout when running database migrations, had to retry multiple times
- Confusion about which config format to use for the auth module

## Recurring Patterns
- Common pattern: developers restart the dev server after env changes

## Suggestions
- Should update the test configuration to run tests in parallel

## Observations
- Found that most performance issues trace back to N+1 queries
"""
        insights = parse_insights_report(report)
        categories = {i.category for i in insights}
        assert "friction" in categories
        assert "pattern" in categories
        assert "suggestion" in categories
        assert "observation" in categories

    def test_numbered_list_extraction(self):
        """Parser extracts numbered list items correctly."""
        report = """\
## Problems
1. Critical build failure when using Node 20
2. Minor formatting issues in generated documentation
3. Timeout on integration tests after upgrading to v3
"""
        insights = parse_insights_report(report)
        assert len(insights) == 3
        # Verify each insight has the section metadata
        for insight in insights:
            assert insight.metadata.get("section") == "Problems"

    def test_mixed_bullet_and_numbered(self):
        """Parser handles sections with both bullet and numbered items."""
        report = """\
## Issues
- Dash bullet about slow performance problem
* Star bullet about retry failures in CI
1. Numbered item about critical deployment error
"""
        insights = parse_insights_report(report)
        # All 3 items should be extracted
        assert len(insights) == 3

    def test_section_body_without_bullets_becomes_one_insight(self):
        """Prose paragraph (no bullets) in a section becomes a single insight."""
        report = """\
## Performance Analysis
The database queries are consistently slow when handling
large datasets. This affects the entire team and causes
frequent timeouts during batch processing runs.
"""
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert insights[0].title == "Performance Analysis"
        assert "database queries" in insights[0].content

    def test_multiple_h2_sections_split_correctly(self):
        """Each H2 section produces its own set of insights."""
        report = """\
## Section A
- Item A1 has enough content to not be skipped
- Item A2 also has enough content here

## Section B
- Item B1 is a different section entirely
"""
        insights = parse_insights_report(report)
        section_a = [i for i in insights if i.metadata.get("section") == "Section A"]
        section_b = [i for i in insights if i.metadata.get("section") == "Section B"]
        assert len(section_a) == 2
        assert len(section_b) == 1

    def test_plain_text_fallback_no_headers(self):
        """Report with no headers falls back to single insight."""
        report = "The build friction caused repeated timeout failures."
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert insights[0].content == report

    def test_empty_sections_skipped(self):
        """Sections with empty bodies are not turned into insights."""
        report = """\
## Empty Section

## Populated Section
- This section has a real item with enough content
"""
        insights = parse_insights_report(report)
        sections = [i.metadata.get("section") for i in insights]
        assert "Empty Section" not in sections
        assert "Populated Section" in sections

    def test_short_bullets_under_10_chars_skipped(self):
        """Bullet items shorter than 10 characters are ignored."""
        report = """\
## Issues
- ok
- n/a
- This is a proper insight with sufficient detail
"""
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert "proper insight" in insights[0].content

    def test_content_includes_section_title(self):
        """Bullet insight content is prefixed with the section title."""
        report = """\
## Deployment Issues
- Pipeline fails intermittently due to network issues
"""
        insights = parse_insights_report(report)
        assert len(insights) == 1
        assert "Deployment Issues" in insights[0].content

    def test_h3_and_h4_headings_recognized(self):
        """H3 and H4 headings also split sections."""
        report = """\
### Subsection Alpha
- Alpha item with friction point details

#### Deep Detail
- Deep item with enough content for parsing
"""
        insights = parse_insights_report(report)
        assert len(insights) == 2


# ---------------------------------------------------------------------------
# Pattern Extraction: category and severity detection
# ---------------------------------------------------------------------------


class TestPatternExtraction:
    """Test category and severity keyword detection in isolation."""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("friction pain point causing slow workaround", "friction"),
            ("recurring common pattern trend observed", "pattern"),
            ("suggest recommend improve optimize better", "suggestion"),
            ("interesting observation noted discovered", "observation"),
            ("neutral text with no strong keywords", "observation"),
        ],
    )
    def test_category_detection_parametrized(self, text, expected):
        assert _detect_category(text) == expected

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("critical failure blocking deployment", "high"),
            ("severe error in production", "high"),
            ("urgent fix needed immediately", "high"),
            ("moderate friction observed", "medium"),
            ("notable warning about config", "medium"),
            ("minor cosmetic nitpick", "low"),
            ("could consider changing this", "low"),
            ("everything is fine here", "medium"),  # default
        ],
    )
    def test_severity_detection_parametrized(self, text, expected):
        assert _detect_severity(text) == expected

    def test_category_highest_score_wins(self):
        """When multiple categories match, the one with the most keyword hits wins."""
        # Many friction keywords
        text = "friction pain point slow timeout workaround struggle"
        assert _detect_category(text) == "friction"

        # Many suggestion keywords
        text = "suggest recommend improve should could better optimize"
        assert _detect_category(text) == "suggestion"

    def test_severity_priority_order(self):
        """High severity keywords take priority when text matches multiple levels."""
        # 'critical' is high, 'minor' is low - high should win because it's checked first
        text = "critical minor issue"
        assert _detect_severity(text) == "high"

    def test_category_from_combined_title_and_body(self):
        """_parse_section combines title and body for category detection."""
        # Section title contributes to category detection
        insights = _parse_section(
            "Friction Points",
            "- Slow build taking too long and causing pain point issues",
        )
        assert len(insights) == 1
        assert insights[0].category == "friction"

    def test_parse_section_assigns_severity_from_item_text(self):
        """Each bullet's severity comes from its own text, not the section title."""
        insights = _parse_section(
            "Issues",
            "- Critical failure blocking all deploys\n- Minor typo in docs is cosmetic",
        )
        assert len(insights) == 2
        severities = {i.severity for i in insights}
        assert "high" in severities
        assert "low" in severities


# ---------------------------------------------------------------------------
# CLAUDE.md Suggestion Generation
# ---------------------------------------------------------------------------


class TestClaudeMdSuggestions:
    """Test CLAUDE.md improvement suggestion generation logic."""

    def test_timeout_triggers_performance_suggestion(self):
        insight = Insight(
            category="friction",
            title="Build timeout",
            content="timeout during migration run",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "performance" in suggestion.lower() or "timeout" in suggestion.lower()
        assert "CLAUDE.md" in suggestion

    def test_slow_triggers_performance_suggestion(self):
        insight = Insight(
            category="friction",
            title="Slow tests",
            content="test suite is slow, takes 15 minutes",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "performance" in suggestion.lower()

    def test_retry_triggers_retry_suggestion(self):
        insight = Insight(
            category="friction",
            title="Flaky mocks",
            content="had to retry due to flaky test mocks",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "retry" in suggestion.lower()

    def test_intermittent_triggers_retry_suggestion(self):
        insight = Insight(
            category="friction",
            title="Flaky CI",
            content="intermittent failures in the pipeline",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "retry" in suggestion.lower()

    def test_confusion_triggers_clarity_suggestion(self):
        insight = Insight(
            category="friction",
            title="Config format",
            content="confusion about which config format to use",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "clarify" in suggestion.lower() or "ambiguity" in suggestion.lower()

    def test_unclear_triggers_clarity_suggestion(self):
        insight = Insight(
            category="friction",
            title="Docs unclear",
            content="documentation is unclear about the auth flow",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "CLAUDE.md" in suggestion

    def test_workaround_triggers_documentation_suggestion(self):
        insight = Insight(
            category="friction",
            title="Manual deploy",
            content="workaround: manually restart before deploy",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "workaround" in suggestion.lower()

    def test_hack_triggers_documentation_suggestion(self):
        insight = Insight(
            category="pattern",
            title="Manual step",
            content="hack to fix the build by clearing cache manually",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "workaround" in suggestion.lower() or "manual" in suggestion.lower()

    def test_generic_friction_gets_fallback_suggestion(self):
        """Friction without specific keywords still gets a generic suggestion."""
        insight = Insight(
            category="friction",
            title="Unnamed issue",
            content="something went wrong during the process",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "CLAUDE.md" in suggestion
        assert insight.title in suggestion

    def test_pattern_category_gets_suggestion(self):
        """Pattern category (not just friction) also gets suggestions."""
        insight = Insight(
            category="pattern",
            title="Recurring issue",
            content="the same thing keeps happening",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None

    def test_observation_category_gets_no_suggestion(self):
        insight = Insight(
            category="observation",
            title="Note",
            content="interesting finding about caching",
        )
        assert _generate_claude_md_suggestion(insight) is None

    def test_suggestion_category_gets_no_suggestion(self):
        insight = Insight(
            category="suggestion",
            title="Improvement",
            content="should improve test coverage",
        )
        assert _generate_claude_md_suggestion(insight) is None

    def test_suggestion_includes_insight_title(self):
        """Generated suggestions reference the specific insight title."""
        insight = Insight(
            category="friction",
            title="DB migration timeout",
            content="timeout when running database migrations",
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert "DB migration timeout" in suggestion

    def test_end_to_end_suggestions_in_parsed_report(self):
        """Full parse produces CLAUDE.md suggestions for friction insights."""
        report = """\
## Friction Points
- Timeout errors when running database migrations, had to retry 3 times
- Confusion about which config format to use for the auth module

## Observations
- The codebase uses consistent error handling patterns
"""
        insights = parse_insights_report(report)
        friction_insights = [i for i in insights if i.category == "friction"]
        obs_insights = [i for i in insights if i.category == "observation"]

        # Friction insights should have suggestions
        for fi in friction_insights:
            assert fi.suggestion is not None
            assert "CLAUDE.md" in fi.suggestion

        # Observation insights should NOT have suggestions
        for oi in obs_insights:
            assert oi.suggestion is None


# ---------------------------------------------------------------------------
# Friction Pattern Storage with Mocked Pipeline
# ---------------------------------------------------------------------------


class TestFrictionStorageWithMockedPipeline:
    """Test handle_insights_digest with mocked store_session_artifact."""

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_store_called_once_per_insight(self, mock_store):
        """store_session_artifact is called exactly once per parsed insight."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        report = """\
## Issues
- Friction point A causing slow builds
- Friction point B causing flaky tests
- Friction point C causing confusion
"""
        db_session = MagicMock(spec=Session)
        result = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/proj",
            session_id="mock-test",
            skip_embedding=True,
        )

        assert mock_store.call_count == 3
        assert result["insights_stored"] == 3
        assert result["insights_count"] == 3

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_store_receives_correct_memory_type(self, mock_store):
        """All store calls use MemoryType.INSIGHT."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        db_session = MagicMock(spec=Session)
        handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction causing timeout in builds",
            project_path="/proj",
            session_id="type-check",
            skip_embedding=True,
        )

        for c in mock_store.call_args_list:
            assert c.kwargs["memory_type"] == MemoryType.INSIGHT

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_store_receives_correct_session_and_project(self, mock_store):
        """store_session_artifact receives the correct session_id and project_path."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        db_session = MagicMock(spec=Session)
        handle_insights_digest(
            db_session,
            report_text="## Issues\n- Some friction point in the workflow",
            project_path="/my/project",
            session_id="sess-42",
            skip_embedding=True,
        )

        for c in mock_store.call_args_list:
            assert c.kwargs["session_id"] == "sess-42"
            assert c.kwargs["project_path"] == "/my/project"

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_store_metadata_contains_parser_fields(self, mock_store):
        """Metadata passed to store_session_artifact includes category, severity, title."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        db_session = MagicMock(spec=Session)
        handle_insights_digest(
            db_session,
            report_text="## Critical\n- Critical failure blocking deployment pipeline",
            project_path="/proj",
            session_id="meta-check",
            skip_embedding=True,
        )

        assert mock_store.call_count >= 1
        metadata = mock_store.call_args_list[0].kwargs["metadata"]
        assert metadata["source"] == "insights_digest"
        assert "category" in metadata
        assert "severity" in metadata
        assert "title" in metadata
        assert "content_hash" in metadata

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_store_metadata_contains_claude_md_suggestion(self, mock_store):
        """When a CLAUDE.md suggestion is generated, it's included in metadata."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        db_session = MagicMock(spec=Session)
        handle_insights_digest(
            db_session,
            report_text="## Friction\n- Timeout when running database migrations",
            project_path="/proj",
            session_id="suggest-meta",
            skip_embedding=True,
        )

        metadata = mock_store.call_args_list[0].kwargs["metadata"]
        assert "claude_md_suggestion" in metadata
        assert "CLAUDE.md" in metadata["claude_md_suggestion"]

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_partial_storage_failure(self, mock_store):
        """If some store calls fail, others still succeed."""
        # First call succeeds, second fails, third succeeds
        mock_store.side_effect = [
            [MagicMock(spec=Memory)],
            RuntimeError("DB write failed"),
            [MagicMock(spec=Memory)],
        ]

        db_session = MagicMock(spec=Session)
        result = handle_insights_digest(
            db_session,
            report_text=(
                "## Issues\n"
                "- Friction point A causing slow timeout\n"
                "- Friction point B causing retry loops\n"
                "- Friction point C causing confusion issues\n"
            ),
            project_path="/proj",
            session_id="partial-fail",
        )

        assert result["insights_count"] == 3
        assert result["insights_stored"] == 2
        # The failed one should have an error in its summary
        error_summaries = [s for s in result["insights"] if "error" in s]
        assert len(error_summaries) == 1

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_all_storage_failures(self, mock_store):
        """When all store calls fail, success is False."""
        mock_store.side_effect = RuntimeError("DB unavailable")

        db_session = MagicMock(spec=Session)
        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction causing timeout in CI builds",
            project_path="/proj",
            session_id="all-fail",
        )

        assert result["success"] is False
        assert result["insights_stored"] == 0
        assert result["insights_count"] >= 1

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_chunk_count_aggregated(self, mock_store):
        """Total chunk count in the response is the sum across all insights."""
        # Each insight stored as 3 chunks
        mock_store.return_value = [
            MagicMock(spec=Memory),
            MagicMock(spec=Memory),
            MagicMock(spec=Memory),
        ]

        db_session = MagicMock(spec=Session)
        result = handle_insights_digest(
            db_session,
            report_text=(
                "## Issues\n"
                "- Friction point A causing slow performance\n"
                "- Friction point B causing timeout errors\n"
            ),
            project_path="/proj",
            session_id="chunk-count",
            skip_embedding=True,
        )

        # 2 insights * 3 chunks each = 6 total
        total_chunks = sum(s["chunks"] for s in result["insights"])
        assert total_chunks == 6
        assert "6 total chunks" in result["message"]

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_skip_embedding_passed_through(self, mock_store):
        """skip_embedding parameter is forwarded to store_session_artifact."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        db_session = MagicMock(spec=Session)
        handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction with build timeout issues",
            project_path="/proj",
            session_id="embed-flag",
            skip_embedding=True,
        )

        assert mock_store.call_args.kwargs["skip_embedding"] is True

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_content_passed_to_store(self, mock_store):
        """The insight content (section title + item text) is passed to store."""
        mock_store.return_value = [MagicMock(spec=Memory)]

        db_session = MagicMock(spec=Session)
        handle_insights_digest(
            db_session,
            report_text="## Build Problems\n- Pipeline fails with timeout error consistently",
            project_path="/proj",
            session_id="content-check",
            skip_embedding=True,
        )

        stored_content = mock_store.call_args.kwargs["content"]
        assert "Build Problems" in stored_content
        assert "timeout" in stored_content.lower()


# ---------------------------------------------------------------------------
# Session ID Auto-Generation
# ---------------------------------------------------------------------------


class TestSessionIdGeneration:
    """Test auto-generation of session IDs from report content."""

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_auto_id_starts_with_insights_prefix(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction with slow build causing pain",
            project_path="/proj",
            skip_embedding=True,
        )

        assert result["session_id"].startswith("insights-")

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_auto_id_deterministic(self, mock_store):
        """Same report text produces the same auto-generated session ID."""
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)
        report = "## Issues\n- Exact same report content here"

        result1 = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/proj",
            skip_embedding=True,
        )
        result2 = handle_insights_digest(
            db_session,
            report_text=report,
            project_path="/proj",
            skip_embedding=True,
        )

        assert result1["session_id"] == result2["session_id"]

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_different_reports_produce_different_ids(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result1 = handle_insights_digest(
            db_session,
            report_text="## A\n- Report one about friction",
            project_path="/proj",
            skip_embedding=True,
        )
        result2 = handle_insights_digest(
            db_session,
            report_text="## B\n- Report two about patterns",
            project_path="/proj",
            skip_embedding=True,
        )

        assert result1["session_id"] != result2["session_id"]

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_explicit_session_id_preserved(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Some friction point here",
            project_path="/proj",
            session_id="my-explicit-id",
            skip_embedding=True,
        )

        assert result["session_id"] == "my-explicit-id"


# ---------------------------------------------------------------------------
# CLAUDE.md Suggestions in Response
# ---------------------------------------------------------------------------


class TestClaudeMdSuggestionsInResponse:
    """Test that CLAUDE.md suggestions appear correctly in the response."""

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_friction_insights_produce_suggestions(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text=(
                "## Friction\n"
                "- Timeout when running the full test suite locally\n"
                "- Workaround: restart the connection pool before each deploy\n"
            ),
            project_path="/proj",
            session_id="suggest-resp",
            skip_embedding=True,
        )

        assert len(result["claude_md_suggestions"]) >= 1
        assert all("CLAUDE.md" in s for s in result["claude_md_suggestions"])

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_observation_insights_produce_no_suggestions(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Notes\n- Interesting observation about the codebase structure",
            project_path="/proj",
            session_id="no-suggest",
            skip_embedding=True,
        )

        assert result["claude_md_suggestions"] == []

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_message_mentions_suggestions_when_present(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Friction\n- Repeated timeout issues with the staging database",
            project_path="/proj",
            session_id="msg-suggest",
            skip_embedding=True,
        )

        if result["claude_md_suggestions"]:
            assert "CLAUDE.md" in result["message"]
            assert "suggestion" in result["message"].lower()


# ---------------------------------------------------------------------------
# Insight Dataclass: content hash and serialization
# ---------------------------------------------------------------------------


class TestInsightDataclass:
    """Test Insight dataclass behavior in isolation."""

    def test_content_hash_is_12_hex_chars(self):
        insight = Insight(category="friction", title="t", content="test content")
        assert len(insight.content_hash) == 12
        assert all(c in "0123456789abcdef" for c in insight.content_hash)

    def test_content_hash_based_only_on_content(self):
        """Hash depends only on content, not category/title/severity."""
        i1 = Insight(category="friction", title="Title A", content="same content")
        i2 = Insight(category="pattern", title="Title B", content="same content")
        assert i1.content_hash == i2.content_hash

    def test_to_dict_complete_serialization(self):
        insight = Insight(
            category="friction",
            title="Build issue",
            content="Build times are too long",
            severity="high",
            suggestion="Add caching to CLAUDE.md",
            metadata={"section": "Problems", "line": 42},
        )
        d = insight.to_dict()
        assert d == {
            "category": "friction",
            "title": "Build issue",
            "content": "Build times are too long",
            "severity": "high",
            "suggestion": "Add caching to CLAUDE.md",
            "metadata": {"section": "Problems", "line": 42},
            "content_hash": insight.content_hash,
        }

    def test_to_dict_is_json_serializable(self):
        insight = Insight(
            category="friction",
            title="Test",
            content="Content here",
            metadata={"nested": {"key": "value"}},
        )
        serialized = json.dumps(insight.to_dict())
        parsed = json.loads(serialized)
        assert parsed["category"] == "friction"

    def test_defaults(self):
        insight = Insight(category="observation", title="Note", content="text")
        assert insight.severity == "medium"
        assert insight.suggestion is None
        assert insight.metadata == {}


# ---------------------------------------------------------------------------
# Response Structure Validation
# ---------------------------------------------------------------------------


class TestResponseStructure:
    """Validate the response structure with mocked dependencies."""

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_success_response_has_all_keys(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction with slow deploys causing timeouts",
            project_path="/proj",
            session_id="struct",
            skip_embedding=True,
        )

        assert set(result.keys()) == {
            "success",
            "session_id",
            "project_path",
            "insights_count",
            "insights_stored",
            "insights",
            "claude_md_suggestions",
            "message",
        }

    def test_empty_report_response_structure(self):
        db_session = MagicMock(spec=Session)
        result = handle_insights_digest(
            db_session,
            report_text="",
            project_path="/proj",
        )

        assert result["success"] is False
        assert result["insights_count"] == 0
        assert result["insights"] == []
        assert result["claude_md_suggestions"] == []

    def test_whitespace_only_report_response(self):
        db_session = MagicMock(spec=Session)
        result = handle_insights_digest(
            db_session,
            report_text="   \n\n  ",
            project_path="/proj",
        )

        assert result["success"] is False

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_insight_summary_structure(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory), MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Critical\n- Critical blocking error in production systems",
            project_path="/proj",
            session_id="summary-struct",
            skip_embedding=True,
        )

        for summary in result["insights"]:
            assert "category" in summary
            assert "title" in summary
            assert "severity" in summary
            assert "chunks" in summary
            assert summary["category"] in ("friction", "pattern", "suggestion", "observation")
            assert summary["severity"] in ("high", "medium", "low")

    @patch("ouroboros_memory.tools.insights_digest.store_session_artifact")
    def test_response_is_json_serializable(self, mock_store):
        mock_store.return_value = [MagicMock(spec=Memory)]
        db_session = MagicMock(spec=Session)

        result = handle_insights_digest(
            db_session,
            report_text="## Issues\n- Problem causing friction in the build pipeline",
            project_path="/proj",
            session_id="json-ser",
            skip_embedding=True,
        )

        serialized = json.dumps(result)
        parsed = json.loads(serialized)
        assert parsed["success"] is True


# ---------------------------------------------------------------------------
# Integration: real DB, mocked embeddings
# ---------------------------------------------------------------------------


class TestFrictionStorageRealDB:
    """Test friction pattern storage with real DB but mocked embeddings."""

    def test_friction_stored_as_insight_type(self, db_session: Session):
        """Friction patterns from parser are stored with type='insight'."""
        handle_insights_digest(
            db_session,
            report_text="## Friction\n- Timeout during database migration runs",
            project_path="/proj",
            session_id="friction-type",
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "friction-type").all()

        assert len(memories) >= 1
        for mem in memories:
            assert mem.type == MemoryType.INSIGHT

    def test_metadata_preserved_in_db(self, db_session: Session):
        """Parser metadata (category, severity, title) is stored in DB metadata."""
        handle_insights_digest(
            db_session,
            report_text="## Critical Issues\n- Critical timeout failure blocking deploys",
            project_path="/proj",
            session_id="meta-persist",
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "meta-persist").all()

        assert len(memories) >= 1
        meta = memories[0].meta
        assert meta["source"] == "insights_digest"
        assert meta["severity"] == "high"  # 'critical' keyword
        assert "title" in meta
        assert "content_hash" in meta

    def test_claude_md_suggestion_in_db_metadata(self, db_session: Session):
        """CLAUDE.md suggestions are persisted in the memory metadata."""
        handle_insights_digest(
            db_session,
            report_text="## Friction\n- Repeated timeout when connecting to staging DB",
            project_path="/proj",
            session_id="suggest-db",
            skip_embedding=True,
        )
        db_session.commit()

        memories = (
            db_session.query(Memory)
            .filter(
                Memory.session_id == "suggest-db",
                Memory.type == MemoryType.INSIGHT,
            )
            .all()
        )

        assert len(memories) >= 1
        meta = memories[0].meta
        assert "claude_md_suggestion" in meta
        assert "CLAUDE.md" in meta["claude_md_suggestion"]

    def test_multiple_friction_patterns_stored_independently(self, db_session: Session):
        """Each friction point becomes its own memory row."""
        handle_insights_digest(
            db_session,
            report_text=(
                "## Friction\n"
                "- Timeout during database migration execution\n"
                "- Confusion about which auth config format to use\n"
                "- Workaround: manually restart services before deploy\n"
            ),
            project_path="/proj",
            session_id="multi-friction",
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "multi-friction").all()

        # At least 3 memories (one per friction point; may have more if chunked)
        assert len(memories) >= 3

        # Each should have distinct content
        contents = [m.content for m in memories]
        assert len(set(contents)) == len(contents)

    def test_project_path_preserved(self, db_session: Session):
        """project_path is correctly stored on all memory rows."""
        handle_insights_digest(
            db_session,
            report_text="## Issues\n- Friction causing build timeout issues",
            project_path="/my/specific/project",
            session_id="path-check",
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "path-check").all()

        for mem in memories:
            assert mem.project_path == "/my/specific/project"
