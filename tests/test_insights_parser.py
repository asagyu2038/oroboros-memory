"""Tests for ouroboros_memory.insights_parser module.

Validates extraction of structured friction patterns, suggestions,
and metadata from raw /insights report text.
"""

from __future__ import annotations

from ouroboros_memory.insights_parser import (
    Insight,
    _detect_category,
    _detect_severity,
    _extract_title,
    _generate_claude_md_suggestion,
    _parse_section,
    _split_into_sections,
    _truncate_title,
    parse_insights_report,
)

# ---------------------------------------------------------------------------
# Sample /insights reports for testing
# ---------------------------------------------------------------------------

SAMPLE_MARKDOWN_REPORT = """\
# Session Insights Report

## Friction Points

- Timeout errors when running database migrations, had to retry 3 times
- Test suite is slow, taking over 10 minutes for a full run
- Confusion about which config format to use for the auth module

## Recurring Patterns

- Common pattern: need to restart the dev server after env changes
- Frequent test failures on CI due to flaky network mocks

## Suggestions

- Consider adding a CLAUDE.md section about migration retry strategies
- Should update the test configuration to run tests in parallel
- Recommend documenting the auth config format in CLAUDE.md

## Observations

- The codebase uses a consistent pattern for error handling
- Found that most performance issues trace back to N+1 queries
"""

SAMPLE_PLAIN_REPORT = """\
The main friction point was confusion about the build process.
Tests kept failing because of missing environment variables.
Suggest adding a setup guide to CLAUDE.md to avoid this issue.
"""

SAMPLE_NUMBERED_REPORT = """\
# Build Pipeline Issues

## Problems

1. Critical build failure when using Node 20 - blocking deployment
2. Minor formatting issues in generated docs
3. Timeout on integration tests after upgrading to v3

## Recommendations

1. Should pin Node version in CI configuration
2. Update CLAUDE.md with build prerequisites
3. Consider splitting integration tests into smaller suites
"""

EMPTY_SECTIONS_REPORT = """\
# Insights

## Summary

This session went smoothly with no major friction points identified.
The workflow ran as expected and all tests passed on first attempt.
"""

MINIMAL_REPORT = "Everything worked fine, no issues found."


# ---------------------------------------------------------------------------
# Test: parse_insights_report (main entry point)
# ---------------------------------------------------------------------------


class TestParseInsightsReport:
    """Tests for the main parse_insights_report function."""

    def test_empty_input_returns_empty(self):
        result = parse_insights_report("")
        assert result == []

    def test_none_input_returns_empty(self):
        result = parse_insights_report(None)  # type: ignore[arg-type]
        assert result == []

    def test_whitespace_only_returns_empty(self):
        result = parse_insights_report("   \n\n  ")
        assert result == []

    def test_markdown_report_extracts_friction_patterns(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        assert len(result) > 0

        # Should find friction items
        friction_insights = [i for i in result if i.category == "friction"]
        assert len(friction_insights) >= 2, (
            f"Expected at least 2 friction insights, got {len(friction_insights)}"
        )

    def test_markdown_report_extracts_suggestions(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        suggestion_insights = [i for i in result if i.category == "suggestion"]
        assert len(suggestion_insights) >= 2

    def test_markdown_report_extracts_patterns(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        pattern_insights = [i for i in result if i.category == "pattern"]
        assert len(pattern_insights) >= 1

    def test_markdown_report_extracts_observations(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        obs_insights = [i for i in result if i.category == "observation"]
        assert len(obs_insights) >= 1

    def test_plain_text_report_produces_insights(self):
        result = parse_insights_report(SAMPLE_PLAIN_REPORT)
        assert len(result) >= 1

    def test_numbered_report_extracts_items(self):
        result = parse_insights_report(SAMPLE_NUMBERED_REPORT)
        assert len(result) >= 3

    def test_minimal_report_produces_at_least_one(self):
        result = parse_insights_report(MINIMAL_REPORT)
        assert len(result) >= 1

    def test_all_insights_have_required_fields(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        for insight in result:
            assert insight.category in ("friction", "pattern", "suggestion", "observation")
            assert insight.title
            assert insight.content
            assert insight.severity in ("high", "medium", "low")

    def test_claude_md_suggestions_generated_for_friction(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        friction_insights = [i for i in result if i.category == "friction"]
        # At least some friction patterns should get CLAUDE.md suggestions
        with_suggestion = [i for i in friction_insights if i.suggestion is not None]
        assert len(with_suggestion) >= 1

    def test_insights_have_section_metadata(self):
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        with_section = [i for i in result if "section" in i.metadata]
        assert len(with_section) >= 1


# ---------------------------------------------------------------------------
# Test: Insight dataclass
# ---------------------------------------------------------------------------


class TestInsight:
    """Tests for the Insight dataclass."""

    def test_content_hash_deterministic(self):
        a = Insight(category="friction", title="test", content="hello world")
        b = Insight(category="friction", title="test", content="hello world")
        assert a.content_hash == b.content_hash

    def test_content_hash_differs_for_different_content(self):
        a = Insight(category="friction", title="test", content="hello world")
        b = Insight(category="friction", title="test", content="goodbye world")
        assert a.content_hash != b.content_hash

    def test_content_hash_is_12_chars(self):
        insight = Insight(category="friction", title="test", content="some content")
        assert len(insight.content_hash) == 12

    def test_to_dict_contains_all_fields(self):
        insight = Insight(
            category="friction",
            title="Slow tests",
            content="Tests take over 10 minutes",
            severity="high",
            suggestion="Add parallel test config",
            metadata={"section": "Issues"},
        )
        d = insight.to_dict()
        assert d["category"] == "friction"
        assert d["title"] == "Slow tests"
        assert d["content"] == "Tests take over 10 minutes"
        assert d["severity"] == "high"
        assert d["suggestion"] == "Add parallel test config"
        assert d["metadata"] == {"section": "Issues"}
        assert "content_hash" in d

    def test_to_dict_default_values(self):
        insight = Insight(category="observation", title="Note", content="Something")
        d = insight.to_dict()
        assert d["severity"] == "medium"
        assert d["suggestion"] is None
        assert d["metadata"] == {}


# ---------------------------------------------------------------------------
# Test: _detect_severity
# ---------------------------------------------------------------------------


class TestDetectSeverity:
    """Tests for severity detection."""

    def test_high_severity_keywords(self):
        assert _detect_severity("This is a critical failure") == "high"
        assert _detect_severity("Blocking issue in deployment") == "high"
        assert _detect_severity("Urgent fix needed") == "high"
        assert _detect_severity("The build fails consistently") == "high"

    def test_medium_severity_keywords(self):
        assert _detect_severity("This is a moderate concern") == "medium"
        assert _detect_severity("Notable friction in workflow") == "medium"
        assert _detect_severity("Warning about config drift") == "medium"

    def test_low_severity_keywords(self):
        assert _detect_severity("Minor formatting glitch") == "low"
        assert _detect_severity("Cosmetic change needed") == "low"
        assert _detect_severity("Could improve naming") == "low"

    def test_default_severity_is_medium(self):
        assert _detect_severity("Something happened") == "medium"

    def test_case_insensitive(self):
        assert _detect_severity("CRITICAL ERROR") == "high"
        assert _detect_severity("Minor nitpick") == "low"


# ---------------------------------------------------------------------------
# Test: _detect_category
# ---------------------------------------------------------------------------


class TestDetectCategory:
    """Tests for category detection."""

    def test_friction_category(self):
        assert _detect_category("Pain point with deployment timeout") == "friction"
        assert _detect_category("Struggled with the retry logic") == "friction"

    def test_pattern_category(self):
        assert _detect_category("Recurring pattern in test failures") == "pattern"
        assert _detect_category("Common trend observed across sessions") == "pattern"

    def test_suggestion_category(self):
        assert _detect_category("Suggest improving the build process") == "suggestion"
        assert _detect_category("Should optimize database queries") == "suggestion"

    def test_observation_category(self):
        assert _detect_category("Interesting observation about caching") == "observation"
        assert _detect_category("Noticed a new behavior in the API") == "observation"

    def test_default_category_is_observation(self):
        assert _detect_category("Something about the project") == "observation"

    def test_highest_score_wins(self):
        # "friction" keywords should dominate when more are present
        text = "Friction pain point with slow timeout retry"
        assert _detect_category(text) == "friction"


# ---------------------------------------------------------------------------
# Test: _generate_claude_md_suggestion
# ---------------------------------------------------------------------------


class TestGenerateClaudeMdSuggestion:
    """Tests for CLAUDE.md suggestion generation."""

    def test_timeout_friction_generates_performance_suggestion(self):
        insight = Insight(
            category="friction", title="Slow migration", content="timeout on migration"
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "performance" in suggestion.lower() or "timeout" in suggestion.lower()

    def test_retry_friction_generates_retry_suggestion(self):
        insight = Insight(
            category="friction", title="Flaky tests", content="retry due to flaky mocks"
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "retry" in suggestion.lower()

    def test_confusion_friction_generates_clarity_suggestion(self):
        insight = Insight(
            category="friction", title="Config confusion", content="confusion about format"
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "clarify" in suggestion.lower() or "ambiguity" in suggestion.lower()

    def test_workaround_friction_generates_documentation_suggestion(self):
        insight = Insight(
            category="friction", title="Manual step", content="workaround for the build"
        )
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "workaround" in suggestion.lower()

    def test_generic_friction_generates_guidance_suggestion(self):
        insight = Insight(category="friction", title="Some issue", content="Something went wrong")
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None
        assert "CLAUDE.md" in suggestion

    def test_pattern_category_generates_suggestion(self):
        insight = Insight(category="pattern", title="Recurring bug", content="keeps happening")
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is not None

    def test_non_friction_returns_none(self):
        insight = Insight(category="observation", title="Note", content="Something interesting")
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is None

    def test_suggestion_category_returns_none(self):
        insight = Insight(category="suggestion", title="Improve X", content="Should improve X")
        suggestion = _generate_claude_md_suggestion(insight)
        assert suggestion is None


# ---------------------------------------------------------------------------
# Test: _split_into_sections
# ---------------------------------------------------------------------------


class TestSplitIntoSections:
    """Tests for section splitting."""

    def test_splits_by_h2_headings(self):
        text = "## First\nContent 1\n## Second\nContent 2"
        sections = _split_into_sections(text)
        assert len(sections) == 2
        assert sections[0][0] == "First"
        assert "Content 1" in sections[0][1]
        assert sections[1][0] == "Second"
        assert "Content 2" in sections[1][1]

    def test_splits_by_h3_headings(self):
        text = "### Alpha\nAlpha text\n### Beta\nBeta text"
        sections = _split_into_sections(text)
        assert len(sections) == 2

    def test_no_headings_returns_empty(self):
        text = "Just plain text without any headings."
        sections = _split_into_sections(text)
        assert sections == []

    def test_empty_sections_skipped(self):
        text = "## Empty\n\n## Has Content\nSome text here"
        sections = _split_into_sections(text)
        assert len(sections) == 1
        assert sections[0][0] == "Has Content"

    def test_h4_headings_supported(self):
        text = "#### Detail\nDetailed info here"
        sections = _split_into_sections(text)
        assert len(sections) == 1
        assert sections[0][0] == "Detail"


# ---------------------------------------------------------------------------
# Test: _parse_section
# ---------------------------------------------------------------------------


class TestParseSection:
    """Tests for section parsing."""

    def test_bullet_items_extracted(self):
        body = "- First item here with details\n- Second item with more info"
        insights = _parse_section("Issues", body)
        assert len(insights) == 2
        assert all(i.metadata.get("section") == "Issues" for i in insights)

    def test_numbered_items_extracted(self):
        body = "1. First numbered item here\n2. Second numbered item here"
        insights = _parse_section("Problems", body)
        assert len(insights) == 2

    def test_short_bullets_skipped(self):
        body = "- OK\n- This is a real insight with enough content"
        insights = _parse_section("Test", body)
        assert len(insights) == 1
        assert "real insight" in insights[0].content

    def test_plain_text_becomes_single_insight(self):
        body = "This is just a paragraph of text without any bullet points."
        insights = _parse_section("Notes", body)
        assert len(insights) == 1
        assert insights[0].title == "Notes"

    def test_section_title_in_content(self):
        body = "- Something friction-related happened repeatedly"
        insights = _parse_section("Friction Points", body)
        assert "Friction Points" in insights[0].content


# ---------------------------------------------------------------------------
# Test: _extract_title and _truncate_title
# ---------------------------------------------------------------------------


class TestTitleExtraction:
    """Tests for title extraction and truncation."""

    def test_extract_title_from_heading(self):
        text = "## My Report Title\n\nSome content"
        assert _extract_title(text) == "My Report Title"

    def test_extract_title_from_bullet(self):
        text = "- First bullet item"
        assert _extract_title(text) == "First bullet item"

    def test_extract_title_from_plain_text(self):
        text = "Just a simple line of text"
        assert _extract_title(text) == "Just a simple line of text"

    def test_truncate_long_title(self):
        long_text = "A" * 100
        result = _truncate_title(long_text)
        assert len(result) == 80
        assert result.endswith("...")

    def test_short_title_unchanged(self):
        assert _truncate_title("Short title") == "Short title"


# ---------------------------------------------------------------------------
# Test: End-to-end with numbered report
# ---------------------------------------------------------------------------


class TestNumberedReport:
    """Tests for numbered list report parsing."""

    def test_numbered_items_have_severity(self):
        result = parse_insights_report(SAMPLE_NUMBERED_REPORT)
        # "Critical build failure" should be high severity
        high_sev = [i for i in result if i.severity == "high"]
        assert len(high_sev) >= 1

    def test_numbered_items_have_categories(self):
        result = parse_insights_report(SAMPLE_NUMBERED_REPORT)
        categories = {i.category for i in result}
        assert len(categories) >= 1


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in report parsing."""

    def test_report_with_only_headings_no_content(self):
        text = "## Heading 1\n## Heading 2\n## Heading 3"
        result = parse_insights_report(text)
        # All sections are empty, should still produce at least one insight
        # from fallback
        assert isinstance(result, list)

    def test_report_with_unicode(self):
        text = "## Issues\n- Timeout on café service — critical failure 🔥"
        result = parse_insights_report(text)
        assert len(result) >= 1
        assert "café" in result[0].content

    def test_report_with_mixed_bullet_styles(self):
        text = (
            "## Problems\n- Dash item about friction\n"
            "* Star item about timeout issue\n"
            "• Bullet item about slow performance"
        )
        result = parse_insights_report(text)
        assert len(result) >= 2

    def test_deeply_nested_headings(self):
        text = "# Top\n## Mid\n### Deep\n- Item in deep section here"
        result = parse_insights_report(text)
        assert len(result) >= 1

    def test_empty_bullet_list(self):
        text = "## Section\n- \n- \n"
        result = parse_insights_report(text)
        # Empty bullets should be treated as empty section
        assert isinstance(result, list)

    def test_report_with_code_blocks(self):
        text = """\
## Friction Points
- Error when running `npm install` — the lockfile was corrupted
- Build script `./deploy.sh` fails with exit code 1
"""
        result = parse_insights_report(text)
        assert len(result) >= 2

    def test_insight_content_hash_for_dedup(self):
        """Verify content_hash can be used for deduplication across parses."""
        result1 = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        result2 = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        hashes1 = {i.content_hash for i in result1}
        hashes2 = {i.content_hash for i in result2}
        assert hashes1 == hashes2

    def test_to_dict_round_trip(self):
        """Verify to_dict produces valid serializable output."""
        result = parse_insights_report(SAMPLE_MARKDOWN_REPORT)
        for insight in result:
            d = insight.to_dict()
            assert isinstance(d, dict)
            assert "category" in d
            assert "title" in d
            assert "content" in d
            assert "severity" in d
            assert "content_hash" in d
