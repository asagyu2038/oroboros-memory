"""Tests for CLAUDE.md suggestion approval flow.

Covers:
- Suggestion building: raw strings → Suggestion objects with IDs
- Review formatting: human-readable presentation of suggestions
- Decision processing: accept/reject per suggestion
- CLAUDE.md writing: accepted suggestions appended correctly
- Edge cases: empty decisions, unknown IDs, invalid actions
- Replacement: existing insights section updated on re-apply
"""

from __future__ import annotations

from pathlib import Path

from ouroboros_memory.tools.suggest_claude_md import (
    INSIGHTS_SECTION_END,
    INSIGHTS_SECTION_START,
    Suggestion,
    _build_claude_md_block,
    _write_to_claude_md,
    apply_claude_md_suggestions,
    build_suggestions_for_review,
    format_suggestions_for_review,
)

# ──────────────────────────────────────────────
# build_suggestions_for_review Tests
# ──────────────────────────────────────────────


class TestBuildSuggestionsForReview:
    """Tests for converting raw suggestion strings to Suggestion objects."""

    def test_empty_list(self):
        result = build_suggestions_for_review([])
        assert result == []

    def test_single_suggestion(self):
        suggestions = build_suggestions_for_review(["Add timeout guidance to CLAUDE.md"])
        assert len(suggestions) == 1
        assert suggestions[0].content == "Add timeout guidance to CLAUDE.md"
        assert suggestions[0].status == "pending"
        assert suggestions[0].id.startswith("s-1-")

    def test_multiple_suggestions_have_unique_ids(self):
        suggestions = build_suggestions_for_review(
            [
                "Add timeout guidance",
                "Document retry strategy",
                "Clarify conventions",
            ]
        )
        assert len(suggestions) == 3
        ids = {s.id for s in suggestions}
        assert len(ids) == 3  # All unique

    def test_deterministic_ids(self):
        """Same content produces same IDs across calls."""
        s1 = build_suggestions_for_review(["Same suggestion text"])
        s2 = build_suggestions_for_review(["Same suggestion text"])
        assert s1[0].id == s2[0].id

    def test_insight_metadata_propagated(self):
        suggestions = build_suggestions_for_review(
            ["Fix timeout"],
            insights=[{"category": "pattern", "severity": "high"}],
        )
        assert suggestions[0].category == "pattern"
        assert suggestions[0].severity == "high"

    def test_missing_insights_uses_defaults(self):
        suggestions = build_suggestions_for_review(["Fix timeout"])
        assert suggestions[0].category == "friction"
        assert suggestions[0].severity == "medium"

    def test_fewer_insights_than_suggestions(self):
        suggestions = build_suggestions_for_review(
            ["Fix A", "Fix B"],
            insights=[{"category": "pattern", "severity": "low"}],
        )
        assert suggestions[0].category == "pattern"
        assert suggestions[1].category == "friction"  # default


# ──────────────────────────────────────────────
# format_suggestions_for_review Tests
# ──────────────────────────────────────────────


class TestFormatSuggestionsForReview:
    """Tests for formatting suggestions for user presentation."""

    def test_empty_suggestions(self):
        result = format_suggestions_for_review([])
        assert "No CLAUDE.md improvement suggestions" in result

    def test_single_suggestion_formatted(self):
        suggestions = [
            Suggestion(
                id="s-1-abc",
                content="Add timeout guidance to CLAUDE.md",
                category="friction",
                severity="high",
            )
        ]
        result = format_suggestions_for_review(suggestions)
        assert "s-1-abc" in result
        assert "timeout guidance" in result
        assert "friction" in result
        assert "high" in result
        assert "🔴" in result  # high severity icon

    def test_multiple_suggestions_all_listed(self):
        suggestions = [
            Suggestion(id="s-1-aaa", content="Suggestion A", severity="high"),
            Suggestion(id="s-2-bbb", content="Suggestion B", severity="medium"),
            Suggestion(id="s-3-ccc", content="Suggestion C", severity="low"),
        ]
        result = format_suggestions_for_review(suggestions)
        assert "s-1-aaa" in result
        assert "s-2-bbb" in result
        assert "s-3-ccc" in result
        assert "3 suggestion(s)" in result
        assert "🔴" in result
        assert "🟡" in result
        assert "🟢" in result

    def test_contains_usage_instructions(self):
        suggestions = [Suggestion(id="s-1-abc", content="Some suggestion")]
        result = format_suggestions_for_review(suggestions)
        assert "apply_claude_md_suggestions" in result
        assert "accept" in result
        assert "reject" in result


# ──────────────────────────────────────────────
# Suggestion Dataclass Tests
# ──────────────────────────────────────────────


class TestSuggestion:
    """Tests for the Suggestion dataclass."""

    def test_default_status_is_pending(self):
        s = Suggestion(id="s-1-x", content="Fix it")
        assert s.status == "pending"

    def test_to_dict(self):
        s = Suggestion(
            id="s-1-x",
            content="Fix it",
            category="friction",
            severity="high",
            status="accepted",
        )
        d = s.to_dict()
        assert d == {
            "id": "s-1-x",
            "content": "Fix it",
            "category": "friction",
            "severity": "high",
            "status": "accepted",
        }


# ──────────────────────────────────────────────
# apply_claude_md_suggestions Tests
# ──────────────────────────────────────────────


class TestApplyClaudeMdSuggestions:
    """Tests for processing accept/reject decisions and writing to CLAUDE.md."""

    def _make_suggestions(self) -> list[Suggestion]:
        return [
            Suggestion(id="s-1-aaa", content="Add timeout guidance"),
            Suggestion(id="s-2-bbb", content="Document retry strategy"),
            Suggestion(id="s-3-ccc", content="Clarify config conventions"),
        ]

    def test_accept_all(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "accept"},
            {"id": "s-2-bbb", "action": "accept"},
            {"id": "s-3-ccc", "action": "accept"},
        ]
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert result["success"] is True
        assert len(result["accepted"]) == 3
        assert len(result["rejected"]) == 0
        assert "Applied 3 suggestion(s)" in result["message"]

        # CLAUDE.md should be created
        claude_md = tmp_path / "CLAUDE.md"
        assert claude_md.exists()
        content = claude_md.read_text()
        assert "timeout guidance" in content
        assert "retry strategy" in content
        assert "config conventions" in content

    def test_reject_all(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "reject"},
            {"id": "s-2-bbb", "action": "reject"},
            {"id": "s-3-ccc", "action": "reject"},
        ]
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert result["success"] is True
        assert len(result["accepted"]) == 0
        assert len(result["rejected"]) == 3
        assert "rejected" in result["message"].lower()

        # CLAUDE.md should NOT be created
        claude_md = tmp_path / "CLAUDE.md"
        assert not claude_md.exists()

    def test_mixed_decisions(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "accept"},
            {"id": "s-2-bbb", "action": "reject"},
            {"id": "s-3-ccc", "action": "accept"},
        ]
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert result["success"] is True
        assert len(result["accepted"]) == 2
        assert len(result["rejected"]) == 1
        assert "s-1-aaa" in result["accepted"]
        assert "s-3-ccc" in result["accepted"]
        assert "s-2-bbb" in result["rejected"]

        content = (tmp_path / "CLAUDE.md").read_text()
        assert "timeout guidance" in content
        assert "config conventions" in content
        assert "retry strategy" not in content

    def test_missing_decisions_default_to_reject(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "accept"},
            # s-2-bbb and s-3-ccc not mentioned
        ]
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert len(result["accepted"]) == 1
        assert len(result["rejected"]) == 2

    def test_unknown_ids_skipped(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "accept"},
            {"id": "unknown-id", "action": "accept"},
        ]
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert "unknown-id" in result["skipped"]
        assert len(result["accepted"]) == 1

    def test_invalid_action_defaults_to_reject(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "maybe"},
        ]
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert len(result["accepted"]) == 0
        assert "s-1-aaa" in result["rejected"]

    def test_empty_decisions(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=[],
        )
        assert len(result["accepted"]) == 0
        assert len(result["rejected"]) == 3

    def test_empty_suggestions(self, tmp_path: Path):
        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=[],
            decisions=[],
        )
        assert result["success"] is True
        assert "No suggestions" in result["message"]

    def test_appends_to_existing_claude_md(self, tmp_path: Path):
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# My Project\n\nExisting content.\n")

        suggestions = [Suggestion(id="s-1-x", content="Add timeout guidance")]
        decisions = [{"id": "s-1-x", "action": "accept"}]

        apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )

        content = claude_md.read_text()
        assert "# My Project" in content
        assert "Existing content." in content
        assert "timeout guidance" in content
        assert INSIGHTS_SECTION_START in content

    def test_replaces_existing_insights_section(self, tmp_path: Path):
        claude_md = tmp_path / "CLAUDE.md"
        old_block = (
            f"# Project\n\n"
            f"{INSIGHTS_SECTION_START}\n"
            f"## Insights-Based Guidance\n"
            f"- Old suggestion\n"
            f"{INSIGHTS_SECTION_END}\n"
        )
        claude_md.write_text(old_block)

        suggestions = [Suggestion(id="s-1-x", content="New suggestion")]
        decisions = [{"id": "s-1-x", "action": "accept"}]

        apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )

        content = claude_md.read_text()
        assert "Old suggestion" not in content
        assert "New suggestion" in content
        # Only one insights section
        assert content.count(INSIGHTS_SECTION_START) == 1

    def test_suggestion_status_updated(self, tmp_path: Path):
        suggestions = self._make_suggestions()
        decisions = [
            {"id": "s-1-aaa", "action": "accept"},
            {"id": "s-2-bbb", "action": "reject"},
        ]
        apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )
        assert suggestions[0].status == "accepted"
        assert suggestions[1].status == "rejected"
        assert suggestions[2].status == "rejected"  # default


# ──────────────────────────────────────────────
# _build_claude_md_block Tests
# ──────────────────────────────────────────────


class TestBuildClaudeMdBlock:
    """Tests for the CLAUDE.md block builder."""

    def test_block_has_markers(self):
        accepted = [Suggestion(id="s-1-x", content="Fix timeout")]
        block = _build_claude_md_block(accepted)
        assert INSIGHTS_SECTION_START in block
        assert INSIGHTS_SECTION_END in block

    def test_block_contains_suggestions(self):
        accepted = [
            Suggestion(id="s-1-x", content="Fix timeout"),
            Suggestion(id="s-2-y", content="Add retry docs"),
        ]
        block = _build_claude_md_block(accepted)
        assert "- Fix timeout" in block
        assert "- Add retry docs" in block

    def test_block_has_header(self):
        accepted = [Suggestion(id="s-1-x", content="Fix it")]
        block = _build_claude_md_block(accepted)
        assert "## Insights-Based Guidance" in block


# ──────────────────────────────────────────────
# _write_to_claude_md Tests
# ──────────────────────────────────────────────


class TestWriteToClaudeMd:
    """Tests for writing insights blocks to CLAUDE.md."""

    def test_creates_new_file(self, tmp_path: Path):
        block = f"{INSIGHTS_SECTION_START}\n- Test\n{INSIGHTS_SECTION_END}"
        _write_to_claude_md(str(tmp_path), block)
        assert (tmp_path / "CLAUDE.md").exists()
        content = (tmp_path / "CLAUDE.md").read_text()
        assert "Test" in content

    def test_appends_to_existing(self, tmp_path: Path):
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Project\n")
        block = f"{INSIGHTS_SECTION_START}\n- Test\n{INSIGHTS_SECTION_END}"
        _write_to_claude_md(str(tmp_path), block)
        content = claude_md.read_text()
        assert "# Project" in content
        assert "Test" in content

    def test_replaces_existing_section(self, tmp_path: Path):
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text(
            f"# Project\n\n{INSIGHTS_SECTION_START}\n- Old\n{INSIGHTS_SECTION_END}\n\n# Footer\n"
        )
        block = f"{INSIGHTS_SECTION_START}\n- New\n{INSIGHTS_SECTION_END}"
        _write_to_claude_md(str(tmp_path), block)
        content = claude_md.read_text()
        assert "Old" not in content
        assert "New" in content
        assert "# Footer" in content


# ──────────────────────────────────────────────
# Integration: insights_digest → review → apply
# ──────────────────────────────────────────────


class TestEndToEndApprovalFlow:
    """End-to-end tests for the full approval flow."""

    def test_full_flow_build_review_apply(self, tmp_path: Path):
        """Simulate the full two-phase MCP flow."""
        # Phase 1: insights_digest returns suggestions
        raw_suggestions = [
            "Add performance guidance to CLAUDE.md: Document known slow operations",
            "Add retry strategy to CLAUDE.md: Document expected intermittent behaviors",
        ]
        insights = [
            {"category": "friction", "severity": "high"},
            {"category": "pattern", "severity": "medium"},
        ]

        # Build suggestions for review
        suggestions = build_suggestions_for_review(raw_suggestions, insights)
        assert len(suggestions) == 2

        # Format for user
        review_text = format_suggestions_for_review(suggestions)
        assert "performance guidance" in review_text
        assert "retry strategy" in review_text

        # Phase 2: User accepts first, rejects second
        decisions = [
            {"id": suggestions[0].id, "action": "accept"},
            {"id": suggestions[1].id, "action": "reject"},
        ]

        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )

        assert result["success"] is True
        assert len(result["accepted"]) == 1
        assert len(result["rejected"]) == 1

        # Verify CLAUDE.md content
        content = (tmp_path / "CLAUDE.md").read_text()
        assert "performance guidance" in content
        assert "retry strategy" not in content

    def test_flow_with_no_suggestions(self, tmp_path: Path):
        """Flow handles zero suggestions gracefully."""
        suggestions = build_suggestions_for_review([])
        review_text = format_suggestions_for_review(suggestions)
        assert "No CLAUDE.md improvement suggestions" in review_text

        result = apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=[],
        )
        assert result["success"] is True
        assert "No suggestions" in result["message"]

    def test_flow_preserves_existing_claude_md(self, tmp_path: Path):
        """Approved suggestions don't destroy existing CLAUDE.md content."""
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# My Project\n\nImportant existing rules.\n")

        suggestions = build_suggestions_for_review(["Add timeout docs"])
        decisions = [{"id": suggestions[0].id, "action": "accept"}]

        apply_claude_md_suggestions(
            project_path=str(tmp_path),
            suggestions=suggestions,
            decisions=decisions,
        )

        content = claude_md.read_text()
        assert "# My Project" in content
        assert "Important existing rules." in content
        assert "timeout docs" in content
