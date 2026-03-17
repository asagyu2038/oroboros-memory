"""Tests for CLAUDE.md apply logic."""

from __future__ import annotations

from pathlib import Path

from ouroboros_memory.claude_md_applier import (
    IMPROVEMENTS_END,
    IMPROVEMENTS_HEADER,
    IMPROVEMENTS_START,
    _build_improvements_section,
    _extract_existing_improvements,
    _has_improvements_section,
    _merge_improvements,
    apply_improvements,
    remove_improvements_section,
)


class TestHasImprovementsSection:
    def test_detects_section_present(self) -> None:
        content = f"# Project\n{IMPROVEMENTS_START}\nstuff\n{IMPROVEMENTS_END}\n"
        assert _has_improvements_section(content) is True

    def test_detects_section_absent(self) -> None:
        assert _has_improvements_section("# Project\nrules\n") is False

    def test_empty_string(self) -> None:
        assert _has_improvements_section("") is False


class TestExtractExistingImprovements:
    def test_extracts_bullet_items(self) -> None:
        content = (
            f"{IMPROVEMENTS_START}\n"
            f"\n{IMPROVEMENTS_HEADER}\n\nPreamble.\n\n"
            f"- Use longer timeouts for DB ops\n"
            f"- Always run lint before commit\n"
            f"\n{IMPROVEMENTS_END}\n"
        )
        result = _extract_existing_improvements(content)
        assert result == [
            "Use longer timeouts for DB ops",
            "Always run lint before commit",
        ]

    def test_returns_empty_for_no_section(self) -> None:
        assert _extract_existing_improvements("# No section here") == []

    def test_returns_empty_for_empty_section(self) -> None:
        content = f"{IMPROVEMENTS_START}\n\n{IMPROVEMENTS_END}\n"
        assert _extract_existing_improvements(content) == []


class TestMergeImprovements:
    def test_adds_new_items(self) -> None:
        existing = ["Use timeouts"]
        new = ["Add retries"]
        merged = _merge_improvements(existing, new)
        assert merged == ["Use timeouts", "Add retries"]

    def test_deduplicates_case_insensitive(self) -> None:
        existing = ["Use timeouts"]
        new = ["use timeouts"]
        merged = _merge_improvements(existing, new)
        assert merged == ["Use timeouts"]

    def test_deduplicates_ignoring_trailing_punctuation(self) -> None:
        existing = ["Use timeouts"]
        new = ["Use timeouts."]
        merged = _merge_improvements(existing, new)
        assert merged == ["Use timeouts"]

    def test_preserves_order(self) -> None:
        existing = ["A", "B"]
        new = ["C", "D"]
        merged = _merge_improvements(existing, new)
        assert merged == ["A", "B", "C", "D"]

    def test_skips_empty_strings(self) -> None:
        merged = _merge_improvements([], ["", "  ", "Actual item"])
        assert merged == ["Actual item"]

    def test_both_empty(self) -> None:
        assert _merge_improvements([], []) == []


class TestBuildImprovementsSection:
    def test_builds_valid_section(self) -> None:
        section = _build_improvements_section(["Item one", "Item two"])
        assert IMPROVEMENTS_START in section
        assert IMPROVEMENTS_END in section
        assert IMPROVEMENTS_HEADER in section
        assert "- Item one" in section
        assert "- Item two" in section

    def test_empty_list_produces_valid_section(self) -> None:
        section = _build_improvements_section([])
        assert IMPROVEMENTS_START in section
        assert IMPROVEMENTS_END in section


class TestApplyImprovements:
    def test_creates_claude_md_if_missing(self, tmp_path: Path) -> None:
        result = apply_improvements(
            tmp_path,
            ["Add retry logic for flaky tests"],
            create_backup=False,
        )
        assert result["success"] is True
        assert result["applied_count"] == 1
        assert result["total_count"] == 1

        content = (tmp_path / "CLAUDE.md").read_text()
        assert IMPROVEMENTS_START in content
        assert "Add retry logic for flaky tests" in content

    def test_appends_to_existing_claude_md(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# My Project\n\nExisting content.\n")

        result = apply_improvements(
            tmp_path,
            ["Document known slow operations"],
            create_backup=False,
        )
        assert result["success"] is True
        assert result["applied_count"] == 1

        content = claude_md.read_text()
        assert content.startswith("# My Project")
        assert "Existing content." in content
        assert "Document known slow operations" in content

    def test_merges_with_existing_improvements(self, tmp_path: Path) -> None:
        # First apply
        apply_improvements(tmp_path, ["First improvement"], create_backup=False)
        # Second apply with one new, one duplicate
        result = apply_improvements(
            tmp_path,
            ["First improvement", "Second improvement"],
            create_backup=False,
        )
        assert result["success"] is True
        assert result["applied_count"] == 1  # only "Second improvement" is new
        assert result["total_count"] == 2

        content = (tmp_path / "CLAUDE.md").read_text()
        assert content.count("First improvement") == 1
        assert "Second improvement" in content

    def test_no_op_when_all_duplicates(self, tmp_path: Path) -> None:
        apply_improvements(tmp_path, ["Already present"], create_backup=False)
        result = apply_improvements(tmp_path, ["Already present"], create_backup=False)
        assert result["success"] is True
        assert result["applied_count"] == 0
        assert "already present" in result["message"].lower()

    def test_empty_improvements_list(self, tmp_path: Path) -> None:
        result = apply_improvements(tmp_path, [])
        assert result["success"] is False
        assert result["applied_count"] == 0
        assert "No improvements" in result["message"]

    def test_creates_backup(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Original content\n")

        result = apply_improvements(
            tmp_path,
            ["New improvement"],
            create_backup=True,
        )
        assert result["success"] is True
        assert result["backup_path"] is not None

        backup = Path(result["backup_path"])
        assert backup.exists()
        assert backup.read_text() == "# Original content\n"

    def test_no_backup_when_file_does_not_exist(self, tmp_path: Path) -> None:
        result = apply_improvements(tmp_path, ["Something"], create_backup=True)
        assert result["success"] is True
        assert result["backup_path"] is None

    def test_preserves_other_sections(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Project\n\nRules here.\n\n## Other Section\n\nKeep this.\n")

        apply_improvements(tmp_path, ["New rule"], create_backup=False)

        content = claude_md.read_text()
        assert "# Project" in content
        assert "Rules here." in content
        assert "## Other Section" in content
        assert "Keep this." in content
        assert "New rule" in content


class TestRemoveImprovementsSection:
    def test_removes_section(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Project\n\nSome rules.\n")
        apply_improvements(tmp_path, ["Some improvement"], create_backup=False)
        result = remove_improvements_section(tmp_path, create_backup=False)
        assert result["success"] is True

        content = claude_md.read_text()
        assert IMPROVEMENTS_START not in content
        assert "# Project" in content

    def test_preserves_other_content(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Project\n\nKeep this.\n")
        apply_improvements(tmp_path, ["Improvement"], create_backup=False)

        remove_improvements_section(tmp_path, create_backup=False)

        content = claude_md.read_text()
        assert "# Project" in content
        assert "Keep this." in content
        assert IMPROVEMENTS_START not in content

    def test_deletes_empty_file(self, tmp_path: Path) -> None:
        # Create CLAUDE.md with only improvements section
        apply_improvements(tmp_path, ["Only thing"], create_backup=False)
        result = remove_improvements_section(tmp_path, create_backup=False)
        assert result["success"] is True
        assert "deleted empty" in result["message"].lower()
        assert not (tmp_path / "CLAUDE.md").exists()

    def test_no_claude_md(self, tmp_path: Path) -> None:
        result = remove_improvements_section(tmp_path)
        assert result["success"] is False
        assert "No CLAUDE.md" in result["message"]

    def test_no_section_in_claude_md(self, tmp_path: Path) -> None:
        (tmp_path / "CLAUDE.md").write_text("# Normal file\n")
        result = remove_improvements_section(tmp_path)
        assert result["success"] is False
        assert "does not contain" in result["message"]

    def test_creates_backup_on_remove(self, tmp_path: Path) -> None:
        apply_improvements(tmp_path, ["Will be removed"], create_backup=False)
        original_content = (tmp_path / "CLAUDE.md").read_text()

        result = remove_improvements_section(tmp_path, create_backup=True)
        assert result["success"] is True
        assert result["backup_path"] is not None

        backup = Path(result["backup_path"])
        assert backup.exists()
        assert backup.read_text() == original_content

    def test_roundtrip(self, tmp_path: Path) -> None:
        """Apply then remove should leave original content intact."""
        claude_md = tmp_path / "CLAUDE.md"
        original = "# My Project\n\nOriginal content.\n"
        claude_md.write_text(original)

        apply_improvements(tmp_path, ["Temporary improvement"], create_backup=False)
        assert IMPROVEMENTS_START in claude_md.read_text()

        remove_improvements_section(tmp_path, create_backup=False)
        result = claude_md.read_text()
        assert IMPROVEMENTS_START not in result
        assert "# My Project" in result
        assert "Original content." in result
