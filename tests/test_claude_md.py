"""Tests for CLAUDE.md management in ouroboros-memory CLI."""

from __future__ import annotations

from pathlib import Path

from ouroboros_memory.cli.claude_md import (
    CLAUDE_MD_RULES,
    SECTION_END,
    SECTION_START,
    append_to_claude_md,
    has_ouroboros_memory_section,
    remove_from_claude_md,
)


class TestHasOuroborosMemorySection:
    """Tests for duplicate detection."""

    def test_detects_section_present(self) -> None:
        content = f"Some stuff\n{SECTION_START}\nrules\n{SECTION_END}\n"
        assert has_ouroboros_memory_section(content) is True

    def test_detects_section_absent(self) -> None:
        content = "# My Project\n\nSome rules here.\n"
        assert has_ouroboros_memory_section(content) is False

    def test_empty_content(self) -> None:
        assert has_ouroboros_memory_section("") is False

    def test_partial_marker_not_detected(self) -> None:
        content = "<!-- ouroboros-memory -->"
        assert has_ouroboros_memory_section(content) is False


class TestAppendToClaudeMd:
    """Tests for appending rules to CLAUDE.md."""

    def test_creates_new_claude_md(self, tmp_path: Path) -> None:
        modified, msg = append_to_claude_md(tmp_path)
        assert modified is True
        assert "Added" in msg

        claude_md = tmp_path / "CLAUDE.md"
        assert claude_md.exists()
        content = claude_md.read_text()
        assert SECTION_START in content
        assert SECTION_END in content
        assert "store_session" in content
        assert "recall_context" in content

    def test_appends_to_existing_claude_md(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# My Project\n\nExisting rules.\n")

        modified, msg = append_to_claude_md(tmp_path)
        assert modified is True

        content = claude_md.read_text()
        assert content.startswith("# My Project")
        assert "Existing rules." in content
        assert SECTION_START in content

    def test_skips_if_already_present(self, tmp_path: Path) -> None:
        # First install
        append_to_claude_md(tmp_path)
        content_after_first = (tmp_path / "CLAUDE.md").read_text()

        # Second install - should be a no-op
        modified, msg = append_to_claude_md(tmp_path)
        assert modified is False
        assert "already contains" in msg

        content_after_second = (tmp_path / "CLAUDE.md").read_text()
        assert content_after_first == content_after_second

    def test_appends_to_file_without_trailing_newline(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# No trailing newline")

        modified, _ = append_to_claude_md(tmp_path)
        assert modified is True

        content = claude_md.read_text()
        # Should have proper separation
        assert "# No trailing newline\n" in content
        assert SECTION_START in content

    def test_rules_contain_all_tools(self, tmp_path: Path) -> None:
        append_to_claude_md(tmp_path)
        content = (tmp_path / "CLAUDE.md").read_text()

        for tool in [
            "store_session",
            "recall_context",
            "forget",
            "list_sessions",
            "status",
            "insights_digest",
        ]:
            assert tool in content, f"Missing tool: {tool}"

    def test_rules_contain_env_info(self, tmp_path: Path) -> None:
        append_to_claude_md(tmp_path)
        content = (tmp_path / "CLAUDE.md").read_text()
        assert "VOYAGE_API_KEY" in content
        assert "~/.ouroboros-memory/memory.db" in content


class TestRemoveFromClaudeMd:
    """Tests for removing rules from CLAUDE.md."""

    def test_removes_section(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text(f"# Project\n\n{CLAUDE_MD_RULES}\n")

        modified, msg = remove_from_claude_md(tmp_path)
        assert modified is True
        assert "Removed" in msg

        content = claude_md.read_text()
        assert SECTION_START not in content
        assert SECTION_END not in content

    def test_preserves_other_content(self, tmp_path: Path) -> None:
        # Install first
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# My Project\n\nKeep this.\n")
        append_to_claude_md(tmp_path)

        # Then remove
        modified, _ = remove_from_claude_md(tmp_path)
        assert modified is True

        content = claude_md.read_text()
        assert "# My Project" in content
        assert "Keep this." in content
        assert SECTION_START not in content

    def test_deletes_empty_file_after_removal(self, tmp_path: Path) -> None:
        # Create CLAUDE.md with only our section
        append_to_claude_md(tmp_path)
        assert (tmp_path / "CLAUDE.md").exists()

        modified, msg = remove_from_claude_md(tmp_path)
        assert modified is True
        assert "deleted empty" in msg
        assert not (tmp_path / "CLAUDE.md").exists()

    def test_no_claude_md(self, tmp_path: Path) -> None:
        modified, msg = remove_from_claude_md(tmp_path)
        assert modified is False
        assert "No CLAUDE.md" in msg

    def test_no_section_in_claude_md(self, tmp_path: Path) -> None:
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Just a normal file\n")

        modified, msg = remove_from_claude_md(tmp_path)
        assert modified is False
        assert "does not contain" in msg

    def test_roundtrip(self, tmp_path: Path) -> None:
        """Install then uninstall should leave no trace."""
        claude_md = tmp_path / "CLAUDE.md"
        original = "# My Project\n\nSome content here.\n"
        claude_md.write_text(original)

        append_to_claude_md(tmp_path)
        assert SECTION_START in claude_md.read_text()

        remove_from_claude_md(tmp_path)
        result = claude_md.read_text()
        assert SECTION_START not in result
        assert "# My Project" in result
        assert "Some content here." in result
