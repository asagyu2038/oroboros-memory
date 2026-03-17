"""Tests for ouroboros-memory CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ouroboros_memory.cli import main
from ouroboros_memory.cli.claude_md import SECTION_END, SECTION_START
from ouroboros_memory.installer import MCP_PERMISSION, MCP_SERVER_KEY


@pytest.fixture
def settings_path(tmp_path: Path) -> Path:
    return tmp_path / "settings.json"


@pytest.fixture
def project_path(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    return project


def _uninstall_args(
    settings_path: Path, project_path: Path, *, dry_run: bool = False, yes: bool = True
) -> list[str]:
    """Build uninstall CLI args with common flags."""
    args = ["uninstall", "--settings-path", str(settings_path), "--project", str(project_path)]
    if dry_run:
        args.append("--dry-run")
    if yes:
        args.append("--yes")
    return args


class TestCLI:
    """Tests for the CLI entry point."""

    def test_no_command_returns_1(self) -> None:
        """Running without a command prints help and returns 1."""
        assert main([]) == 1


class TestUninstallMCP:
    """Tests for MCP server entry removal from settings.json."""

    def test_uninstall_removes_mcp_entry(self, settings_path: Path, project_path: Path) -> None:
        """Uninstall should remove the ouroboros-memory MCP server entry."""
        # First install
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY in settings["mcpServers"]

        # Then uninstall
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})

    def test_uninstall_preserves_other_servers(
        self, settings_path: Path, project_path: Path
    ) -> None:
        """Uninstall should not touch other MCP server entries."""
        # Setup with our entry + another
        settings_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        MCP_SERVER_KEY: {"command": "uv", "args": []},
                        "other-server": {"command": "node", "args": ["server.js"]},
                    }
                }
            )
        )

        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings["mcpServers"]
        assert "other-server" in settings["mcpServers"]

    def test_uninstall_cleans_empty_mcp_servers(
        self, settings_path: Path, project_path: Path
    ) -> None:
        """If ouroboros-memory was the only server, mcpServers is removed."""
        settings_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        MCP_SERVER_KEY: {"command": "uv", "args": []},
                    }
                }
            )
        )

        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert "mcpServers" not in settings

    def test_uninstall_removes_permission(self, settings_path: Path, project_path: Path) -> None:
        """Uninstall should also remove the MCP permission from the allow list."""
        # Install first to add permission
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        settings = json.loads(settings_path.read_text())
        assert MCP_PERMISSION in settings["permissions"]["allow"]

        # Uninstall
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_PERMISSION not in settings.get("permissions", {}).get("allow", [])

    def test_uninstall_not_found(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Uninstall prints 'Nothing to uninstall' when no artifacts exist."""
        settings_path.write_text("{}")
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        captured = capsys.readouterr()
        assert "Nothing to uninstall" in captured.out

    def test_uninstall_no_settings_file(self, tmp_path: Path, project_path: Path) -> None:
        """Uninstall should succeed gracefully when settings file doesn't exist."""
        nonexistent = tmp_path / "nonexistent" / "settings.json"
        ret = main(_uninstall_args(nonexistent, project_path))
        assert ret == 0


class TestUninstallClaudeMD:
    """Tests for CLAUDE.md rules removal."""

    def test_uninstall_removes_claude_md_rules(
        self, settings_path: Path, project_path: Path
    ) -> None:
        """Uninstall should remove the ouroboros-memory rules block from CLAUDE.md."""
        # Install first
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        claude_md = project_path / "CLAUDE.md"
        assert claude_md.exists()
        assert SECTION_START in claude_md.read_text()

        # Uninstall
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        # File should be removed since it only had our rules
        assert not claude_md.exists()

    def test_uninstall_preserves_existing_claude_md_content(
        self, settings_path: Path, project_path: Path
    ) -> None:
        """Uninstall should preserve existing CLAUDE.md content outside our markers."""
        # Write existing content first
        claude_md = project_path / "CLAUDE.md"
        claude_md.write_text("# My Project\n\nExisting rules here.\n")

        # Install (appends our section)
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        content = claude_md.read_text()
        assert SECTION_START in content
        assert "My Project" in content

        # Uninstall
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        remaining = claude_md.read_text()
        assert SECTION_START not in remaining
        assert SECTION_END not in remaining
        assert "My Project" in remaining
        assert "Existing rules here." in remaining

    def test_uninstall_no_claude_md(self, settings_path: Path, project_path: Path) -> None:
        """Uninstall should succeed when CLAUDE.md doesn't exist."""
        settings_path.write_text("{}")
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0

    def test_uninstall_claude_md_without_our_rules(
        self, settings_path: Path, project_path: Path
    ) -> None:
        """Uninstall should not modify CLAUDE.md that doesn't contain our rules."""
        claude_md = project_path / "CLAUDE.md"
        original = "# Existing content\n\nSome rules.\n"
        claude_md.write_text(original)
        settings_path.write_text("{}")

        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        assert claude_md.read_text() == original


class TestRemoveAlias:
    """Tests for the 'remove' command alias."""

    def test_remove_alias_works(self, settings_path: Path, project_path: Path) -> None:
        """The 'remove' alias should call the same uninstall logic."""
        # Install first
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY in settings["mcpServers"]

        # Remove (alias for uninstall) — pass --yes to skip prompt
        ret = main(
            [
                "remove",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--yes",
            ]
        )
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})


class TestInstallUninstallRoundTrip:
    """End-to-end install/uninstall round trip tests."""

    def test_full_round_trip(self, settings_path: Path, project_path: Path) -> None:
        """Install then uninstall should leave no ouroboros-memory traces."""
        # Install
        ret = main(
            ["install", "--settings-path", str(settings_path), "--project", str(project_path)]
        )
        assert ret == 0

        # Verify install
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY in settings["mcpServers"]
        claude_md = project_path / "CLAUDE.md"
        assert claude_md.exists()
        assert SECTION_START in claude_md.read_text()

        # Uninstall
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0

        # Verify uninstall
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})
        # CLAUDE.md should be gone (it only had our content)
        assert not claude_md.exists()

    def test_round_trip_with_existing_content(
        self, settings_path: Path, project_path: Path
    ) -> None:
        """Install/uninstall preserves pre-existing settings and CLAUDE.md content."""
        # Pre-existing settings
        settings_path.write_text(
            json.dumps(
                {
                    "mcpServers": {"other": {"command": "node"}},
                    "permissions": {"allow": ["Bash(git:*)"]},
                }
            )
        )

        # Pre-existing CLAUDE.md
        claude_md = project_path / "CLAUDE.md"
        claude_md.write_text("# Existing rules\n")

        # Install
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        # Uninstall
        main(_uninstall_args(settings_path, project_path))

        # Verify: other server preserved
        settings = json.loads(settings_path.read_text())
        assert "other" in settings["mcpServers"]
        assert "Bash(git:*)" in settings["permissions"]["allow"]

        # Verify: existing CLAUDE.md content preserved
        remaining = claude_md.read_text()
        assert "Existing rules" in remaining
        assert SECTION_START not in remaining

    def test_idempotent_uninstall(self, settings_path: Path, project_path: Path) -> None:
        """Running uninstall twice should not error."""
        # Install
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        # Uninstall twice
        ret1 = main(_uninstall_args(settings_path, project_path))
        ret2 = main(_uninstall_args(settings_path, project_path))
        assert ret1 == 0
        assert ret2 == 0


class TestDryRun:
    """Tests for --dry-run flag on uninstall."""

    def test_dry_run_shows_artifacts_without_removing(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--dry-run should list artifacts but not remove them."""
        # Install first
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        settings_before = settings_path.read_text()
        claude_md = project_path / "CLAUDE.md"
        claude_md_before = claude_md.read_text()

        # Dry run
        ret = main(_uninstall_args(settings_path, project_path, dry_run=True))
        assert ret == 0

        captured = capsys.readouterr()
        # Should list each artifact type
        assert "MCP server entry" in captured.out
        assert "MCP permission" in captured.out
        assert "CLAUDE.md rules" in captured.out
        assert "Dry run" in captured.out

        # Nothing should have changed
        assert settings_path.read_text() == settings_before
        assert claude_md.read_text() == claude_md_before

    def test_dry_run_with_no_artifacts(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--dry-run with no artifacts prints 'nothing to uninstall'."""
        settings_path.write_text("{}")
        ret = main(_uninstall_args(settings_path, project_path, dry_run=True))
        assert ret == 0
        captured = capsys.readouterr()
        assert "Nothing to uninstall" in captured.out

    def test_dry_run_partial_artifacts(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--dry-run with only MCP entry (no CLAUDE.md) shows only that artifact."""
        settings_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        MCP_SERVER_KEY: {"command": "uvx", "args": []},
                    }
                }
            )
        )

        ret = main(_uninstall_args(settings_path, project_path, dry_run=True))
        assert ret == 0
        captured = capsys.readouterr()
        assert "MCP server entry" in captured.out
        assert "CLAUDE.md rules" not in captured.out
        assert "Dry run" in captured.out

    def test_dry_run_on_remove_alias(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--dry-run should also work with the 'remove' alias."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        ret = main(
            [
                "remove",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--dry-run",
            ]
        )
        assert ret == 0
        captured = capsys.readouterr()
        assert "Dry run" in captured.out


class TestConfirmationPrompt:
    """Tests for the interactive confirmation prompt on uninstall."""

    def test_confirm_yes_proceeds(self, settings_path: Path, project_path: Path) -> None:
        """Typing 'y' at prompt should proceed with uninstall."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        with patch("builtins.input", return_value="y"):
            ret = main(_uninstall_args(settings_path, project_path, yes=False))
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})

    def test_confirm_yes_full_word(self, settings_path: Path, project_path: Path) -> None:
        """Typing 'yes' at prompt should also proceed."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        with patch("builtins.input", return_value="yes"):
            ret = main(_uninstall_args(settings_path, project_path, yes=False))
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})

    def test_confirm_no_aborts(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Typing 'n' at prompt should abort without making changes."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        settings_before = settings_path.read_text()

        with patch("builtins.input", return_value="n"):
            ret = main(_uninstall_args(settings_path, project_path, yes=False))
        assert ret == 1
        captured = capsys.readouterr()
        assert "Aborted" in captured.out
        # Nothing changed
        assert settings_path.read_text() == settings_before

    def test_confirm_empty_aborts(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Pressing Enter (empty input) should abort (default is No)."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        with patch("builtins.input", return_value=""):
            ret = main(_uninstall_args(settings_path, project_path, yes=False))
        assert ret == 1
        captured = capsys.readouterr()
        assert "Aborted" in captured.out

    def test_confirm_eof_aborts(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """EOFError (piped stdin) should abort gracefully."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        with patch("builtins.input", side_effect=EOFError):
            ret = main(_uninstall_args(settings_path, project_path, yes=False))
        assert ret == 1
        captured = capsys.readouterr()
        assert "Aborted" in captured.out

    def test_confirm_keyboard_interrupt_aborts(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Ctrl-C should abort gracefully."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        with patch("builtins.input", side_effect=KeyboardInterrupt):
            ret = main(_uninstall_args(settings_path, project_path, yes=False))
        assert ret == 1
        captured = capsys.readouterr()
        assert "Aborted" in captured.out

    def test_yes_flag_skips_prompt(self, settings_path: Path, project_path: Path) -> None:
        """--yes should skip the confirmation prompt entirely."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        # If input() were called, it would raise — proving --yes skips it
        with patch("builtins.input", side_effect=AssertionError("input() should not be called")):
            ret = main(_uninstall_args(settings_path, project_path, yes=True))
        assert ret == 0

    def test_short_yes_flag(self, settings_path: Path, project_path: Path) -> None:
        """-y should work as short form of --yes."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        ret = main(
            [
                "uninstall",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "-y",
            ]
        )
        assert ret == 0
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})


class TestVerifyCleanup:
    """Tests for post-uninstall cleanup verification."""

    def test_successful_cleanup_message(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Successful uninstall shows 'all artifacts removed' message."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])
        ret = main(_uninstall_args(settings_path, project_path))
        assert ret == 0
        captured = capsys.readouterr()
        assert "successfully removed" in captured.out

    def test_verify_detects_incomplete_cleanup(
        self, settings_path: Path, project_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """If uninstall_mcp_server fails to remove entry, verification catches it."""
        main(["install", "--settings-path", str(settings_path), "--project", str(project_path)])

        # Patch uninstall_mcp_server to be a no-op (pretend it succeeded but didn't remove)
        with patch("ouroboros_memory.cli.uninstall_mcp_server", return_value={"status": "removed"}):
            ret = main(_uninstall_args(settings_path, project_path))

        # MCP entry is still there because we patched the actual removal
        assert ret == 1
        captured = capsys.readouterr()
        assert "not fully cleaned up" in captured.err
