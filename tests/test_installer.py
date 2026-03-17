"""Tests for ouroboros-memory installer (install/uninstall CLI commands)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ouroboros_memory.installer import (
    MCP_PERMISSION,
    MCP_SERVER_KEY,
    install_mcp_server,
    uninstall_mcp_server,
)


@pytest.fixture
def settings_path(tmp_path: Path) -> Path:
    """Return a temporary settings.json path."""
    return tmp_path / "settings.json"


class TestInstallMcpServer:
    """Tests for install_mcp_server."""

    def test_install_creates_new_file(self, settings_path: Path) -> None:
        """Install creates settings.json when it doesn't exist."""
        assert not settings_path.exists()

        result = install_mcp_server(settings_path)

        assert result["status"] == "installed"
        assert settings_path.exists()

        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY in settings["mcpServers"]
        entry = settings["mcpServers"][MCP_SERVER_KEY]
        assert entry["command"] == "uvx"
        assert "ouroboros-memory" in entry["args"]

    def test_install_creates_parent_dirs(self, tmp_path: Path) -> None:
        """Install creates parent directories if needed."""
        deep_path = tmp_path / "a" / "b" / "settings.json"
        result = install_mcp_server(deep_path)
        assert result["status"] == "installed"
        assert deep_path.exists()

    def test_install_merges_with_existing_settings(self, settings_path: Path) -> None:
        """Install preserves existing settings when adding MCP entry."""
        existing = {
            "env": {"MY_VAR": "hello"},
            "permissions": {"allow": ["Bash(git:*)"]},
            "hooks": {
                "Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "echo done"}]}]
            },
        }
        settings_path.write_text(json.dumps(existing))

        result = install_mcp_server(settings_path)

        assert result["status"] == "installed"
        settings = json.loads(settings_path.read_text())

        # Existing settings preserved
        assert settings["env"] == {"MY_VAR": "hello"}
        assert "Bash(git:*)" in settings["permissions"]["allow"]
        assert settings["hooks"] == existing["hooks"]

        # New MCP entry added
        assert MCP_SERVER_KEY in settings["mcpServers"]

    def test_install_merges_with_existing_mcp_servers(self, settings_path: Path) -> None:
        """Install doesn't overwrite other MCP servers."""
        existing = {
            "mcpServers": {
                "other-server": {"command": "other", "args": ["--flag"]},
            }
        }
        settings_path.write_text(json.dumps(existing))

        result = install_mcp_server(settings_path)

        assert result["status"] == "installed"
        settings = json.loads(settings_path.read_text())

        # Other server preserved
        assert settings["mcpServers"]["other-server"] == {"command": "other", "args": ["--flag"]}
        # Our server added
        assert MCP_SERVER_KEY in settings["mcpServers"]

    def test_install_already_installed(self, settings_path: Path) -> None:
        """Install detects already-installed server and returns appropriate status."""
        # First install
        install_mcp_server(settings_path)

        # Second install
        result = install_mcp_server(settings_path)
        assert result["status"] == "already_installed"

    def test_install_updates_changed_entry(self, settings_path: Path) -> None:
        """Install updates entry when command/args have changed."""
        existing = {
            "mcpServers": {
                MCP_SERVER_KEY: {
                    "command": "old-command",
                    "args": ["old-arg"],
                }
            }
        }
        settings_path.write_text(json.dumps(existing))

        result = install_mcp_server(settings_path)

        assert result["status"] == "updated"
        settings = json.loads(settings_path.read_text())
        assert settings["mcpServers"][MCP_SERVER_KEY]["command"] == "uvx"

    def test_install_adds_permission(self, settings_path: Path) -> None:
        """Install adds MCP permission to allow list."""
        install_mcp_server(settings_path)

        settings = json.loads(settings_path.read_text())
        assert MCP_PERMISSION in settings["permissions"]["allow"]

    def test_install_does_not_duplicate_permission(self, settings_path: Path) -> None:
        """Install doesn't duplicate permission if already present."""
        existing = {
            "permissions": {"allow": [MCP_PERMISSION]},
        }
        settings_path.write_text(json.dumps(existing))

        install_mcp_server(settings_path)

        settings = json.loads(settings_path.read_text())
        count = settings["permissions"]["allow"].count(MCP_PERMISSION)
        assert count == 1

    def test_install_handles_empty_file(self, settings_path: Path) -> None:
        """Install handles an empty settings.json file."""
        settings_path.write_text("")

        result = install_mcp_server(settings_path)
        assert result["status"] == "installed"

    def test_install_raises_on_invalid_json(self, settings_path: Path) -> None:
        """Install raises RuntimeError on malformed JSON."""
        settings_path.write_text("{invalid json")

        with pytest.raises(RuntimeError, match="Failed to parse"):
            install_mcp_server(settings_path)


class TestUninstallMcpServer:
    """Tests for uninstall_mcp_server."""

    def test_uninstall_removes_entry(self, settings_path: Path) -> None:
        """Uninstall removes the MCP server entry."""
        install_mcp_server(settings_path)
        result = uninstall_mcp_server(settings_path)

        assert result["status"] == "removed"
        settings = json.loads(settings_path.read_text())
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})

    def test_uninstall_removes_permission(self, settings_path: Path) -> None:
        """Uninstall removes the MCP permission from allow list."""
        install_mcp_server(settings_path)
        uninstall_mcp_server(settings_path)

        settings = json.loads(settings_path.read_text())
        assert MCP_PERMISSION not in settings.get("permissions", {}).get("allow", [])

    def test_uninstall_preserves_other_settings(self, settings_path: Path) -> None:
        """Uninstall preserves other settings and MCP servers."""
        existing = {
            "env": {"KEEP": "me"},
            "mcpServers": {
                "other-server": {"command": "other", "args": []},
            },
            "permissions": {"allow": ["Bash(git:*)"]},
        }
        settings_path.write_text(json.dumps(existing))
        install_mcp_server(settings_path)
        uninstall_mcp_server(settings_path)

        settings = json.loads(settings_path.read_text())
        assert settings["env"] == {"KEEP": "me"}
        assert "other-server" in settings["mcpServers"]
        assert "Bash(git:*)" in settings["permissions"]["allow"]

    def test_uninstall_cleans_empty_mcp_servers(self, settings_path: Path) -> None:
        """Uninstall removes mcpServers key when it becomes empty."""
        install_mcp_server(settings_path)
        uninstall_mcp_server(settings_path)

        settings = json.loads(settings_path.read_text())
        assert "mcpServers" not in settings

    def test_uninstall_not_found(self, settings_path: Path) -> None:
        """Uninstall returns not_found when entry doesn't exist."""
        settings_path.write_text(json.dumps({"env": {}}))
        result = uninstall_mcp_server(settings_path)
        assert result["status"] == "not_found"

    def test_uninstall_not_found_no_file(self, settings_path: Path) -> None:
        """Uninstall returns not_found when settings file doesn't exist."""
        result = uninstall_mcp_server(settings_path)
        assert result["status"] == "not_found"


class TestRoundTrip:
    """Test install → uninstall round-trip."""

    def test_install_then_uninstall_restores_original(self, settings_path: Path) -> None:
        """Install then uninstall leaves settings equivalent to original."""
        original = {
            "env": {"FOO": "bar"},
            "permissions": {"allow": ["Bash(git:*)"]},
            "hooks": {"Stop": []},
        }
        settings_path.write_text(json.dumps(original, indent=2) + "\n")

        install_mcp_server(settings_path)
        uninstall_mcp_server(settings_path)

        settings = json.loads(settings_path.read_text())
        # Original keys preserved
        assert settings["env"] == original["env"]
        assert settings["hooks"] == original["hooks"]
        assert "Bash(git:*)" in settings["permissions"]["allow"]
        # Our additions removed
        assert MCP_SERVER_KEY not in settings.get("mcpServers", {})
        assert MCP_PERMISSION not in settings["permissions"]["allow"]
