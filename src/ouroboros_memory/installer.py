"""Install/uninstall ouroboros-memory MCP server into Claude Code config.

Supports two config formats:
- mcp.json: Modern Claude Code MCP config (mcpServers only)
- settings.json: Legacy format (mcpServers alongside other settings, with permissions)

Handles:
- Creating config file if it doesn't exist
- Detecting existing mcpServers section and merging
- Preserving all existing user settings (non-destructive merge)
- Detecting if ouroboros-memory is already configured
- Updating the entry if the command/args have changed
- Atomic writes to prevent corruption
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

# The MCP server key used in config
MCP_SERVER_KEY = "ouroboros-memory"

# Permission entry for the MCP server (used in settings.json format)
MCP_PERMISSION = f"mcp__{MCP_SERVER_KEY}"


def get_mcp_config_path(scope: str = "user") -> Path:
    """Return the path to the MCP config file.

    Args:
        scope: "user" for ~/.claude/mcp.json, "project" for .mcp.json in cwd.
    """
    if scope == "project":
        return Path.cwd() / ".mcp.json"
    return Path.home() / ".claude" / "mcp.json"


def get_settings_path(scope: str = "user") -> Path:
    """Return the path to Claude Code settings.json.

    Args:
        scope: "user" for ~/.claude/settings.json, "project" for .claude/settings.json in cwd.
    """
    if scope == "project":
        return Path.cwd() / ".claude" / "settings.json"
    return Path.home() / ".claude" / "settings.json"


def build_mcp_entry() -> dict[str, Any]:
    """Build the MCP server entry for config files."""
    return {
        "command": "uvx",
        "args": ["--from", "ouroboros-memory", "ouroboros-memory", "serve"],
    }


def _read_json(path: Path) -> dict[str, Any]:
    """Read and parse a JSON file, returning empty dict if not found."""
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return {}
        return dict(json.loads(text))
    except (json.JSONDecodeError, OSError) as e:
        raise RuntimeError(f"Failed to parse {path}: {e}") from e


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write dict to JSON file atomically, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    try:
        tmp_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        shutil.move(str(tmp_path), str(path))
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise


def install_mcp_server(config_path: Path) -> dict[str, Any]:
    """Install the ouroboros-memory MCP server entry into a config file.

    Works with both mcp.json and settings.json formats.

    This function:
    1. Reads the existing config (or starts with empty dict)
    2. Checks if mcpServers already has our entry
    3. Adds/updates the entry without touching other settings
    4. For settings.json format, also manages permissions

    Args:
        config_path: Path to the config file (mcp.json or settings.json).

    Returns a dict with:
        - status: "installed" | "already_installed" | "updated"
        - entry: the MCP server entry that was written
    """
    config = _read_json(config_path)
    new_entry = build_mcp_entry()
    is_settings = config_path.name == "settings.json"

    # Ensure mcpServers section exists
    if "mcpServers" not in config:
        config["mcpServers"] = {}

    mcp_servers = config["mcpServers"]

    # Check if already configured
    if MCP_SERVER_KEY in mcp_servers:
        existing = mcp_servers[MCP_SERVER_KEY]
        if existing == new_entry:
            if is_settings:
                _ensure_permission(config)
            _write_json(config_path, config)
            return {"status": "already_installed", "entry": new_entry}
        else:
            mcp_servers[MCP_SERVER_KEY] = new_entry
            if is_settings:
                _ensure_permission(config)
            _write_json(config_path, config)
            return {"status": "updated", "entry": new_entry}

    # Add new entry
    mcp_servers[MCP_SERVER_KEY] = new_entry
    if is_settings:
        _ensure_permission(config)
    _write_json(config_path, config)
    return {"status": "installed", "entry": new_entry}


def uninstall_mcp_server(config_path: Path) -> dict[str, Any]:
    """Remove the ouroboros-memory MCP server entry from a config file.

    Works with both mcp.json and settings.json formats.

    This function:
    1. Reads the existing config
    2. Removes our MCP server entry if present
    3. For settings.json, also removes the MCP permission
    4. Cleans up empty mcpServers section

    Args:
        config_path: Path to the config file (mcp.json or settings.json).

    Returns a dict with:
        - status: "removed" | "not_found"
    """
    config = _read_json(config_path)
    is_settings = config_path.name == "settings.json"

    mcp_servers = config.get("mcpServers", {})
    had_entry = MCP_SERVER_KEY in mcp_servers
    had_permission = _remove_permission(config) if is_settings else False

    if not had_entry and not had_permission:
        return {"status": "not_found"}

    if had_entry:
        del mcp_servers[MCP_SERVER_KEY]

    # Clean up empty mcpServers section
    if not mcp_servers and "mcpServers" in config:
        del config["mcpServers"]

    _write_json(config_path, config)
    return {"status": "removed"}


def _ensure_permission(settings: dict[str, Any]) -> None:
    """Ensure the MCP permission is in the allow list (settings.json only)."""
    permissions = settings.setdefault("permissions", {})
    allow_list: list[str] = permissions.setdefault("allow", [])
    if MCP_PERMISSION not in allow_list:
        allow_list.append(MCP_PERMISSION)


def _remove_permission(settings: dict[str, Any]) -> bool:
    """Remove the MCP permission from the allow list. Returns True if present."""
    permissions = settings.get("permissions", {})
    allow_list: list[str] = permissions.get("allow", [])
    if MCP_PERMISSION in allow_list:
        allow_list.remove(MCP_PERMISSION)
        return True
    return False
