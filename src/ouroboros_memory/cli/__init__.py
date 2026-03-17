"""CLI commands for ouroboros-memory installation and management.

Provides install/uninstall commands that:
- Add/remove the MCP server entry in Claude Code settings.json
- Add/remove usage rules in CLAUDE.md
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ouroboros_memory.cli.claude_md import (
    SECTION_START as SECTION_START,
)
from ouroboros_memory.cli.claude_md import (
    append_to_claude_md,
    has_ouroboros_memory_section,
    remove_from_claude_md,
)
from ouroboros_memory.cli.cleanup import get_storage_dir, purge_memory_storage
from ouroboros_memory.installer import (
    MCP_PERMISSION,
    MCP_SERVER_KEY,
    _read_json,
    install_mcp_server,
    uninstall_mcp_server,
)


def _default_settings_path(scope: str) -> Path:
    """Resolve the default settings.json path based on scope."""
    if scope == "project":
        return Path.cwd() / ".claude" / "settings.json"
    return Path.home() / ".claude" / "settings.json"


def _detect_project_path() -> Path:
    """Detect the project root via git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        )
        return Path(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return Path.cwd()


def _resolve_settings_path(args: argparse.Namespace) -> Path:
    """Resolve settings path from args, preferring explicit --settings-path."""
    if getattr(args, "settings_path", None) is not None:
        return Path(args.settings_path.expanduser().resolve())
    scope = getattr(args, "scope", "user")
    return _default_settings_path(scope)


def _resolve_project_path(args: argparse.Namespace) -> Path:
    """Resolve project path from args."""
    if getattr(args, "project", None) is not None:
        return Path(args.project).expanduser().resolve()
    return _detect_project_path()


def cmd_install(args: argparse.Namespace) -> int:
    """Install ouroboros-memory: add MCP entry and CLAUDE.md rules."""
    settings_path = _resolve_settings_path(args)
    project_path = _resolve_project_path(args)

    # 1. Install MCP server entry in settings.json
    try:
        result = install_mcp_server(settings_path)
        if result["status"] == "installed":
            print(f"Installed ouroboros-memory MCP server in {settings_path}")
        elif result["status"] == "already_installed":
            print(f"ouroboros-memory already configured in {settings_path}")
        elif result["status"] == "updated":
            print(f"Updated ouroboros-memory MCP server in {settings_path}")
    except Exception as e:
        print(f"Failed to configure MCP server: {e}", file=sys.stderr)
        return 1

    # 2. Add CLAUDE.md rules
    modified, message = append_to_claude_md(project_path)
    print(message)

    if result["status"] == "installed":
        print("\nMake sure VOYAGE_API_KEY is set in your environment.")

    return 0


def _collect_uninstall_artifacts(
    settings_path: Path, project_path: Path, *, purge: bool = False
) -> list[dict[str, str]]:
    """Scan for ouroboros-memory artifacts that would be removed.

    Args:
        settings_path: Path to the Claude Code settings.json file.
        project_path: Path to the project root directory.
        purge: If True, also include the storage directory (vector DB, cache).

    Returns a list of dicts with 'type' and 'detail' describing each artifact.
    """
    artifacts: list[dict[str, str]] = []

    # Check MCP server entry
    try:
        config = _read_json(settings_path)
        mcp_servers = config.get("mcpServers", {})
        if MCP_SERVER_KEY in mcp_servers:
            artifacts.append(
                {
                    "type": "MCP server entry",
                    "detail": f'"{MCP_SERVER_KEY}" in {settings_path}',
                }
            )

        # Check permission
        is_settings = settings_path.name == "settings.json"
        if is_settings:
            permissions = config.get("permissions", {})
            allow_list = permissions.get("allow", [])
            if MCP_PERMISSION in allow_list:
                artifacts.append(
                    {
                        "type": "MCP permission",
                        "detail": f'"{MCP_PERMISSION}" in {settings_path}',
                    }
                )
    except RuntimeError:
        pass  # Config file unreadable; nothing to remove there

    # Check CLAUDE.md
    claude_md_path = Path(project_path) / "CLAUDE.md"
    if claude_md_path.exists():
        content = claude_md_path.read_text(encoding="utf-8")
        if has_ouroboros_memory_section(content):
            artifacts.append(
                {
                    "type": "CLAUDE.md rules",
                    "detail": f"ouroboros-memory section in {claude_md_path}",
                }
            )

    # Check storage directory (vector DB, cached data)
    if purge:
        storage_dir = get_storage_dir()
        if storage_dir.exists():
            # Calculate total size for display
            total_size = sum(f.stat().st_size for f in storage_dir.rglob("*") if f.is_file())
            size_str = _format_size(total_size)
            file_count = sum(1 for f in storage_dir.rglob("*") if f.is_file())
            artifacts.append(
                {
                    "type": "Storage directory",
                    "detail": f"{storage_dir} ({file_count} file(s), {size_str})",
                }
            )

    return artifacts


def _format_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"


def _verify_cleanup(settings_path: Path, project_path: Path) -> list[str]:
    """Verify that all ouroboros-memory artifacts were removed.

    Returns a list of remaining artifact descriptions (empty = clean).
    """
    remaining: list[str] = []

    try:
        config = _read_json(settings_path)
        if MCP_SERVER_KEY in config.get("mcpServers", {}):
            remaining.append(f"MCP server entry still in {settings_path}")
        is_settings = settings_path.name == "settings.json"
        if is_settings:
            if MCP_PERMISSION in config.get("permissions", {}).get("allow", []):
                remaining.append(f"MCP permission still in {settings_path}")
    except RuntimeError:
        pass

    claude_md_path = Path(project_path) / "CLAUDE.md"
    if claude_md_path.exists():
        content = claude_md_path.read_text(encoding="utf-8")
        if has_ouroboros_memory_section(content):
            remaining.append(f"CLAUDE.md rules still in {claude_md_path}")

    return remaining


def cmd_uninstall(args: argparse.Namespace) -> int:
    """Uninstall ouroboros-memory: remove MCP entry, CLAUDE.md rules, and optionally storage."""
    settings_path = _resolve_settings_path(args)
    project_path = _resolve_project_path(args)
    dry_run = getattr(args, "dry_run", False)
    yes = getattr(args, "yes", False)
    purge = getattr(args, "purge", False)

    # Collect artifacts that would be removed
    artifacts = _collect_uninstall_artifacts(settings_path, project_path, purge=purge)

    if not artifacts:
        print("Nothing to uninstall — no ouroboros-memory artifacts found.")
        return 0

    # Display what will be removed
    print("The following ouroboros-memory artifacts will be removed:\n")
    for art in artifacts:
        print(f"  • {art['type']}: {art['detail']}")
    print()

    # Dry-run: stop here
    if dry_run:
        print("Dry run — no changes were made.")
        return 0

    # Confirmation prompt (skip if --yes)
    if not yes:
        try:
            answer = input("Proceed with uninstall? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            return 1
        if answer not in ("y", "yes"):
            print("Aborted.")
            return 1

    # 1. Remove MCP server entry from settings.json
    try:
        result = uninstall_mcp_server(settings_path)
        if result["status"] == "removed":
            print(f"Removed ouroboros-memory MCP server from {settings_path}")
        elif result["status"] == "not_found":
            print(f"ouroboros-memory not found in {settings_path}")
    except Exception as e:
        print(f"Failed to remove MCP server: {e}", file=sys.stderr)
        return 1

    # 2. Remove CLAUDE.md rules
    modified, message = remove_from_claude_md(project_path)
    print(message)

    # 3. Purge storage directory if requested
    if purge:
        purge_result = purge_memory_storage()
        if purge_result["status"] == "purged":
            removed_files = purge_result.get("removed", [])
            print(
                f"Purged storage directory: {purge_result['path']} "
                f"({len(removed_files)} item(s) removed)"
            )
        elif purge_result["status"] == "not_found":
            print(f"Storage directory not found: {purge_result['path']}")
        elif purge_result["status"] == "error":
            print(
                f"Failed to purge storage: {purge_result.get('error', 'unknown error')}",
                file=sys.stderr,
            )
            return 1

    # 4. Verify cleanup
    remaining = _verify_cleanup(settings_path, project_path)
    if purge:
        storage_dir = get_storage_dir()
        if storage_dir.exists():
            remaining.append(f"Storage directory still exists: {storage_dir}")

    if remaining:
        print("\nWarning: some artifacts were not fully cleaned up:", file=sys.stderr)
        for r in remaining:
            print(f"  ! {r}", file=sys.stderr)
        return 1

    print("\nAll ouroboros-memory artifacts successfully removed.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the MCP server (stdio mode)."""
    from ouroboros_memory.server import main as serve_main

    serve_main()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point for ouroboros-memory."""
    parser = argparse.ArgumentParser(
        prog="ouroboros-memory",
        description="Semantic memory extension for Ouroboros workflows",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # install
    install_parser = subparsers.add_parser(
        "install",
        help="Configure Claude Code MCP entry and CLAUDE.md rules",
    )
    install_parser.add_argument(
        "--settings-path",
        type=Path,
        default=None,
        help="Custom path to Claude Code settings.json",
    )
    install_parser.add_argument(
        "--scope",
        choices=["user", "project"],
        default="user",
        help="Install scope: 'user' for global, 'project' for local. Default: user",
    )
    install_parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Project root path for CLAUDE.md (defaults to git root or cwd)",
    )

    # uninstall / remove (alias)
    for cmd_name in ("uninstall", "remove"):
        unsub = subparsers.add_parser(
            cmd_name,
            help="Remove Claude Code MCP entry and CLAUDE.md rules",
        )
        unsub.add_argument(
            "--settings-path",
            type=Path,
            default=None,
            help="Custom path to Claude Code settings.json",
        )
        unsub.add_argument(
            "--scope",
            choices=["user", "project"],
            default="user",
            help="Uninstall scope: 'user' for global, 'project' for local. Default: user",
        )
        unsub.add_argument(
            "--project",
            type=str,
            default=None,
            help="Project root path for CLAUDE.md (defaults to git root or cwd)",
        )
        unsub.add_argument(
            "--purge",
            action="store_true",
            default=False,
            help="Also remove the vector database and all cached data (~/.ouroboros-memory/)",
        )
        unsub.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Show what would be removed without making changes",
        )
        unsub.add_argument(
            "-y",
            "--yes",
            action="store_true",
            default=False,
            help="Skip confirmation prompt",
        )

    # serve
    subparsers.add_parser(
        "serve",
        help="Start the MCP server (stdio mode)",
    )

    parsed = parser.parse_args(argv)

    if parsed.command is None:
        parser.print_help()
        return 1

    handlers = {
        "install": cmd_install,
        "uninstall": cmd_uninstall,
        "remove": cmd_uninstall,
        "serve": cmd_serve,
    }

    handler = handlers.get(parsed.command)
    if handler is None:
        parser.print_help()
        return 1

    return handler(parsed)


if __name__ == "__main__":
    sys.exit(main())
