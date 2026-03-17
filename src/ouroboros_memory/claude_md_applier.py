"""CLAUDE.md apply logic for ouroboros-memory.

Reads an existing CLAUDE.md, merges approved improvement suggestions
(from insights_digest), and writes the updated file with a backup.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Section markers for the improvements block
IMPROVEMENTS_START = "<!-- ouroboros-memory:improvements:start -->"
IMPROVEMENTS_END = "<!-- ouroboros-memory:improvements:end -->"

IMPROVEMENTS_HEADER = "## Learned Improvements"
IMPROVEMENTS_PREAMBLE = (
    "The following rules were learned from past session friction patterns "
    "and applied automatically by ouroboros-memory."
)


def _backup_claude_md(claude_md_path: Path) -> Path:
    """Create a timestamped backup of CLAUDE.md.

    Args:
        claude_md_path: Path to the CLAUDE.md file.

    Returns:
        Path to the backup file.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = claude_md_path.with_suffix(f".md.backup.{timestamp}")
    shutil.copy2(claude_md_path, backup_path)
    return backup_path


def _has_improvements_section(content: str) -> bool:
    """Check if CLAUDE.md already contains an improvements section."""
    return IMPROVEMENTS_START in content


def _extract_existing_improvements(content: str) -> list[str]:
    """Extract existing improvement lines from the improvements section.

    Returns a list of improvement strings (without bullet markers).
    """
    if not _has_improvements_section(content):
        return []

    start_idx = content.find(IMPROVEMENTS_START)
    end_idx = content.find(IMPROVEMENTS_END)
    if start_idx == -1 or end_idx == -1:
        return []

    section = content[start_idx + len(IMPROVEMENTS_START) : end_idx]
    improvements: list[str] = []
    for line in section.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            improvements.append(stripped[2:].strip())
    return improvements


def _build_improvements_section(improvements: list[str]) -> str:
    """Build the full improvements section block.

    Args:
        improvements: List of improvement text strings.

    Returns:
        The full section string including markers.
    """
    lines = [
        IMPROVEMENTS_START,
        "",
        IMPROVEMENTS_HEADER,
        "",
        IMPROVEMENTS_PREAMBLE,
        "",
    ]
    for imp in improvements:
        lines.append(f"- {imp}")
    lines.append("")
    lines.append(IMPROVEMENTS_END)
    return "\n".join(lines)


def _merge_improvements(existing: list[str], new_improvements: list[str]) -> list[str]:
    """Merge new improvements into existing ones, deduplicating.

    Deduplication is case-insensitive and ignores trailing punctuation.

    Args:
        existing: Already-applied improvement strings.
        new_improvements: New improvements to add.

    Returns:
        Merged list with no duplicates, preserving order.
    """

    def normalize(s: str) -> str:
        return s.lower().rstrip(".!,;: ")

    seen = {normalize(imp) for imp in existing}
    merged = list(existing)

    for imp in new_improvements:
        norm = normalize(imp)
        if norm and norm not in seen:
            seen.add(norm)
            merged.append(imp)

    return merged


def apply_improvements(
    project_path: str | Path,
    improvements: list[str],
    *,
    create_backup: bool = True,
) -> dict[str, Any]:
    """Apply approved improvements to CLAUDE.md.

    Reads the existing CLAUDE.md, merges the given improvements into the
    learned-improvements section, creates a backup of the original, and
    writes the updated file.

    Args:
        project_path: Project root directory containing CLAUDE.md.
        improvements: List of improvement text strings to apply.
        create_backup: Whether to create a backup before writing (default True).

    Returns:
        Dict with keys:
        - success: bool
        - backup_path: str or None (path to backup if created)
        - applied_count: int (number of new improvements added)
        - total_count: int (total improvements in the section)
        - message: str (human-readable summary)
    """
    project_path = Path(project_path)
    claude_md_path = project_path / "CLAUDE.md"

    if not improvements:
        return {
            "success": False,
            "backup_path": None,
            "applied_count": 0,
            "total_count": 0,
            "message": "No improvements provided to apply.",
        }

    # Read existing content or start fresh
    if claude_md_path.exists():
        existing_content = claude_md_path.read_text(encoding="utf-8")
    else:
        existing_content = ""

    # Extract any existing improvements
    existing_improvements = _extract_existing_improvements(existing_content)
    merged = _merge_improvements(existing_improvements, improvements)
    new_count = len(merged) - len(existing_improvements)

    if new_count == 0:
        return {
            "success": True,
            "backup_path": None,
            "applied_count": 0,
            "total_count": len(merged),
            "message": (
                "All improvements are already present in CLAUDE.md. "
                f"{len(merged)} total improvement(s)."
            ),
        }

    # Build the new section
    new_section = _build_improvements_section(merged)

    # Replace or append the improvements section
    if _has_improvements_section(existing_content):
        start_idx = existing_content.find(IMPROVEMENTS_START)
        end_idx = existing_content.find(IMPROVEMENTS_END) + len(IMPROVEMENTS_END)

        # Trim trailing newline after old section end
        while end_idx < len(existing_content) and existing_content[end_idx] == "\n":
            end_idx += 1

        new_content = existing_content[:start_idx] + new_section + "\n" + existing_content[end_idx:]
    else:
        # Append the section to the end
        if existing_content:
            separator = "\n" if not existing_content.endswith("\n") else ""
            new_content = existing_content + separator + "\n" + new_section + "\n"
        else:
            new_content = new_section + "\n"

    # Create backup before writing
    backup_path = None
    if create_backup and claude_md_path.exists():
        backup_path = _backup_claude_md(claude_md_path)

    # Write the updated file
    claude_md_path.write_text(new_content, encoding="utf-8")

    backup_str = str(backup_path) if backup_path else None
    return {
        "success": True,
        "backup_path": backup_str,
        "applied_count": new_count,
        "total_count": len(merged),
        "message": (
            f"Applied {new_count} new improvement(s) to CLAUDE.md "
            f"({len(merged)} total).{' Backup created at: ' + backup_str if backup_str else ''}"
        ),
    }


def remove_improvements_section(
    project_path: str | Path,
    *,
    create_backup: bool = True,
) -> dict[str, Any]:
    """Remove the learned improvements section from CLAUDE.md.

    Args:
        project_path: Project root directory containing CLAUDE.md.
        create_backup: Whether to create a backup before writing.

    Returns:
        Dict with success, backup_path, and message.
    """
    project_path = Path(project_path)
    claude_md_path = project_path / "CLAUDE.md"

    if not claude_md_path.exists():
        return {
            "success": False,
            "backup_path": None,
            "message": f"No CLAUDE.md found at: {claude_md_path}",
        }

    content = claude_md_path.read_text(encoding="utf-8")

    if not _has_improvements_section(content):
        return {
            "success": False,
            "backup_path": None,
            "message": "CLAUDE.md does not contain a learned improvements section.",
        }

    start_idx = content.find(IMPROVEMENTS_START)
    end_idx = content.find(IMPROVEMENTS_END) + len(IMPROVEMENTS_END)

    # Trim surrounding whitespace
    while start_idx > 0 and content[start_idx - 1] == "\n":
        start_idx -= 1
    while end_idx < len(content) and content[end_idx] == "\n":
        end_idx += 1

    new_content = content[:start_idx] + content[end_idx:]

    backup_path = None
    if create_backup:
        backup_path = _backup_claude_md(claude_md_path)

    if not new_content.strip():
        claude_md_path.unlink()
        return {
            "success": True,
            "backup_path": str(backup_path) if backup_path else None,
            "message": "Removed improvements section and deleted empty CLAUDE.md.",
        }

    claude_md_path.write_text(new_content, encoding="utf-8")
    return {
        "success": True,
        "backup_path": str(backup_path) if backup_path else None,
        "message": f"Removed learned improvements section from: {claude_md_path}",
    }
