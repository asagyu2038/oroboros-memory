"""CLAUDE.md management for ouroboros-memory install/uninstall.

Handles auto-appending ouroboros-memory usage rules and conventions
to CLAUDE.md, with duplicate detection to avoid re-adding content.
"""

from __future__ import annotations

from pathlib import Path

# Sentinel markers used to identify the ouroboros-memory section in CLAUDE.md.
# These MUST wrap the entire injected block so we can detect and remove it.
SECTION_START = "<!-- ouroboros-memory:start -->"
SECTION_END = "<!-- ouroboros-memory:end -->"

CLAUDE_MD_RULES = f"""{SECTION_START}

## Ouroboros Memory

This project uses **ouroboros-memory** to persist and recall session context
across Ouroboros workflow runs.

### Available MCP Tools

| Tool | Purpose |
|------|---------|
| `store_session` | Store embeddings for the latest completed Ouroboros session |
| `recall_context` | Semantic search over past session artifacts |
| `forget` | Delete memories by session ID or wipe all project memories |
| `list_sessions` | List stored session metadata |
| `status` | Show memory statistics (counts, storage size, timestamps) |
| `insights_digest` | Parse /insights reports and store friction patterns |

### Usage Conventions

- **After each Ouroboros session completes**, call `store_session` to persist
  the interview, seed, run, and evaluate artifacts for future recall.
- **Before starting a new session**, call `recall_context` with a relevant
  query to bring in context from past sessions. This also triggers lazy
  storage of any unstored completed sessions.
- Use `recall_context` with `type_filter` to narrow results:
  `interview`, `seed`, `run`, `evaluate`, or `insight`.
- Use `insights_digest` after `/insights` to capture friction patterns and
  get suggestions for CLAUDE.md improvements.
- Call `forget` to clean up outdated or irrelevant memories.
- Call `status` periodically to monitor memory usage.

### Environment

- Requires `VOYAGE_API_KEY` environment variable for embeddings.
- Memory is stored locally at `~/.ouroboros-memory/memory.db`.
- The Ouroboros database is accessed read-only; no modifications are made.

{SECTION_END}"""


def has_ouroboros_memory_section(content: str) -> bool:
    """Check if CLAUDE.md already contains the ouroboros-memory section."""
    return SECTION_START in content


def append_to_claude_md(project_path: str | Path) -> tuple[bool, str]:
    """Append ouroboros-memory rules to CLAUDE.md in the given project path.

    Args:
        project_path: The project root directory where CLAUDE.md lives.

    Returns:
        A tuple of (was_modified, message) indicating what happened.
    """
    project_path = Path(project_path)
    claude_md_path = project_path / "CLAUDE.md"

    if claude_md_path.exists():
        existing_content = claude_md_path.read_text(encoding="utf-8")

        if has_ouroboros_memory_section(existing_content):
            return False, f"CLAUDE.md already contains ouroboros-memory rules: {claude_md_path}"

        # Append with a newline separator
        separator = "\n" if existing_content and not existing_content.endswith("\n") else ""
        new_content = existing_content + separator + "\n" + CLAUDE_MD_RULES + "\n"
    else:
        new_content = CLAUDE_MD_RULES + "\n"

    claude_md_path.write_text(new_content, encoding="utf-8")
    return True, f"Added ouroboros-memory rules to: {claude_md_path}"


def remove_from_claude_md(project_path: str | Path) -> tuple[bool, str]:
    """Remove ouroboros-memory section from CLAUDE.md in the given project path.

    Args:
        project_path: The project root directory where CLAUDE.md lives.

    Returns:
        A tuple of (was_modified, message) indicating what happened.
    """
    project_path = Path(project_path)
    claude_md_path = project_path / "CLAUDE.md"

    if not claude_md_path.exists():
        return False, f"No CLAUDE.md found at: {claude_md_path}"

    content = claude_md_path.read_text(encoding="utf-8")

    if not has_ouroboros_memory_section(content):
        return False, f"CLAUDE.md does not contain ouroboros-memory rules: {claude_md_path}"

    # Remove the section including surrounding whitespace
    start_idx = content.find(SECTION_START)
    end_idx = content.find(SECTION_END)

    if start_idx == -1 or end_idx == -1:
        return False, "Could not find complete ouroboros-memory section markers"

    end_idx += len(SECTION_END)

    # Trim leading blank lines before the section
    while start_idx > 0 and content[start_idx - 1] == "\n":
        start_idx -= 1

    # Trim trailing newline after the section
    while end_idx < len(content) and content[end_idx] == "\n":
        end_idx += 1

    new_content = content[:start_idx] + content[end_idx:]

    # If the file is now empty (or just whitespace), remove it
    if not new_content.strip():
        claude_md_path.unlink()
        return True, f"Removed ouroboros-memory rules and deleted empty CLAUDE.md: {claude_md_path}"

    claude_md_path.write_text(new_content, encoding="utf-8")
    return True, f"Removed ouroboros-memory rules from: {claude_md_path}"
