"""Status MCP tool for ouroboros-memory.

Returns summary statistics about the memory store:
- Total distinct sessions stored
- Per-project session counts
- Storage size (database file size)
- Last stored timestamp
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ouroboros_memory.db import get_db_path
from ouroboros_memory.models import Memory


def get_status(session: Session) -> dict[str, Any]:
    """Compute memory store status statistics.

    Args:
        session: SQLAlchemy session for querying.

    Returns:
        Dictionary with status information:
        - total_sessions: number of distinct session IDs
        - total_memories: total number of memory rows
        - per_project: list of dicts with project_path, session_count, memory_count
        - storage_bytes: size of the database file on disk (0 if not found)
        - last_stored_at: ISO 8601 timestamp of the most recent memory, or null
    """
    # Total distinct sessions
    total_sessions_result = session.execute(
        select(func.count(func.distinct(Memory.session_id)))
    ).scalar()
    total_sessions: int = total_sessions_result or 0

    # Total memory rows
    total_memories_result = session.execute(select(func.count(Memory.id))).scalar()
    total_memories: int = total_memories_result or 0

    # Per-project breakdown: distinct sessions and total memories per project
    per_project_query = (
        select(
            Memory.project_path,
            func.count(func.distinct(Memory.session_id)).label("session_count"),
            func.count(Memory.id).label("memory_count"),
        )
        .group_by(Memory.project_path)
        .order_by(Memory.project_path)
    )
    per_project_rows = session.execute(per_project_query).all()
    per_project = [
        {
            "project_path": row.project_path,
            "session_count": row.session_count,
            "memory_count": row.memory_count,
        }
        for row in per_project_rows
    ]

    # Storage size: database file on disk
    try:
        db_path = get_db_path()
        storage_bytes = os.path.getsize(db_path) if db_path.exists() else 0
    except Exception:
        storage_bytes = 0

    # Last stored timestamp
    last_stored_result = session.execute(select(func.max(Memory.created_at))).scalar()
    last_stored_at: str | None = None
    if last_stored_result is not None:
        if isinstance(last_stored_result, datetime):
            # Ensure UTC timezone info
            if last_stored_result.tzinfo is None:
                last_stored_result = last_stored_result.replace(tzinfo=timezone.utc)
            last_stored_at = last_stored_result.isoformat()
        else:
            # Already a string from SQLite
            last_stored_at = str(last_stored_result)

    return {
        "total_sessions": total_sessions,
        "total_memories": total_memories,
        "per_project": per_project,
        "storage_bytes": storage_bytes,
        "last_stored_at": last_stored_at,
    }


def format_status(status: dict[str, Any]) -> str:
    """Format status dict into a human-readable string for MCP tool output.

    Args:
        status: Result from get_status().

    Returns:
        Formatted multi-line string summary.
    """
    lines = [
        "=== Ouroboros Memory Status ===",
        f"Total sessions: {status['total_sessions']}",
        f"Total memories: {status['total_memories']}",
        f"Storage size: {_format_bytes(status['storage_bytes'])}",
        f"Last stored: {status['last_stored_at'] or 'never'}",
    ]

    if status["per_project"]:
        lines.append("")
        lines.append("Per-project breakdown:")
        for proj in status["per_project"]:
            lines.append(
                f"  {proj['project_path']}: "
                f"{proj['session_count']} session(s), "
                f"{proj['memory_count']} memor{'y' if proj['memory_count'] == 1 else 'ies'}"
            )

    return "\n".join(lines)


def _format_bytes(size: int) -> str:
    """Format byte count into a human-readable string."""
    if size == 0:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024  # type: ignore[assignment]
    return f"{size:.1f} TB"
