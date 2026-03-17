"""list_sessions tool: query and return session metadata from memory store.

Returns a list of distinct sessions with aggregated metadata including
memory counts, types present, and time ranges.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import distinct, func
from sqlalchemy.orm import Session

from ouroboros_memory.models import Memory, MemoryType

logger = logging.getLogger(__name__)


def handle_list_sessions(
    db_session: Session,
    *,
    project_path: str | None = None,
    session_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Query distinct sessions from the memory store with metadata.

    Args:
        db_session: Active SQLAlchemy session (read-only usage).
        project_path: Optional filter by project path.
        session_type: Optional filter by memory type
                      (interview, seed, run, evaluate, insight).
        limit: Maximum number of sessions to return (1-200, default 50).
        offset: Number of sessions to skip for pagination (default 0).

    Returns:
        Dict with keys:
        - success: bool
        - sessions: list of session metadata dicts
        - total_count: total number of sessions matching filters (before pagination)
        - message: human-readable summary
    """
    # Validate session_type if provided
    mem_type: MemoryType | None = None
    if session_type is not None:
        try:
            mem_type = MemoryType(session_type)
        except ValueError:
            valid = [t.value for t in MemoryType]
            return {
                "success": False,
                "sessions": [],
                "total_count": 0,
                "message": f"Invalid session_type '{session_type}'. Valid types: {valid}",
            }

    # Clamp limit to reasonable bounds
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    # Build base filter conditions
    filters = []
    if project_path is not None:
        filters.append(Memory.project_path == project_path)
    if mem_type is not None:
        filters.append(Memory.type == mem_type)

    # Count total distinct sessions matching filters
    count_query = db_session.query(
        func.count(distinct(Memory.session_id + "||" + Memory.project_path))
    )
    for f in filters:
        count_query = count_query.filter(f)
    total_count: int = count_query.scalar() or 0

    # Main aggregation query: one row per (session_id, project_path)
    query = db_session.query(
        Memory.session_id,
        Memory.project_path,
        func.count(Memory.id).label("memory_count"),
        func.min(Memory.created_at).label("earliest"),
        func.max(Memory.created_at).label("latest"),
    ).group_by(Memory.session_id, Memory.project_path)

    for f in filters:
        query = query.filter(f)

    # Order by most recent activity first
    query = query.order_by(func.max(Memory.created_at).desc())

    # Apply pagination
    query = query.offset(offset).limit(limit)

    rows = query.all()

    # For each session, fetch the distinct types present
    sessions: list[dict[str, Any]] = []
    for row in rows:
        types_query = (
            db_session.query(distinct(Memory.type))
            .filter(Memory.session_id == row.session_id)
            .filter(Memory.project_path == row.project_path)
        )
        # Apply type filter if present (so types list reflects the filter)
        if mem_type is not None:
            types_query = types_query.filter(Memory.type == mem_type)

        types_present = sorted([t[0].value for t in types_query.all()])

        sessions.append(
            {
                "session_id": row.session_id,
                "project_path": row.project_path,
                "memory_count": row.memory_count,
                "types": types_present,
                "earliest": row.earliest.isoformat() if row.earliest else None,
                "latest": row.latest.isoformat() if row.latest else None,
            }
        )

    if not sessions:
        message = "No sessions found"
        if project_path:
            message += f" for project '{project_path}'"
        if session_type:
            message += f" with type '{session_type}'"
        message += "."
    else:
        message = f"Found {total_count} session(s), returning {len(sessions)}."

    return {
        "success": True,
        "sessions": sessions,
        "total_count": total_count,
        "message": message,
    }
