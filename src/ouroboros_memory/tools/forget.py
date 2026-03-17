"""Forget tool: delete memories by session_id, project, or wipe all.

MCP tool handler that accepts parameters (session_id optional, project optional,
wipe_all flag) and routes to the appropriate delete function with
confirmation/result response.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ouroboros_memory.models import Memory

logger = logging.getLogger(__name__)


@dataclass
class ForgetResult:
    """Result of a forget operation."""

    deleted_count: int
    scope: str  # Description of what was deleted
    success: bool
    message: str


def _delete_vec_entries(db_session: Session, memory_ids: list[str]) -> None:
    """Delete corresponding entries from the vec_memory virtual table.

    Silently skips if vec_memory table doesn't exist (sqlite-vec not loaded).
    """
    if not memory_ids:
        return
    try:
        for mid in memory_ids:
            db_session.execute(
                text("DELETE FROM vec_memory WHERE memory_id = :mid"),
                {"mid": mid},
            )
    except Exception as exc:
        # vec_memory may not exist if sqlite-vec is not loaded
        logger.debug("Could not clean vec_memory entries: %s", exc)


def forget_by_session(db_session: Session, session_id: str) -> ForgetResult:
    """Delete all memories for a specific Ouroboros session.

    Args:
        db_session: Active SQLAlchemy session.
        session_id: The Ouroboros session ID whose memories to delete.

    Returns:
        ForgetResult with deletion count and confirmation message.
    """
    # Collect IDs for vec_memory cleanup
    memories = db_session.query(Memory.id).filter(Memory.session_id == session_id).all()
    memory_ids = [m.id for m in memories]

    count = (
        db_session.query(Memory)
        .filter(Memory.session_id == session_id)
        .delete(synchronize_session="fetch")
    )

    _delete_vec_entries(db_session, memory_ids)

    scope = f"session '{session_id}'"
    if count == 0:
        return ForgetResult(
            deleted_count=0,
            scope=scope,
            success=True,
            message=f"No memories found for {scope}. Nothing to delete.",
        )

    return ForgetResult(
        deleted_count=count,
        scope=scope,
        success=True,
        message=f"Deleted {count} memory record(s) for {scope}.",
    )


def forget_by_project(db_session: Session, project: str) -> ForgetResult:
    """Delete all memories for a specific project path.

    Args:
        db_session: Active SQLAlchemy session.
        project: The project path whose memories to delete.

    Returns:
        ForgetResult with deletion count and confirmation message.
    """
    # Collect IDs for vec_memory cleanup
    memories = db_session.query(Memory.id).filter(Memory.project_path == project).all()
    memory_ids = [m.id for m in memories]

    count = (
        db_session.query(Memory)
        .filter(Memory.project_path == project)
        .delete(synchronize_session="fetch")
    )

    _delete_vec_entries(db_session, memory_ids)

    scope = f"project '{project}'"
    if count == 0:
        return ForgetResult(
            deleted_count=0,
            scope=scope,
            success=True,
            message=f"No memories found for {scope}. Nothing to delete.",
        )

    return ForgetResult(
        deleted_count=count,
        scope=scope,
        success=True,
        message=f"Deleted {count} memory record(s) for {scope}.",
    )


def forget_all(db_session: Session) -> ForgetResult:
    """Wipe all memories from the database.

    Args:
        db_session: Active SQLAlchemy session.

    Returns:
        ForgetResult with deletion count and confirmation message.
    """
    count = db_session.query(Memory).delete(synchronize_session="fetch")

    # Clean vec_memory table entirely
    try:
        db_session.execute(text("DELETE FROM vec_memory"))
    except Exception as exc:
        logger.debug("Could not clean vec_memory table: %s", exc)

    scope = "all memories"
    if count == 0:
        return ForgetResult(
            deleted_count=0,
            scope=scope,
            success=True,
            message="Memory database is already empty. Nothing to delete.",
        )

    return ForgetResult(
        deleted_count=count,
        scope=scope,
        success=True,
        message=f"Wiped all {count} memory record(s) from the database.",
    )


def handle_forget(
    db_session: Session,
    *,
    session_id: str | None = None,
    project: str | None = None,
    wipe_all: bool = False,
) -> dict[str, Any]:
    """Route forget requests to the appropriate delete function.

    Exactly one of the parameters should be provided. Priority order:
    1. wipe_all=True — deletes everything
    2. session_id — deletes all memories for that session
    3. project — deletes all memories for that project

    If none are provided, returns an error message guiding usage.

    Args:
        db_session: Active SQLAlchemy session.
        session_id: Optional Ouroboros session ID to forget.
        project: Optional project path to forget.
        wipe_all: If True, wipe the entire memory database.

    Returns:
        Dict with keys: success, deleted_count, scope, message.
    """
    # Validate: at least one parameter must be set
    if not wipe_all and session_id is None and project is None:
        return {
            "success": False,
            "deleted_count": 0,
            "scope": "none",
            "message": (
                "No target specified. Provide one of: "
                "session_id (string), project (string), or wipe_all (true)."
            ),
        }

    # Route to appropriate handler
    if wipe_all:
        result = forget_all(db_session)
    elif session_id is not None:
        result = forget_by_session(db_session, session_id)
    else:
        assert project is not None
        result = forget_by_project(db_session, project)

    return {
        "success": result.success,
        "deleted_count": result.deleted_count,
        "scope": result.scope,
        "message": result.message,
    }
