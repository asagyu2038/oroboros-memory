"""High-level operations for ouroboros-memory.

Functions that implement MCP tool logic on top of the models and db layer.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ouroboros_memory.models import Memory

logger = logging.getLogger(__name__)


def forget_all(session: Session, project_path: str) -> dict[str, Any]:
    """Wipe all memories for a given project from the vector database.

    Deletes matching rows from both the ``memory`` table and the
    ``vec_memory`` sqlite-vec virtual table so that no stale vectors
    remain after the operation.

    Args:
        session: An active SQLAlchemy session (caller manages commit/rollback).
        project_path: The project path whose memories should be deleted.

    Returns:
        A dict with:
        - ``deleted_count``: number of memory rows removed
        - ``project_path``: the project that was wiped
        - ``vec_cleaned``: whether vec_memory entries were also purged
    """
    # Collect IDs before deleting so we can clean up the virtual table
    memory_ids: list[str] = [
        row.id for row in session.query(Memory.id).filter(Memory.project_path == project_path).all()
    ]

    deleted_count = len(memory_ids)

    if deleted_count == 0:
        logger.info("No memories found for project %s — nothing to forget.", project_path)
        return {
            "deleted_count": 0,
            "project_path": project_path,
            "vec_cleaned": False,
        }

    # Remove from vec_memory virtual table first (referential cleanup)
    vec_cleaned = _clean_vec_memory(session, memory_ids)

    # Delete from main memory table
    session.query(Memory).filter(Memory.project_path == project_path).delete(
        synchronize_session="fetch"
    )

    logger.info(
        "Forgot %d memories for project %s (vec_cleaned=%s)",
        deleted_count,
        project_path,
        vec_cleaned,
    )

    return {
        "deleted_count": deleted_count,
        "project_path": project_path,
        "vec_cleaned": vec_cleaned,
    }


def _clean_vec_memory(session: Session, memory_ids: list[str]) -> bool:
    """Remove entries from the vec_memory virtual table by memory_id.

    Args:
        session: Active SQLAlchemy session.
        memory_ids: List of memory IDs to remove from vec_memory.

    Returns:
        True if cleanup succeeded, False if vec_memory is unavailable.
    """
    if not memory_ids:
        return False

    try:
        # sqlite-vec virtual tables support DELETE by rowid/primary key.
        # We delete in batches to avoid oversized SQL statements.
        batch_size = 500
        for i in range(0, len(memory_ids), batch_size):
            batch = memory_ids[i : i + batch_size]
            placeholders = ", ".join(f":id_{j}" for j in range(len(batch)))
            params = {f"id_{j}": mid for j, mid in enumerate(batch)}
            session.execute(
                text(f"DELETE FROM vec_memory WHERE memory_id IN ({placeholders})"),
                params,
            )
        return True
    except Exception as exc:
        # vec_memory table may not exist (sqlite-vec not loaded)
        logger.warning(
            "Could not clean vec_memory entries: %s. "
            "Stale vectors may remain until next DB rebuild.",
            exc,
        )
        return False
