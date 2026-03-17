"""store_session tool: read and persist Ouroboros session artifacts.

Reads the latest completed Ouroboros session for the current project,
generates chunk-level embeddings for all 4 phases (interview, seed, run,
evaluate), and stores them in the ouroboros-memory vector database.

Supports two modes:
1. Auto-detect: Reads from Ouroboros DB (default when no artifacts provided)
2. Direct input: Accepts artifact content directly via parameters
"""

from __future__ import annotations

import logging
import os
from typing import Any

from sqlalchemy.orm import Session

from ouroboros_memory.models import Memory, MemoryType
from ouroboros_memory.ouroboros_reader import (
    SessionInfo,
    detect_git_root,
    read_latest_session,
)
from ouroboros_memory.pipeline import store_session_artifact

logger = logging.getLogger(__name__)

# Mapping from phase name to MemoryType enum
PHASE_TO_MEMORY_TYPE: dict[str, MemoryType] = {
    "interview": MemoryType.INTERVIEW,
    "seed": MemoryType.SEED,
    "run": MemoryType.RUN,
    "evaluate": MemoryType.EVALUATE,
}


def _is_session_already_stored(
    db_session: Session,
    session_id: str,
    project_path: str,
) -> dict[str, int]:
    """Check which phases of a session are already stored.

    Args:
        db_session: Active SQLAlchemy session.
        session_id: Ouroboros session ID to check.
        project_path: Project path to filter by.

    Returns:
        Dict mapping phase name -> count of stored chunks for that phase.
    """
    stored: dict[str, int] = {}
    for phase, mem_type in PHASE_TO_MEMORY_TYPE.items():
        count = (
            db_session.query(Memory)
            .filter(
                Memory.session_id == session_id,
                Memory.project_path == project_path,
                Memory.type == mem_type,
            )
            .count()
        )
        if count > 0:
            stored[phase] = count
    return stored


def _resolve_project_path(project_path: str | None) -> str:
    """Resolve the project path, using git root detection as fallback.

    Args:
        project_path: Explicit project path, or None for auto-detection.

    Returns:
        Resolved absolute project path.

    Raises:
        ValueError: If no project path can be determined.
    """
    if project_path:
        return os.path.abspath(project_path)

    git_root = detect_git_root()
    if git_root:
        return git_root

    # Fall back to current working directory
    return os.path.abspath(os.getcwd())


def handle_store_session(
    db_session: Session,
    *,
    project_path: str | None = None,
    session_id: str | None = None,
    artifacts: dict[str, str] | None = None,
    skip_existing: bool = True,
    skip_embedding: bool = False,
) -> dict[str, Any]:
    """Store Ouroboros session artifacts into the memory database.

    Reads session artifacts either from the Ouroboros DB (auto-detect mode)
    or from directly provided content, then chunks, embeds, and persists
    each phase.

    Args:
        db_session: Active SQLAlchemy session (caller manages commit).
        project_path: Project path. Auto-detected from git root if None.
        session_id: Specific session to store. Latest if None.
        artifacts: Optional dict mapping phase names to content strings.
                   Keys should be from: interview, seed, run, evaluate.
                   If provided, skips Ouroboros DB reading.
        skip_existing: If True, skip phases already stored for this session.
                       Default True to support idempotent re-runs.
        skip_embedding: If True, store without generating embeddings.
                        Useful when VOYAGE_API_KEY is not set.

    Returns:
        Dict with:
        - success: bool
        - session_id: the stored session ID
        - project_path: the project path
        - phases_stored: dict of phase -> chunk count
        - phases_skipped: list of phases skipped (already stored)
        - total_chunks: total chunks created
        - message: human-readable summary
    """
    # Resolve project path
    try:
        resolved_path = _resolve_project_path(project_path)
    except ValueError as exc:
        return {
            "success": False,
            "session_id": None,
            "project_path": None,
            "phases_stored": {},
            "phases_skipped": [],
            "total_chunks": 0,
            "message": f"Could not determine project path: {exc}",
        }

    # Determine session content source
    session_info: SessionInfo | None = None

    if artifacts:
        # Direct input mode: use provided content
        if not session_id:
            # Generate a session ID from content hash for deduplication
            import hashlib

            content_hash = hashlib.sha256("".join(sorted(artifacts.values())).encode()).hexdigest()[
                :12
            ]
            session_id = f"manual-{content_hash}"

        session_info = SessionInfo(
            session_id=session_id,
            project_path=resolved_path,
            is_complete=all(p in artifacts for p in PHASE_TO_MEMORY_TYPE),
        )
        # Create SessionArtifact objects from provided content
        from ouroboros_memory.ouroboros_reader import SessionArtifact

        for phase, content in artifacts.items():
            phase_lower = phase.lower()
            if phase_lower in PHASE_TO_MEMORY_TYPE and content.strip():
                session_info.artifacts[phase_lower] = SessionArtifact(
                    session_id=session_id,
                    phase=phase_lower,
                    content=content,
                )
    else:
        # Auto-detect mode: read from Ouroboros DB
        session_info = read_latest_session(
            project_path=resolved_path,
            session_id=session_id,
        )

        if session_info is None:
            searched = []
            env_path = os.environ.get("OUROBOROS_DB_PATH")
            if env_path:
                searched.append(env_path)
            searched.extend(
                [
                    f"{resolved_path}/.ouroboros/ouroboros.db",
                    f"{resolved_path}/.ooo/ouroboros.db",
                    str(os.path.expanduser("~/.ouroboros/ouroboros.db")),
                ]
            )
            return {
                "success": False,
                "session_id": session_id,
                "project_path": resolved_path,
                "phases_stored": {},
                "phases_skipped": [],
                "total_chunks": 0,
                "message": (
                    "No Ouroboros session found. Either:\n"
                    "  1. Set OUROBOROS_DB_PATH to point to the Ouroboros database\n"
                    "  2. Provide artifact content directly via the 'artifacts' parameter:\n"
                    '     {"interview": "...", "seed": "...", '
                    '"run": "...", "evaluate": "..."}\n'
                    f"\nSearched: {', '.join(searched)}"
                ),
            }

    # Check what's already stored
    already_stored = _is_session_already_stored(
        db_session,
        session_info.session_id,
        resolved_path,
    )

    # Process each phase
    phases_stored: dict[str, int] = {}
    phases_skipped: list[str] = []
    total_chunks = 0

    for phase_name, memory_type in PHASE_TO_MEMORY_TYPE.items():
        # Skip if not present in session
        if phase_name not in session_info.artifacts:
            continue

        # Skip if already stored (and skip_existing is True)
        if skip_existing and phase_name in already_stored:
            phases_skipped.append(phase_name)
            logger.info(
                "Skipping %s for session %s — already stored (%d chunks)",
                phase_name,
                session_info.session_id,
                already_stored[phase_name],
            )
            continue

        artifact = session_info.artifacts[phase_name]
        content = artifact.content

        if not content or not content.strip():
            continue

        try:
            memories = store_session_artifact(
                db_session,
                session_id=session_info.session_id,
                project_path=resolved_path,
                memory_type=memory_type,
                content=content,
                metadata={
                    "phase": phase_name,
                    "source": "ouroboros_session",
                    **(artifact.metadata or {}),
                },
                skip_embedding=skip_embedding,
            )
            chunk_count = len(memories)
            phases_stored[phase_name] = chunk_count
            total_chunks += chunk_count
            logger.info(
                "Stored %s phase: %d chunks for session %s",
                phase_name,
                chunk_count,
                session_info.session_id,
            )
        except Exception as exc:
            logger.error(
                "Failed to store %s phase for session %s: %s",
                phase_name,
                session_info.session_id,
                exc,
            )
            phases_stored[phase_name] = 0

    # Build summary message
    if total_chunks > 0:
        stored_phases_str = ", ".join(
            f"{p} ({c} chunks)" for p, c in phases_stored.items() if c > 0
        )
        message = (
            f"Stored session '{session_info.session_id}' — "
            f"{total_chunks} total chunks across phases: {stored_phases_str}."
        )
        if phases_skipped:
            message += f" Skipped (already stored): {', '.join(phases_skipped)}."
    elif phases_skipped and not phases_stored:
        message = (
            f"Session '{session_info.session_id}' is already fully stored. "
            f"All phases present: {', '.join(phases_skipped)}. "
            "Use skip_existing=false to force re-storage."
        )
    else:
        message = (
            f"No artifacts stored for session '{session_info.session_id}'. "
            "The session may have no content in its phases."
        )

    return {
        "success": total_chunks > 0 or bool(phases_skipped),
        "session_id": session_info.session_id,
        "project_path": resolved_path,
        "phases_stored": phases_stored,
        "phases_skipped": phases_skipped,
        "total_chunks": total_chunks,
        "message": message,
    }
