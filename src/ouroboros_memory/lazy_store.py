"""Lazy storage detection for ouroboros-memory.

Identifies unstored sessions by comparing available session artifacts
in the Ouroboros database against what is already indexed in the
ouroboros-memory vector store. Detection runs during recall_context
calls, enabling a "lazy store" pattern where unstored sessions are
automatically discovered and can be stored on demand.

The detection is phase-granular: it identifies not just missing sessions
but also partially stored sessions where some phases are present in the
Ouroboros DB but absent from the memory store.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ouroboros_memory.models import Memory, MemoryType
from ouroboros_memory.ouroboros_reader import (
    SESSION_PHASES,
    SessionInfo,
    _discover_schema,
    _query_ouroboros_db,
    detect_git_root,
    find_ouroboros_db,
    read_latest_session,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────


@dataclass
class UnstoredSession:
    """A session found in Ouroboros but not fully stored in the memory DB.

    Attributes:
        session_id: The Ouroboros session identifier.
        project_path: Git root path of the project.
        available_phases: Phases present in the Ouroboros DB.
        stored_phases: Phases already in the memory store (may be partial).
        missing_phases: Phases available but not yet stored.
        is_complete: Whether the Ouroboros session has all 4 core phases.
    """

    session_id: str
    project_path: str
    available_phases: list[str] = field(default_factory=list)
    stored_phases: list[str] = field(default_factory=list)
    missing_phases: list[str] = field(default_factory=list)
    is_complete: bool = False


@dataclass
class DetectionResult:
    """Result of comparing Ouroboros sessions against the memory store.

    Attributes:
        unstored_sessions: Sessions (or phases) not yet in the memory store.
        fully_stored_count: Number of sessions already completely stored.
        total_ouroboros_sessions: Total sessions found in the Ouroboros DB.
        project_path: The project path used for detection.
        ouroboros_db_found: Whether the Ouroboros database was located.
        message: Human-readable summary of the detection result.
    """

    unstored_sessions: list[UnstoredSession] = field(default_factory=list)
    fully_stored_count: int = 0
    total_ouroboros_sessions: int = 0
    project_path: str | None = None
    ouroboros_db_found: bool = False
    message: str = ""

    @property
    def has_unstored(self) -> bool:
        """True if there are any unstored or partially stored sessions."""
        return len(self.unstored_sessions) > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for JSON responses."""
        return {
            "has_unstored": self.has_unstored,
            "unstored_count": len(self.unstored_sessions),
            "fully_stored_count": self.fully_stored_count,
            "total_ouroboros_sessions": self.total_ouroboros_sessions,
            "project_path": self.project_path,
            "ouroboros_db_found": self.ouroboros_db_found,
            "unstored_sessions": [
                {
                    "session_id": u.session_id,
                    "project_path": u.project_path,
                    "available_phases": u.available_phases,
                    "stored_phases": u.stored_phases,
                    "missing_phases": u.missing_phases,
                    "is_complete": u.is_complete,
                }
                for u in self.unstored_sessions
            ],
            "message": self.message,
        }


# ──────────────────────────────────────────────────────────────────
# Memory store queries
# ──────────────────────────────────────────────────────────────────


def get_stored_session_phases(
    db_session: Session,
    project_path: str | None = None,
) -> dict[str, set[str]]:
    """Query the memory store for stored session IDs and their stored phases.

    Only considers the 4 core session phases (interview, seed, run, evaluate),
    not insight records.

    Args:
        db_session: Active SQLAlchemy session for the memory DB.
        project_path: Optional project path filter.

    Returns:
        Dict mapping session_id -> set of stored phase names
        (e.g. {"interview", "seed"}).
    """
    query = db_session.query(
        Memory.session_id,
        Memory.type,
    )

    if project_path:
        query = query.filter(Memory.project_path == project_path)

    # Only consider the 4 core session phases
    session_types = [
        MemoryType.INTERVIEW,
        MemoryType.SEED,
        MemoryType.RUN,
        MemoryType.EVALUATE,
    ]
    query = query.filter(Memory.type.in_(session_types))
    rows = query.distinct().all()

    stored: dict[str, set[str]] = {}
    for session_id, mem_type in rows:
        if session_id not in stored:
            stored[session_id] = set()
        stored[session_id].add(mem_type.value)

    return stored


def get_stored_session_ids(
    db_session: Session,
    project_path: str | None = None,
) -> set[str]:
    """Return the set of session IDs already stored in the memory database.

    Convenience wrapper over get_stored_session_phases that returns just
    the session ID set (backward compatible).

    Args:
        db_session: Active SQLAlchemy session.
        project_path: Optional project path to filter by.

    Returns:
        Set of session_id strings that have at least one stored phase.
    """
    return set(get_stored_session_phases(db_session, project_path).keys())


# ──────────────────────────────────────────────────────────────────
# Ouroboros DB session listing
# ──────────────────────────────────────────────────────────────────


def list_ouroboros_sessions(
    project_path: str,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List all sessions from the Ouroboros database with their available phases.

    Discovers the Ouroboros DB schema and reads all session IDs with
    their available phases. This provides the "source of truth" for
    what sessions exist and can be compared against the memory store.

    Args:
        project_path: Git root path to filter sessions by.
        db_path: Optional explicit path to the Ouroboros DB.

    Returns:
        List of dicts, each with:
        - session_id (str)
        - phases (list[str]): available phase names
        - is_complete (bool): whether all 4 phases are present
    """
    if db_path is None:
        db_path = find_ouroboros_db(project_path)

    if db_path is None:
        return []

    try:
        schema = _discover_schema(db_path)
    except Exception as exc:
        logger.warning("Could not read Ouroboros DB schema at %s: %s", db_path, exc)
        return []

    return _list_sessions_from_schema(db_path, schema, project_path)


def _list_sessions_from_schema(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
) -> list[dict[str, Any]]:
    """List sessions adapting to the discovered Ouroboros DB schema.

    Supports the same schema patterns as ouroboros_reader:
    1. Normalized: sessions + session_artifacts/artifacts tables
    2. Denormalized: sessions table with phase columns
    3. Runs table
    """
    # Pattern 1: Normalized with sessions + session_artifacts
    if "sessions" in schema and "session_artifacts" in schema:
        return _list_normalized_sessions(db_path, schema, project_path, "session_artifacts")

    # Pattern 2: Normalized with sessions + artifacts
    if "sessions" in schema and "artifacts" in schema:
        return _list_normalized_sessions(db_path, schema, project_path, "artifacts")

    # Pattern 3: Denormalized sessions table
    if "sessions" in schema:
        cols = schema["sessions"]
        phase_cols = [p for p in SESSION_PHASES if p in cols or f"{p}_content" in cols]
        if phase_cols:
            return _list_denormalized_sessions(db_path, schema, project_path)

    # Pattern 4: Runs table
    if "runs" in schema:
        return _list_runs_sessions(db_path, schema, project_path)

    logger.warning(
        "Could not identify Ouroboros DB schema for session listing. Tables: %s",
        list(schema.keys()),
    )
    return []


def _list_normalized_sessions(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
    artifacts_table: str,
) -> list[dict[str, Any]]:
    """List sessions from normalized sessions + artifacts tables."""
    sessions_cols = schema.get("sessions", [])
    artifacts_cols = schema.get(artifacts_table, [])

    sid_col = "session_id" if "session_id" in sessions_cols else "id"

    project_col = next(
        (
            c
            for c in ["project_path", "project", "git_root", "repo_path", "path"]
            if c in sessions_cols
        ),
        None,
    )

    if project_col:
        where = f"WHERE s.{project_col} = ?"
        params: tuple = (project_path,)
    else:
        where = ""
        params = ()

    try:
        session_rows = _query_ouroboros_db(
            db_path,
            f"SELECT DISTINCT s.{sid_col} FROM sessions s {where}",
            params,
        )
    except Exception as exc:
        logger.warning("Failed to list Ouroboros sessions: %s", exc)
        return []

    if not session_rows:
        return []

    # Determine artifact column names
    phase_col = next(
        (c for c in ["phase", "type", "artifact_type", "stage"] if c in artifacts_cols),
        "phase",
    )
    content_col = next(
        (c for c in ["content", "text", "body", "data", "output"] if c in artifacts_cols),
        "content",
    )
    artifact_sid_col = next(
        (c for c in ["session_id", "session"] if c in artifacts_cols),
        "session_id",
    )

    results: list[dict[str, Any]] = []
    for row in session_rows:
        found_sid = str(row[0])
        try:
            artifact_rows = _query_ouroboros_db(
                db_path,
                f"SELECT DISTINCT {phase_col} FROM {artifacts_table} "
                f"WHERE {artifact_sid_col} = ? AND {content_col} IS NOT NULL "
                f"AND TRIM({content_col}) != ''",
                (found_sid,),
            )
        except Exception:
            artifact_rows = []

        phases = [str(r[0]).lower() for r in artifact_rows if str(r[0]).lower() in SESSION_PHASES]

        results.append(
            {
                "session_id": found_sid,
                "phases": sorted(phases),
                "is_complete": all(p in phases for p in SESSION_PHASES),
            }
        )

    return results


def _list_denormalized_sessions(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
) -> list[dict[str, Any]]:
    """List sessions from a denormalized sessions table with phase columns."""
    cols = schema["sessions"]
    sid_col = "id" if "id" in cols else "session_id"

    project_col = next(
        (c for c in ["project_path", "project", "git_root", "repo_path"] if c in cols),
        None,
    )

    if project_col:
        where = f"WHERE {project_col} = ?"
        params: tuple = (project_path,)
    else:
        where = ""
        params = ()

    try:
        rows = _query_ouroboros_db(db_path, f"SELECT * FROM sessions {where}", params)
    except Exception as exc:
        logger.warning("Failed to list Ouroboros sessions: %s", exc)
        return []

    results: list[dict[str, Any]] = []
    for row in rows:
        row_dict = dict(row)
        found_sid = str(row_dict.get(sid_col, row_dict.get("id", "")))
        phases = []
        for phase in SESSION_PHASES:
            content = row_dict.get(phase) or row_dict.get(f"{phase}_content") or ""
            if isinstance(content, str) and content.strip():
                phases.append(phase)

        results.append(
            {
                "session_id": found_sid,
                "phases": sorted(phases),
                "is_complete": all(p in phases for p in SESSION_PHASES),
            }
        )

    return results


def _list_runs_sessions(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
) -> list[dict[str, Any]]:
    """List sessions from a runs table."""
    cols = schema["runs"]

    sid_col = next((c for c in ["id", "run_id", "session_id"] if c in cols), "id")
    project_col = next((c for c in ["project_path", "project", "git_root"] if c in cols), None)

    if project_col:
        where = f"WHERE {project_col} = ?"
        params: tuple = (project_path,)
    else:
        where = ""
        params = ()

    try:
        rows = _query_ouroboros_db(db_path, f"SELECT * FROM runs {where}", params)
    except Exception as exc:
        logger.warning("Failed to list Ouroboros runs: %s", exc)
        return []

    results: list[dict[str, Any]] = []
    for row in rows:
        row_dict = dict(row)
        found_sid = str(row_dict.get(sid_col, ""))
        phases = []
        for phase in SESSION_PHASES:
            content = (
                row_dict.get(phase)
                or row_dict.get(f"{phase}_content")
                or row_dict.get(f"{phase}_output")
                or ""
            )
            if isinstance(content, str) and content.strip():
                phases.append(phase)

        results.append(
            {
                "session_id": found_sid,
                "phases": sorted(phases),
                "is_complete": all(p in phases for p in SESSION_PHASES),
            }
        )

    return results


# ──────────────────────────────────────────────────────────────────
# Core detection logic
# ──────────────────────────────────────────────────────────────────


def detect_unstored_sessions(
    db_session: Session,
    project_path: str | None = None,
    ouroboros_db_path: Path | None = None,
) -> DetectionResult:
    """Detect sessions in the Ouroboros DB not yet stored in the memory DB.

    Compares the set of available session artifacts in the Ouroboros database
    against the index of stored sessions in ouroboros-memory. Returns a
    DetectionResult describing which sessions (and which phases within them)
    are missing from the memory store.

    Detection is phase-granular: a session that has all 4 phases in Ouroboros
    but only 2 stored in memory will be reported with 2 missing phases.

    This is the core detection logic for the lazy store feature. It is
    designed to be called during recall_context to surface unstored sessions.

    Args:
        db_session: Active SQLAlchemy session for the memory DB (read-only).
        project_path: Project path to scope detection. Auto-detected from
                      git root if None.
        ouroboros_db_path: Optional explicit path to the Ouroboros DB.

    Returns:
        DetectionResult with unstored sessions and summary statistics.
    """
    result = DetectionResult()

    # Resolve project path
    if project_path is None:
        project_path = detect_git_root()
    if project_path is None:
        result.message = (
            "Could not determine project path. Provide project_path explicitly "
            "or run from within a git repository."
        )
        return result

    result.project_path = project_path

    # Step 1: Get all sessions from Ouroboros DB
    ouroboros_sessions = list_ouroboros_sessions(project_path, db_path=ouroboros_db_path)

    if not ouroboros_sessions:
        ouro_db = ouroboros_db_path or find_ouroboros_db(project_path)
        if ouro_db is None:
            result.ouroboros_db_found = False
            result.message = (
                "Ouroboros database not found. No sessions to detect. "
                "Set OUROBOROS_DB_PATH if the database is in a non-standard location."
            )
        else:
            result.ouroboros_db_found = True
            result.message = "Ouroboros database found but contains no sessions."
        return result

    result.ouroboros_db_found = True
    result.total_ouroboros_sessions = len(ouroboros_sessions)

    # Step 2: Get stored session phases from the memory DB
    stored_sessions = get_stored_session_phases(db_session, project_path=project_path)

    # Step 3: Compare and identify unstored/partially stored sessions
    for ouro_session in ouroboros_sessions:
        sid = ouro_session["session_id"]
        available = set(ouro_session["phases"])
        stored = stored_sessions.get(sid, set())

        missing = available - stored

        if not missing:
            result.fully_stored_count += 1
            continue

        unstored = UnstoredSession(
            session_id=sid,
            project_path=project_path,
            available_phases=sorted(available),
            stored_phases=sorted(stored),
            missing_phases=sorted(missing),
            is_complete=ouro_session.get("is_complete", False),
        )
        result.unstored_sessions.append(unstored)

    # Build summary message
    n_unstored = len(result.unstored_sessions)
    if n_unstored == 0:
        result.message = (
            f"All {result.total_ouroboros_sessions} Ouroboros session(s) "
            f"are fully stored in memory."
        )
    else:
        total_missing = sum(len(u.missing_phases) for u in result.unstored_sessions)
        result.message = (
            f"Found {n_unstored} unstored session(s) with "
            f"{total_missing} missing phase(s) out of "
            f"{result.total_ouroboros_sessions} total Ouroboros session(s). "
            f"Use store_session to persist them."
        )

    return result


# ──────────────────────────────────────────────────────────────────
# Convenience: find_unstored_sessions (backward-compatible wrapper)
# ──────────────────────────────────────────────────────────────────


def find_unstored_sessions(
    db_session: Session,
    project_path: str | None = None,
) -> list[SessionInfo]:
    """Discover Ouroboros sessions that are not yet stored in memory.

    Reads the Ouroboros database and compares against stored session IDs
    to find sessions that need embedding and persistence.

    This is a convenience wrapper that returns SessionInfo objects
    (compatible with the existing store pipeline). For richer results
    use detect_unstored_sessions() instead.

    Args:
        db_session: Active SQLAlchemy session for the memory DB.
        project_path: Project path to scope the search. Auto-detected
                      from git root if None.

    Returns:
        List of SessionInfo objects for unstored sessions.
        Returns empty list if the Ouroboros DB is not found or
        all sessions are already stored.
    """
    if not project_path:
        project_path = detect_git_root()
        if not project_path:
            logger.debug("Could not detect git root for lazy store — skipping.")
            return []

    ouro_db_path = find_ouroboros_db(project_path)
    if ouro_db_path is None:
        logger.debug(
            "Ouroboros DB not found for project %s — no sessions to lazy-store.",
            project_path,
        )
        return []

    stored_ids = get_stored_session_ids(db_session, project_path)

    # Read the latest session
    session_info = read_latest_session(
        project_path=project_path,
        db_path=ouro_db_path,
    )

    if session_info is None:
        logger.debug("No completed sessions found in Ouroboros DB.")
        return []

    if session_info.session_id in stored_ids:
        logger.debug(
            "Latest session %s is already stored — nothing to lazy-store.",
            session_info.session_id,
        )
        return []

    return [session_info]


def lazy_store_unstored_sessions(
    db_session: Session,
    project_path: str | None = None,
    skip_embedding: bool = False,
) -> list[dict[str, Any]]:
    """Detect and store any unstored Ouroboros sessions.

    This is the main entry point for the lazy storage trigger.
    It finds sessions not yet in the memory database and stores them
    automatically.

    Called before recall operations to ensure completeness. Safe to call
    repeatedly — already stored sessions are skipped.

    Args:
        db_session: Active SQLAlchemy session (caller manages commit).
        project_path: Project path to scope. Auto-detected if None.
        skip_embedding: If True, store without generating embeddings.

    Returns:
        List of result dicts from handle_store_session, one per session
        that was stored. Empty list if nothing was stored.
    """
    from ouroboros_memory.tools.store_session import handle_store_session

    try:
        unstored = find_unstored_sessions(db_session, project_path)
    except Exception as exc:
        logger.warning(
            "Failed to detect unstored sessions for lazy store: %s. "
            "Proceeding with recall without lazy storage.",
            exc,
        )
        return []

    if not unstored:
        return []

    results: list[dict[str, Any]] = []
    for session_info in unstored:
        logger.info(
            "Lazy-storing session %s for project %s",
            session_info.session_id,
            session_info.project_path,
        )

        artifacts: dict[str, str] = {}
        for phase_name, artifact in session_info.artifacts.items():
            if artifact.content and artifact.content.strip():
                artifacts[phase_name] = artifact.content

        if not artifacts:
            logger.debug(
                "Session %s has no artifact content — skipping.",
                session_info.session_id,
            )
            continue

        try:
            result = handle_store_session(
                db_session,
                project_path=session_info.project_path,
                session_id=session_info.session_id,
                artifacts=artifacts,
                skip_existing=True,
                skip_embedding=skip_embedding,
            )
            results.append(result)

            if result.get("success"):
                logger.info(
                    "Lazy-stored session %s: %d chunks across %s",
                    session_info.session_id,
                    result.get("total_chunks", 0),
                    list(result.get("phases_stored", {}).keys()),
                )
            else:
                logger.warning(
                    "Lazy-store for session %s reported failure: %s",
                    session_info.session_id,
                    result.get("message", "unknown error"),
                )
        except Exception as exc:
            logger.error(
                "Failed to lazy-store session %s: %s",
                session_info.session_id,
                exc,
            )
            results.append(
                {
                    "success": False,
                    "session_id": session_info.session_id,
                    "project_path": session_info.project_path,
                    "error": str(exc),
                }
            )

    return results
