"""Read-only access to the Ouroboros session database.

Discovers and reads completed session artifacts (interview, seed, run, evaluate)
from the Ouroboros SQLite database without importing or modifying Ouroboros code.

The reader finds the Ouroboros DB via:
1. OUROBOROS_DB_PATH environment variable
2. Common default location: .ouroboros/ouroboros.db relative to project root
3. ~/.ouroboros/ouroboros.db global fallback
"""

from __future__ import annotations

import logging
import os
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Ouroboros session phases that we extract artifacts from
SESSION_PHASES = ("interview", "seed", "run", "evaluate")


@dataclass
class SessionArtifact:
    """A single phase artifact from an Ouroboros session.

    Attributes:
        session_id: The Ouroboros session identifier.
        phase: The session phase (interview, seed, run, evaluate).
        content: The raw text content of the artifact.
        metadata: Additional metadata from the Ouroboros DB.
    """

    session_id: str
    phase: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionInfo:
    """Summary of an Ouroboros session.

    Attributes:
        session_id: The Ouroboros session identifier.
        project_path: Git root path of the project.
        artifacts: Dict mapping phase name to artifact content.
        is_complete: Whether the session has all 4 phases completed.
        metadata: Additional session-level metadata.
    """

    session_id: str
    project_path: str
    artifacts: dict[str, SessionArtifact] = field(default_factory=dict)
    is_complete: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class OuroborosDBNotFound(Exception):
    """Raised when the Ouroboros database cannot be located."""

    def __init__(self, searched_paths: list[str] | None = None) -> None:
        paths_str = "\n  - ".join(searched_paths or [])
        super().__init__(
            "Could not find the Ouroboros database. Searched:\n"
            f"  - {paths_str}\n\n"
            "Options:\n"
            "  1. Set OUROBOROS_DB_PATH environment variable to the DB file path\n"
            "  2. Provide artifact content directly via the 'artifacts' parameter\n"
            "  3. Ensure Ouroboros is installed and has been run in this project"
        )
        self.searched_paths = searched_paths or []


def detect_git_root(path: str | None = None) -> str | None:
    """Detect the git repository root directory.

    Args:
        path: Directory to start searching from. Defaults to cwd.

    Returns:
        Absolute path to the git root, or None if not in a git repo.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            cwd=path or os.getcwd(),
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        pass
    return None


def find_ouroboros_db(project_path: str | None = None) -> Path | None:
    """Locate the Ouroboros SQLite database.

    Search order:
    1. OUROBOROS_DB_PATH environment variable
    2. {project_path}/.ouroboros/ouroboros.db
    3. {project_path}/.ouroboros/db.sqlite
    4. ~/.ouroboros/ouroboros.db

    Args:
        project_path: Project root to search from.

    Returns:
        Path to the Ouroboros database, or None if not found.
    """
    # 1. Environment variable
    env_path = os.environ.get("OUROBOROS_DB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    candidates: list[Path] = []

    # 2-3. Project-relative paths
    if project_path:
        proj = Path(project_path)
        candidates.extend(
            [
                proj / ".ouroboros" / "ouroboros.db",
                proj / ".ouroboros" / "db.sqlite",
                proj / ".ooo" / "ouroboros.db",
                proj / ".ooo" / "db.sqlite",
            ]
        )

    # 4. Global fallback
    candidates.extend(
        [
            Path.home() / ".ouroboros" / "ouroboros.db",
            Path.home() / ".ouroboros" / "db.sqlite",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def _query_ouroboros_db(db_path: Path, sql: str, params: tuple = ()) -> list[Any]:
    """Execute a read-only query against the Ouroboros database.

    Args:
        db_path: Path to the SQLite database file.
        sql: SQL query string.
        params: Query parameters.

    Returns:
        List of rows as sqlite3.Row objects.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql, params)
        return cursor.fetchall()
    finally:
        conn.close()


def _discover_schema(db_path: Path) -> dict[str, list[str]]:
    """Discover the Ouroboros DB schema to adapt queries.

    Returns:
        Dict mapping table name -> list of column names.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        schema: dict[str, list[str]] = {}
        for table in tables:
            col_cursor = conn.execute(f"PRAGMA table_info({table})")
            schema[table] = [row[1] for row in col_cursor.fetchall()]
        return schema
    finally:
        conn.close()


def read_latest_session(
    project_path: str,
    session_id: str | None = None,
    db_path: Path | None = None,
) -> SessionInfo | None:
    """Read the latest completed session from the Ouroboros database.

    If session_id is provided, reads that specific session.
    Otherwise, finds the most recent completed session for the project.

    Args:
        project_path: Git root path to filter sessions by.
        session_id: Optional specific session ID to read.
        db_path: Optional explicit path to the Ouroboros DB.

    Returns:
        SessionInfo with artifacts, or None if no session found.
    """
    if db_path is None:
        db_path = find_ouroboros_db(project_path)

    if db_path is None:
        return None

    try:
        schema = _discover_schema(db_path)
    except Exception as exc:
        logger.warning("Could not read Ouroboros DB schema at %s: %s", db_path, exc)
        return None

    # Try to read sessions based on discovered schema
    # The Ouroboros DB schema may vary; we try common patterns
    return _read_session_adaptive(db_path, schema, project_path, session_id)


def _read_session_adaptive(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
    session_id: str | None,
) -> SessionInfo | None:
    """Read session data, adapting to the discovered DB schema.

    Tries several known Ouroboros DB layouts:
    1. sessions + session_artifacts tables (normalized)
    2. sessions table with phase columns (denormalized)
    3. Single runs/executions table with all data
    """
    # Pattern 1: Normalized with sessions + session_artifacts
    if "sessions" in schema and "session_artifacts" in schema:
        return _read_normalized_session(db_path, schema, project_path, session_id)

    # Pattern 2: Normalized with sessions + artifacts
    if "sessions" in schema and "artifacts" in schema:
        return _read_normalized_session(
            db_path,
            schema,
            project_path,
            session_id,
            artifacts_table="artifacts",
        )

    # Pattern 3: Single sessions table with content columns
    if "sessions" in schema:
        cols = schema["sessions"]
        phase_cols = [p for p in SESSION_PHASES if p in cols or f"{p}_content" in cols]
        if phase_cols:
            return _read_denormalized_session(db_path, schema, project_path, session_id)

    # Pattern 4: Runs table
    if "runs" in schema:
        return _read_runs_table(db_path, schema, project_path, session_id)

    logger.warning(
        "Could not identify Ouroboros DB schema. Tables found: %s",
        list(schema.keys()),
    )
    return None


def _read_normalized_session(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
    session_id: str | None,
    artifacts_table: str = "session_artifacts",
) -> SessionInfo | None:
    """Read from normalized sessions + artifacts tables."""
    sessions_cols = schema.get("sessions", [])
    artifacts_cols = schema.get(artifacts_table, [])

    # Determine the project filter column
    project_col = None
    for candidate in ["project_path", "project", "git_root", "repo_path", "path"]:
        if candidate in sessions_cols:
            project_col = candidate
            break

    # Determine session ID column
    sid_col = "id"
    if "session_id" in sessions_cols:
        sid_col = "session_id"

    # Find the latest session
    if session_id:
        where = f"WHERE s.{sid_col} = ?"
        params: tuple = (session_id,)
    elif project_col:
        where = f"WHERE s.{project_col} = ?"
        params = (project_path,)
    else:
        where = ""
        params = ()

    # Determine ordering column
    order_col = "created_at"
    for candidate in ["created_at", "updated_at", "completed_at", "timestamp"]:
        if candidate in sessions_cols:
            order_col = candidate
            break

    try:
        rows = _query_ouroboros_db(
            db_path,
            f"SELECT * FROM sessions s {where} ORDER BY s.{order_col} DESC LIMIT 1",
            params,
        )
    except Exception as exc:
        logger.warning("Failed to query Ouroboros sessions: %s", exc)
        return None

    if not rows:
        return None

    session_row = rows[0]
    if sid_col in session_row.keys():
        found_session_id = str(session_row[sid_col])
    else:
        found_session_id = str(session_row[0])

    # Determine artifact phase/type column
    phase_col = "phase"
    for candidate in ["phase", "type", "artifact_type", "stage"]:
        if candidate in artifacts_cols:
            phase_col = candidate
            break

    # Determine artifact content column
    content_col = "content"
    for candidate in ["content", "text", "body", "data", "output"]:
        if candidate in artifacts_cols:
            content_col = candidate
            break

    # Determine artifact session FK column
    artifact_sid_col = "session_id"
    for candidate in ["session_id", "session"]:
        if candidate in artifacts_cols:
            artifact_sid_col = candidate
            break

    try:
        artifact_rows = _query_ouroboros_db(
            db_path,
            f"SELECT * FROM {artifacts_table} WHERE {artifact_sid_col} = ?",
            (found_session_id,),
        )
    except Exception as exc:
        logger.warning("Failed to query Ouroboros artifacts: %s", exc)
        return None

    info = SessionInfo(
        session_id=found_session_id,
        project_path=project_path,
    )

    for row in artifact_rows:
        row_dict = dict(row)
        phase = str(row_dict.get(phase_col, "")).lower()
        content = str(row_dict.get(content_col, ""))

        if phase in SESSION_PHASES and content.strip():
            info.artifacts[phase] = SessionArtifact(
                session_id=found_session_id,
                phase=phase,
                content=content,
                metadata={
                    k: str(v)
                    for k, v in row_dict.items()
                    if k not in (phase_col, content_col, artifact_sid_col)
                },
            )

    info.is_complete = all(p in info.artifacts for p in SESSION_PHASES)
    return info


def _read_denormalized_session(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
    session_id: str | None,
) -> SessionInfo | None:
    """Read from a denormalized sessions table with phase columns."""
    cols = schema["sessions"]

    # Determine project filter
    project_col = None
    for candidate in ["project_path", "project", "git_root", "repo_path"]:
        if candidate in cols:
            project_col = candidate
            break

    sid_col = "id" if "id" in cols else "session_id"

    if session_id:
        where = f"WHERE {sid_col} = ?"
        params: tuple = (session_id,)
    elif project_col:
        where = f"WHERE {project_col} = ?"
        params = (project_path,)
    else:
        where = ""
        params = ()

    order_col = next(
        (c for c in ["created_at", "updated_at", "timestamp"] if c in cols),
        cols[0],
    )

    try:
        rows = _query_ouroboros_db(
            db_path,
            f"SELECT * FROM sessions {where} ORDER BY {order_col} DESC LIMIT 1",
            params,
        )
    except Exception as exc:
        logger.warning("Failed to query Ouroboros sessions: %s", exc)
        return None

    if not rows:
        return None

    row = dict(rows[0])
    found_sid = str(row.get(sid_col, row.get("id", "")))

    info = SessionInfo(session_id=found_sid, project_path=project_path)

    for phase in SESSION_PHASES:
        # Try both "phase" and "phase_content" column names
        content = row.get(phase) or row.get(f"{phase}_content") or ""
        if isinstance(content, str) and content.strip():
            info.artifacts[phase] = SessionArtifact(
                session_id=found_sid,
                phase=phase,
                content=content,
            )

    info.is_complete = all(p in info.artifacts for p in SESSION_PHASES)
    return info


def _read_runs_table(
    db_path: Path,
    schema: dict[str, list[str]],
    project_path: str,
    session_id: str | None,
) -> SessionInfo | None:
    """Read from a runs table (alternative Ouroboros layout)."""
    cols = schema["runs"]

    project_col = next(
        (c for c in ["project_path", "project", "git_root"] if c in cols),
        None,
    )

    sid_col = next(
        (c for c in ["id", "run_id", "session_id"] if c in cols),
        "id",
    )

    if session_id:
        where = f"WHERE {sid_col} = ?"
        params: tuple = (session_id,)
    elif project_col:
        where = f"WHERE {project_col} = ?"
        params = (project_path,)
    else:
        where = ""
        params = ()

    order_col = next(
        (c for c in ["created_at", "updated_at", "timestamp"] if c in cols),
        cols[0] if cols else "rowid",
    )

    try:
        rows = _query_ouroboros_db(
            db_path,
            f"SELECT * FROM runs {where} ORDER BY {order_col} DESC LIMIT 1",
            params,
        )
    except Exception as exc:
        logger.warning("Failed to query Ouroboros runs: %s", exc)
        return None

    if not rows:
        return None

    row = dict(rows[0])
    found_sid = str(row.get(sid_col, ""))

    info = SessionInfo(session_id=found_sid, project_path=project_path)

    for phase in SESSION_PHASES:
        content = row.get(phase) or row.get(f"{phase}_content") or row.get(f"{phase}_output") or ""
        if isinstance(content, str) and content.strip():
            info.artifacts[phase] = SessionArtifact(
                session_id=found_sid,
                phase=phase,
                content=content,
            )

    info.is_complete = all(p in info.artifacts for p in SESSION_PHASES)
    return info
