"""MCP server entry point for ouroboros-memory.

Registers MCP tools (forget, etc.) and runs in stdio mode.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from ouroboros_memory.db import get_engine, get_session_factory, init_db
from ouroboros_memory.tools.forget import handle_forget
from ouroboros_memory.tools.insights_digest import handle_insights_digest
from ouroboros_memory.tools.list_sessions import handle_list_sessions
from ouroboros_memory.tools.recall import handle_recall_context
from ouroboros_memory.tools.status import format_status, get_status
from ouroboros_memory.tools.store_session import handle_store_session
from ouroboros_memory.tools.suggest_claude_md import (
    apply_claude_md_suggestions,
    build_suggestions_for_review,
    format_suggestions_for_review,
)

logger = logging.getLogger(__name__)

FORGET_TOOL = Tool(
    name="forget",
    description=(
        "Delete memories from the ouroboros-memory database. "
        "Provide exactly one of: session_id (delete all memories for a session), "
        "project (delete all memories for a project path), or "
        "wipe_all=true (delete everything). "
        "Returns a confirmation with the number of records deleted."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": (
                    "Ouroboros session ID to forget. Deletes all memories for this session."
                ),
            },
            "project": {
                "type": "string",
                "description": "Project path to forget. Deletes all memories for this project.",
            },
            "wipe_all": {
                "type": "boolean",
                "description": "Set to true to wipe the entire memory database.",
                "default": False,
            },
        },
        "additionalProperties": False,
    },
)


RECALL_CONTEXT_TOOL = Tool(
    name="recall_context",
    description=(
        "Semantic search over stored session memories. "
        "Provide a natural language query to find relevant chunks from past "
        "interview, seed, run, evaluate, and insight sessions. "
        "Returns ranked chunks with similarity scores and parent session context. "
        "Supports filtering by project_path and session_type. "
        "Uses Voyage AI embeddings for vector search with keyword fallback."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Natural language search query. Describe what you're looking for — "
                    "e.g. 'database migration patterns' or 'authentication issues'."
                ),
            },
            "project_path": {
                "type": "string",
                "description": "Optional project path to scope search within.",
            },
            "session_type": {
                "type": "string",
                "description": (
                    "Optional memory type filter. One of: interview, seed, run, evaluate, insight."
                ),
                "enum": ["interview", "seed", "run", "evaluate", "insight"],
            },
            "limit": {
                "type": "integer",
                "description": "Max chunks to return (1-100, default 10).",
                "default": 10,
            },
            "score_threshold": {
                "type": "number",
                "description": (
                    "Minimum similarity score to include (0.0-1.0, default 0.0). "
                    "Higher values return fewer, more relevant results."
                ),
                "default": 0.0,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)


LIST_SESSIONS_TOOL = Tool(
    name="list_sessions",
    description=(
        "List stored sessions in the ouroboros-memory database with metadata. "
        "Returns distinct sessions with memory counts, types present, and time ranges. "
        "Supports filtering by project_path and session_type, with pagination."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "project_path": {
                "type": "string",
                "description": "Optional project path to filter sessions by.",
            },
            "session_type": {
                "type": "string",
                "description": (
                    "Optional memory type filter. One of: interview, seed, run, evaluate, insight."
                ),
                "enum": ["interview", "seed", "run", "evaluate", "insight"],
            },
            "limit": {
                "type": "integer",
                "description": "Max sessions to return (1-200, default 50).",
                "default": 50,
            },
            "offset": {
                "type": "integer",
                "description": "Number of sessions to skip for pagination (default 0).",
                "default": 0,
            },
        },
        "additionalProperties": False,
    },
)


STATUS_TOOL = Tool(
    name="status",
    description=(
        "Return summary statistics about the ouroboros-memory store. "
        "Shows total sessions, total memories, per-project breakdown, "
        "storage size, and the timestamp of the most recent memory."
    ),
    inputSchema={
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
)


STORE_SESSION_TOOL = Tool(
    name="store_session",
    description=(
        "Store Ouroboros session artifacts into the memory database. "
        "Reads the latest completed session for the current project from the "
        "Ouroboros database, generates chunk-level embeddings for all 4 phases "
        "(interview, seed, run, evaluate), and persists them. "
        "Can also accept artifact content directly via the 'artifacts' parameter. "
        "Idempotent: skips phases already stored unless skip_existing is false."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "project_path": {
                "type": "string",
                "description": ("Project root path. Auto-detected from git root if not provided."),
            },
            "session_id": {
                "type": "string",
                "description": (
                    "Specific Ouroboros session ID to store. "
                    "If not provided, stores the latest completed session."
                ),
            },
            "artifacts": {
                "type": "object",
                "description": (
                    "Optional: provide artifact content directly instead of reading "
                    "from the Ouroboros DB. Keys are phase names "
                    "(interview, seed, run, evaluate), values are content strings."
                ),
                "properties": {
                    "interview": {
                        "type": "string",
                        "description": "Interview phase content.",
                    },
                    "seed": {
                        "type": "string",
                        "description": "Seed/specification phase content.",
                    },
                    "run": {
                        "type": "string",
                        "description": "Run/execution phase content.",
                    },
                    "evaluate": {
                        "type": "string",
                        "description": "Evaluate phase content.",
                    },
                },
                "additionalProperties": False,
            },
            "skip_existing": {
                "type": "boolean",
                "description": (
                    "If true (default), skip phases already stored for this session. "
                    "Set to false to force re-storage."
                ),
                "default": True,
            },
        },
        "additionalProperties": False,
    },
)


INSIGHTS_DIGEST_TOOL = Tool(
    name="insights_digest",
    description=(
        "Parse an /insights report and store extracted friction patterns "
        "as insight memories. Analyzes the report text to identify friction "
        "points, recurring patterns, suggestions, and observations. "
        "Each extracted insight is stored with type='insight' in the memory "
        "database. Also generates CLAUDE.md improvement suggestions based "
        "on detected friction patterns."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "report_text": {
                "type": "string",
                "description": (
                    "The raw text output from an /insights command. Paste the full report here."
                ),
            },
            "project_path": {
                "type": "string",
                "description": (
                    "Project root path to associate insights with. "
                    "Auto-detected from git root if not provided."
                ),
            },
            "session_id": {
                "type": "string",
                "description": (
                    "Optional session ID to associate insights with. "
                    "If not provided, one is generated from the report content hash."
                ),
            },
        },
        "required": ["report_text", "project_path"],
        "additionalProperties": False,
    },
)


APPLY_CLAUDE_MD_SUGGESTIONS_TOOL = Tool(
    name="apply_claude_md_suggestions",
    description=(
        "Apply approved CLAUDE.md improvement suggestions from insights_digest. "
        "After reviewing the suggestions returned by insights_digest, call this "
        "tool with accept/reject decisions for each suggestion. Accepted suggestions "
        "are written to CLAUDE.md as project guidance. Rejected suggestions are skipped."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "project_path": {
                "type": "string",
                "description": ("Project root path where CLAUDE.md lives."),
            },
            "suggestions": {
                "type": "array",
                "description": (
                    "The full list of suggestions from insights_digest response "
                    "(claude_md_suggestions field). Each item is the suggestion text string."
                ),
                "items": {"type": "string"},
            },
            "decisions": {
                "type": "array",
                "description": (
                    "List of accept/reject decisions. Each item has 'id' (suggestion ID "
                    "from the review output) and 'action' ('accept' or 'reject')."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Suggestion ID (e.g., 's-1-abc12345').",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["accept", "reject"],
                            "description": "Whether to accept or reject this suggestion.",
                        },
                    },
                    "required": ["id", "action"],
                },
            },
        },
        "required": ["project_path", "suggestions", "decisions"],
        "additionalProperties": False,
    },
)


def create_server() -> Server:
    """Create and configure the MCP server with all tool handlers."""
    server = Server("ouroboros-memory")

    # Lazy-init DB on first tool call
    _engine = None
    _session_factory = None

    def _ensure_db():
        nonlocal _engine, _session_factory
        if _engine is None:
            _engine = get_engine()
            init_db(_engine)
            _session_factory = get_session_factory(_engine)
        return _session_factory

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            RECALL_CONTEXT_TOOL,
            FORGET_TOOL,
            LIST_SESSIONS_TOOL,
            STATUS_TOOL,
            STORE_SESSION_TOOL,
            INSIGHTS_DIGEST_TOOL,
            APPLY_CLAUDE_MD_SUGGESTIONS_TOOL,
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any] | None) -> list[TextContent]:
        if name == "forget":
            return _handle_forget_tool(arguments or {}, _ensure_db)
        elif name == "list_sessions":
            return _handle_list_sessions_tool(arguments or {}, _ensure_db)
        elif name == "recall_context":
            return _handle_recall_context_tool(arguments or {}, _ensure_db)
        elif name == "status":
            return _handle_status_tool(_ensure_db)
        elif name == "store_session":
            return _handle_store_session_tool(arguments or {}, _ensure_db)
        elif name == "insights_digest":
            return _handle_insights_digest_tool(arguments or {}, _ensure_db)
        elif name == "apply_claude_md_suggestions":
            return _handle_apply_claude_md_suggestions_tool(arguments or {})
        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    return server


def _handle_forget_tool(
    arguments: dict[str, Any],
    ensure_db,
) -> list[TextContent]:
    """Handle the forget tool invocation."""
    session_id = arguments.get("session_id")
    project = arguments.get("project")
    wipe_all = arguments.get("wipe_all", False)

    factory = ensure_db()
    db_session = factory()
    try:
        result = handle_forget(
            db_session,
            session_id=session_id,
            project=project,
            wipe_all=wipe_all,
        )
        db_session.commit()
    except Exception as exc:
        db_session.rollback()
        logger.exception("forget tool failed")
        result = {
            "success": False,
            "deleted_count": 0,
            "scope": "error",
            "message": f"Error during forget operation: {exc}",
        }
    finally:
        db_session.close()

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


def _handle_list_sessions_tool(
    arguments: dict[str, Any],
    ensure_db,
) -> list[TextContent]:
    """Handle the list_sessions tool invocation."""
    project_path = arguments.get("project_path")
    session_type = arguments.get("session_type")
    limit = arguments.get("limit", 50)
    offset = arguments.get("offset", 0)

    factory = ensure_db()
    db_session = factory()
    try:
        result = handle_list_sessions(
            db_session,
            project_path=project_path,
            session_type=session_type,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        db_session.rollback()
        logger.exception("list_sessions tool failed")
        result = {
            "success": False,
            "sessions": [],
            "total_count": 0,
            "message": f"Error listing sessions: {exc}",
        }
    finally:
        db_session.close()

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


def _handle_recall_context_tool(
    arguments: dict[str, Any],
    ensure_db,
) -> list[TextContent]:
    """Handle the recall_context tool invocation."""
    query = arguments.get("query", "")
    project_path = arguments.get("project_path")
    session_type = arguments.get("session_type")
    limit = arguments.get("limit", 10)
    score_threshold = arguments.get("score_threshold", 0.0)

    factory = ensure_db()
    db_session = factory()
    try:
        result = handle_recall_context(
            db_session,
            query=query,
            project_path=project_path,
            session_type=session_type,
            limit=limit,
            score_threshold=score_threshold,
        )
    except Exception as exc:
        db_session.rollback()
        logger.exception("recall_context tool failed")
        result = {
            "success": False,
            "results": [],
            "sessions": {},
            "total_results": 0,
            "search_method": "error",
            "message": f"Error during recall: {exc}",
        }
    finally:
        db_session.close()

    return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]


def _handle_status_tool(ensure_db) -> list[TextContent]:
    """Handle the status tool invocation."""
    factory = ensure_db()
    db_session = factory()
    try:
        status = get_status(db_session)
        text = format_status(status)
    except Exception as exc:
        db_session.rollback()
        logger.exception("status tool failed")
        text = json.dumps({"success": False, "message": f"Error getting status: {exc}"})
    finally:
        db_session.close()

    return [TextContent(type="text", text=text)]


def _handle_store_session_tool(
    arguments: dict[str, Any],
    ensure_db,
) -> list[TextContent]:
    """Handle the store_session tool invocation."""
    project_path = arguments.get("project_path")
    session_id = arguments.get("session_id")
    artifacts = arguments.get("artifacts")
    skip_existing = arguments.get("skip_existing", True)

    factory = ensure_db()
    db_session = factory()
    try:
        result = handle_store_session(
            db_session,
            project_path=project_path,
            session_id=session_id,
            artifacts=artifacts,
            skip_existing=skip_existing,
        )
        db_session.commit()
    except Exception as exc:
        db_session.rollback()
        logger.exception("store_session tool failed")
        result = {
            "success": False,
            "session_id": session_id,
            "project_path": project_path,
            "phases_stored": {},
            "phases_skipped": [],
            "total_chunks": 0,
            "message": f"Error storing session: {exc}",
        }
    finally:
        db_session.close()

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


def _handle_insights_digest_tool(
    arguments: dict[str, Any],
    ensure_db,
) -> list[TextContent]:
    """Handle the insights_digest tool invocation."""
    report_text = arguments.get("report_text", "")
    project_path = arguments.get("project_path", "")
    session_id = arguments.get("session_id")

    factory = ensure_db()
    db_session = factory()
    try:
        result = handle_insights_digest(
            db_session,
            report_text=report_text,
            project_path=project_path,
            session_id=session_id,
        )
        db_session.commit()

        # If there are CLAUDE.md suggestions, format them for user review
        if result.get("claude_md_suggestions"):
            suggestions = build_suggestions_for_review(
                result["claude_md_suggestions"],
                result.get("insights"),
            )
            result["suggestions_for_review"] = [s.to_dict() for s in suggestions]
            result["review_prompt"] = format_suggestions_for_review(suggestions)
    except Exception as exc:
        db_session.rollback()
        logger.exception("insights_digest tool failed")
        result = {
            "success": False,
            "session_id": session_id,
            "project_path": project_path,
            "insights_count": 0,
            "insights_stored": 0,
            "insights": [],
            "claude_md_suggestions": [],
            "message": f"Error during insights digest: {exc}",
        }
    finally:
        db_session.close()

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


def _handle_apply_claude_md_suggestions_tool(
    arguments: dict[str, Any],
) -> list[TextContent]:
    """Handle the apply_claude_md_suggestions tool invocation."""
    project_path = arguments.get("project_path", "")
    raw_suggestions = arguments.get("suggestions", [])
    decisions = arguments.get("decisions", [])

    try:
        # Rebuild Suggestion objects from raw strings
        suggestions = build_suggestions_for_review(raw_suggestions)

        result = apply_claude_md_suggestions(
            project_path=project_path,
            suggestions=suggestions,
            decisions=decisions,
        )
    except Exception as exc:
        logger.exception("apply_claude_md_suggestions tool failed")
        result = {
            "success": False,
            "accepted": [],
            "rejected": [],
            "skipped": [],
            "applied_text": "",
            "message": f"Error applying suggestions: {exc}",
        }

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


async def run_server() -> None:
    """Start the MCP server in stdio mode."""
    server = create_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    """Start the MCP server (stdio mode)."""
    import asyncio

    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
