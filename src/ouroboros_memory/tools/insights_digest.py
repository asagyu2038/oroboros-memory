"""insights_digest tool: parse /insights reports and store friction patterns.

Accepts session context (report text, project path, session ID),
invokes the insights parser to extract structured insights, and
stores each one as type='insight' in the vector database via the
existing storage pipeline.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy.orm import Session

from ouroboros_memory.insights_parser import parse_insights_report
from ouroboros_memory.models import MemoryType
from ouroboros_memory.pipeline import store_session_artifact

logger = logging.getLogger(__name__)


def handle_insights_digest(
    db_session: Session,
    *,
    report_text: str,
    project_path: str,
    session_id: str | None = None,
    skip_embedding: bool = False,
) -> dict[str, Any]:
    """Parse an /insights report and store extracted insights as memories.

    Each extracted insight is stored as a separate memory entry with
    type='insight', using the standard storage pipeline for chunking
    and embedding.

    Args:
        db_session: Active SQLAlchemy session (caller manages commit).
        report_text: The raw /insights report text to parse.
        project_path: Project path to associate insights with.
        session_id: Optional session ID. If not provided, one is
                    generated from a hash of the report content.
        skip_embedding: If True, store without generating embeddings.

    Returns:
        Dict with:
        - success: bool
        - session_id: the session ID used
        - project_path: the project path
        - insights_count: number of insights extracted
        - insights_stored: number successfully stored
        - insights: list of insight summaries
        - claude_md_suggestions: list of CLAUDE.md improvement suggestions
        - message: human-readable summary
    """
    if not report_text or not report_text.strip():
        return {
            "success": False,
            "session_id": session_id,
            "project_path": project_path,
            "insights_count": 0,
            "insights_stored": 0,
            "insights": [],
            "claude_md_suggestions": [],
            "message": "No report text provided. Pass the output of /insights as report_text.",
        }

    # Generate session ID from content hash if not provided
    if not session_id:
        content_hash = hashlib.sha256(report_text.encode()).hexdigest()[:12]
        session_id = f"insights-{content_hash}"

    # Parse the report into structured insights
    insights = parse_insights_report(report_text)

    if not insights:
        return {
            "success": False,
            "session_id": session_id,
            "project_path": project_path,
            "insights_count": 0,
            "insights_stored": 0,
            "insights": [],
            "claude_md_suggestions": [],
            "message": "No insights could be extracted from the report text.",
        }

    # Store each insight via the pipeline
    insights_stored = 0
    insight_summaries: list[dict[str, Any]] = []
    claude_md_suggestions: list[str] = []
    total_chunks = 0

    for insight in insights:
        try:
            metadata = {
                "source": "insights_digest",
                "category": insight.category,
                "severity": insight.severity,
                "title": insight.title,
                "content_hash": insight.content_hash,
                **insight.metadata,
            }

            if insight.suggestion:
                metadata["claude_md_suggestion"] = insight.suggestion

            memories = store_session_artifact(
                db_session,
                session_id=session_id,
                project_path=project_path,
                memory_type=MemoryType.INSIGHT,
                content=insight.content,
                metadata=metadata,
                skip_embedding=skip_embedding,
            )

            chunk_count = len(memories)
            total_chunks += chunk_count
            insights_stored += 1

            summary: dict[str, Any] = {
                "category": insight.category,
                "title": insight.title,
                "severity": insight.severity,
                "chunks": chunk_count,
            }
            insight_summaries.append(summary)

            if insight.suggestion:
                claude_md_suggestions.append(insight.suggestion)

            logger.info(
                "Stored insight '%s' (%s/%s) as %d chunks",
                insight.title,
                insight.category,
                insight.severity,
                chunk_count,
            )

        except Exception as exc:
            logger.error(
                "Failed to store insight '%s': %s",
                insight.title,
                exc,
            )
            insight_summaries.append(
                {
                    "category": insight.category,
                    "title": insight.title,
                    "severity": insight.severity,
                    "chunks": 0,
                    "error": str(exc),
                }
            )

    # Build summary message
    if insights_stored > 0:
        message = (
            f"Extracted and stored {insights_stored} insight(s) "
            f"({total_chunks} total chunks) from /insights report."
        )
        if claude_md_suggestions:
            message += (
                f" Generated {len(claude_md_suggestions)} CLAUDE.md improvement suggestion(s)."
            )
    else:
        message = "Insights were extracted but none could be stored. Check logs for details."

    return {
        "success": insights_stored > 0,
        "session_id": session_id,
        "project_path": project_path,
        "insights_count": len(insights),
        "insights_stored": insights_stored,
        "insights": insight_summaries,
        "claude_md_suggestions": claude_md_suggestions,
        "message": message,
    }
