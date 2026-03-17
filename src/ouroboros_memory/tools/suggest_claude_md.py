"""CLAUDE.md suggestion approval flow.

Presents proposed CLAUDE.md improvements interactively and collects
accept/reject decisions per suggestion. Works as a two-phase MCP flow:

1. insights_digest returns suggestions with IDs → Claude presents to user
2. User decides accept/reject per suggestion → apply_claude_md_suggestions
   writes accepted ones to CLAUDE.md

This module handles phase 2: validating decisions and applying accepted
suggestions to the project's CLAUDE.md file.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Suggestion:
    """A single CLAUDE.md improvement suggestion with review status.

    Attributes:
        id: Short unique identifier for the suggestion.
        content: The suggestion text describing what to add to CLAUDE.md.
        category: The insight category that generated this suggestion.
        severity: Severity of the underlying insight.
        status: Review status: pending, accepted, or rejected.
    """

    id: str
    content: str
    category: str = "friction"
    severity: str = "medium"
    status: str = "pending"  # pending | accepted | rejected

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category,
            "severity": self.severity,
            "status": self.status,
        }


def build_suggestions_for_review(
    claude_md_suggestions: list[str],
    insights: list[dict[str, Any]] | None = None,
) -> list[Suggestion]:
    """Convert raw suggestion strings into Suggestion objects with IDs.

    Each suggestion gets a short deterministic ID based on content hash
    so that accept/reject decisions can reference them unambiguously.

    Args:
        claude_md_suggestions: List of suggestion text strings from
            insights_digest output.
        insights: Optional list of insight summary dicts (from insights_digest
            response) to pull category/severity from.

    Returns:
        List of Suggestion objects ready for user review.
    """
    suggestions: list[Suggestion] = []
    insights_list = insights or []

    for idx, text in enumerate(claude_md_suggestions):
        content_hash = hashlib.sha256(text.encode()).hexdigest()[:8]
        suggestion_id = f"s-{idx + 1}-{content_hash}"

        # Try to match with insight metadata
        category = "friction"
        severity = "medium"
        if idx < len(insights_list):
            category = insights_list[idx].get("category", "friction")
            severity = insights_list[idx].get("severity", "medium")

        suggestions.append(
            Suggestion(
                id=suggestion_id,
                content=text,
                category=category,
                severity=severity,
                status="pending",
            )
        )

    return suggestions


def format_suggestions_for_review(suggestions: list[Suggestion]) -> str:
    """Format suggestions into a human-readable review prompt.

    Produces numbered suggestions with metadata that Claude can present
    to the user for accept/reject decisions.

    Args:
        suggestions: List of Suggestion objects to present.

    Returns:
        Formatted string ready for user presentation.
    """
    if not suggestions:
        return "No CLAUDE.md improvement suggestions to review."

    lines = [
        "## CLAUDE.md Improvement Suggestions",
        "",
        f"Found {len(suggestions)} suggestion(s) based on detected friction patterns.",
        "Review each suggestion and decide whether to accept or reject it.",
        "",
    ]

    for i, s in enumerate(suggestions, 1):
        severity_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(s.severity, "⚪")
        lines.append(f"### Suggestion {i} [{s.id}]")
        lines.append(f"**Category:** {s.category} | **Severity:** {severity_icon} {s.severity}")
        lines.append(f"**Proposed change:** {s.content}")
        lines.append("")

    lines.append("---")
    lines.append(
        "To apply suggestions, call `apply_claude_md_suggestions` with the "
        'list of decisions: `{"decisions": [{"id": "s-1-...", "action": "accept"}, ...]}`'
    )
    lines.append("")
    lines.append("Valid actions: `accept` or `reject`")

    return "\n".join(lines)


def apply_claude_md_suggestions(
    *,
    project_path: str,
    suggestions: list[Suggestion],
    decisions: list[dict[str, str]],
) -> dict[str, Any]:
    """Apply user decisions to CLAUDE.md suggestions.

    Processes each decision (accept/reject), writes accepted suggestions
    to the project's CLAUDE.md file as additional guidance, and returns
    a summary of what was applied.

    Args:
        project_path: Path to the project root where CLAUDE.md lives.
        suggestions: The full list of Suggestion objects being reviewed.
        decisions: List of dicts with 'id' and 'action' ('accept'/'reject')
            keys. Suggestions not mentioned default to 'reject'.

    Returns:
        Dict with:
        - success: bool
        - accepted: list of accepted suggestion IDs
        - rejected: list of rejected suggestion IDs
        - skipped: list of IDs not found in suggestions
        - applied_text: the text that was appended to CLAUDE.md (if any)
        - message: human-readable summary
    """
    # Build lookup for suggestions by ID
    suggestion_map = {s.id: s for s in suggestions}

    # Parse decisions
    decision_map: dict[str, str] = {}
    skipped_ids: list[str] = []

    for decision in decisions:
        dec_id = decision.get("id", "")
        action = decision.get("action", "reject").lower().strip()

        if dec_id not in suggestion_map:
            skipped_ids.append(dec_id)
            continue

        if action not in ("accept", "reject"):
            logger.warning(
                "Invalid action '%s' for suggestion %s, defaulting to reject",
                action,
                dec_id,
            )
            action = "reject"

        decision_map[dec_id] = action

    # Apply decisions to suggestions
    accepted: list[Suggestion] = []
    rejected: list[Suggestion] = []

    for s in suggestions:
        action = decision_map.get(s.id, "reject")
        s.status = "accepted" if action == "accept" else "rejected"
        if s.status == "accepted":
            accepted.append(s)
        else:
            rejected.append(s)

    # Build the CLAUDE.md addition block from accepted suggestions
    applied_text = ""
    if accepted:
        applied_text = _build_claude_md_block(accepted)
        _write_to_claude_md(project_path, applied_text)

    accepted_ids = [s.id for s in accepted]
    rejected_ids = [s.id for s in rejected]

    if accepted:
        message = (
            f"Applied {len(accepted)} suggestion(s) to CLAUDE.md. "
            f"Rejected {len(rejected)} suggestion(s)."
        )
    elif suggestions:
        message = f"All {len(rejected)} suggestion(s) were rejected. No changes made to CLAUDE.md."
    else:
        message = "No suggestions to process."

    if skipped_ids:
        message += f" {len(skipped_ids)} ID(s) not found."

    return {
        "success": True,
        "accepted": accepted_ids,
        "rejected": rejected_ids,
        "skipped": skipped_ids,
        "applied_text": applied_text,
        "message": message,
    }


# ── CLAUDE.md Section Markers ──────────────────────

INSIGHTS_SECTION_START = "<!-- ouroboros-memory:insights-start -->"
INSIGHTS_SECTION_END = "<!-- ouroboros-memory:insights-end -->"


def _build_claude_md_block(accepted: list[Suggestion]) -> str:
    """Build the CLAUDE.md text block from accepted suggestions.

    Uses sentinel markers so the block can be updated/replaced on
    subsequent runs without duplicating content.
    """
    lines = [
        INSIGHTS_SECTION_START,
        "",
        "## Insights-Based Guidance",
        "",
        "The following guidance was generated from friction pattern analysis",
        "and approved for inclusion:",
        "",
    ]

    for s in accepted:
        lines.append(f"- {s.content}")

    lines.append("")
    lines.append(INSIGHTS_SECTION_END)

    return "\n".join(lines)


def _write_to_claude_md(project_path: str, block: str) -> None:
    """Write (or replace) the insights section in CLAUDE.md.

    If an existing insights section is found, it is replaced.
    Otherwise, the block is appended to the end of the file.
    """
    claude_md_path = Path(project_path) / "CLAUDE.md"

    if claude_md_path.exists():
        content = claude_md_path.read_text(encoding="utf-8")

        # Replace existing insights section if present
        if INSIGHTS_SECTION_START in content:
            start_idx = content.find(INSIGHTS_SECTION_START)
            end_idx = content.find(INSIGHTS_SECTION_END)
            if end_idx != -1:
                end_idx += len(INSIGHTS_SECTION_END)
                # Trim surrounding whitespace
                while end_idx < len(content) and content[end_idx] == "\n":
                    end_idx += 1
                prefix = content[:start_idx].rstrip("\n")
                suffix = content[end_idx:]
                content = prefix + "\n\n" + block + "\n" + suffix
                claude_md_path.write_text(content, encoding="utf-8")
                return

        # Append to existing file
        separator = "\n" if content and not content.endswith("\n") else ""
        claude_md_path.write_text(content + separator + "\n" + block + "\n", encoding="utf-8")
    else:
        # Create new CLAUDE.md with just the insights block
        claude_md_path.write_text(block + "\n", encoding="utf-8")
