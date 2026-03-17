"""Parser for /insights reports.

Extracts structured friction patterns and improvement suggestions
from Ouroboros /insights output. Each extracted insight becomes a
separate memory entry of type='insight' in the vector database.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Insight:
    """A single extracted insight from an /insights report.

    Attributes:
        category: The insight category (e.g., 'friction', 'pattern',
                  'suggestion', 'observation').
        title: Short summary of the insight.
        content: Full text description of the insight.
        severity: Optional severity level (high, medium, low).
        suggestion: Optional CLAUDE.md improvement suggestion.
        metadata: Additional structured data extracted from the report.
    """

    category: str
    title: str
    content: str
    severity: str = "medium"
    suggestion: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """Generate a short hash of the content for deduplication."""
        return hashlib.sha256(self.content.encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the insight to a JSON-compatible dict."""
        return {
            "category": self.category,
            "title": self.title,
            "content": self.content,
            "severity": self.severity,
            "suggestion": self.suggestion,
            "metadata": self.metadata,
            "content_hash": self.content_hash,
        }


# Patterns for identifying sections in /insights reports
_SECTION_HEADERS = re.compile(
    r"^#{1,4}\s+(.+?)$",
    re.MULTILINE,
)

_BULLET_PATTERN = re.compile(
    r"^(?:\s*)[-*•]\s+(.+?)$",
    re.MULTILINE,
)

_NUMBERED_PATTERN = re.compile(
    r"^(?:\s*)\d+[.)]\s+(.+?)$",
    re.MULTILINE,
)

_SEVERITY_KEYWORDS = {
    "high": ["critical", "severe", "blocking", "major", "urgent", "error", "fail"],
    "medium": ["moderate", "notable", "warning", "friction", "issue", "problem"],
    "low": ["minor", "cosmetic", "suggestion", "nitpick", "could", "consider"],
}

_CATEGORY_KEYWORDS = {
    "friction": [
        "friction",
        "pain point",
        "struggle",
        "difficult",
        "workaround",
        "slow",
        "timeout",
        "retry",
        "repeated",
        "confusion",
    ],
    "pattern": [
        "pattern",
        "recurring",
        "trend",
        "consistent",
        "common",
        "frequent",
        "typical",
        "observed",
    ],
    "suggestion": [
        "suggest",
        "recommend",
        "improve",
        "should",
        "could",
        "better",
        "optimize",
        "enhancement",
        "consider",
    ],
    "observation": [
        "note",
        "observation",
        "interesting",
        "noticed",
        "found",
        "discovered",
        "learned",
        "insight",
    ],
}


def _detect_severity(text: str) -> str:
    """Detect severity level from text content."""
    text_lower = text.lower()
    for severity, keywords in _SEVERITY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return severity
    return "medium"


def _detect_category(text: str) -> str:
    """Detect insight category from text content."""
    text_lower = text.lower()
    best_category = "observation"
    best_score = 0

    for category, keywords in _CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_category = category

    return best_category


def _generate_claude_md_suggestion(insight: Insight) -> str | None:
    """Generate a CLAUDE.md improvement suggestion for a friction insight."""
    if insight.category not in ("friction", "pattern"):
        return None

    content_lower = insight.content.lower()

    # Generate specific suggestions based on common friction patterns
    if any(kw in content_lower for kw in ["timeout", "slow", "performance"]):
        return (
            f"Add performance guidance to CLAUDE.md: "
            f"Document known slow operations and recommended timeouts "
            f"related to: {insight.title}"
        )

    if any(kw in content_lower for kw in ["retry", "flaky", "intermittent"]):
        return (
            f"Add retry strategy to CLAUDE.md: "
            f"Document expected intermittent behaviors and retry approaches "
            f"for: {insight.title}"
        )

    if any(kw in content_lower for kw in ["confusion", "unclear", "ambiguous"]):
        return (
            f"Clarify conventions in CLAUDE.md: "
            f"Add explicit guidance to reduce ambiguity "
            f"about: {insight.title}"
        )

    if any(kw in content_lower for kw in ["workaround", "hack", "manual"]):
        return (
            f"Document workaround in CLAUDE.md: "
            f"Capture known workaround as an official practice "
            f"for: {insight.title}"
        )

    return f"Consider adding guidance to CLAUDE.md about: {insight.title}"


def parse_insights_report(report_text: str) -> list[Insight]:
    """Parse an /insights report into structured Insight objects.

    Handles various report formats:
    - Markdown with section headers and bullet points
    - Numbered lists
    - Plain text paragraphs

    Args:
        report_text: The raw text output from an /insights command.

    Returns:
        List of extracted Insight objects, one per identified pattern.
    """
    if not report_text or not report_text.strip():
        return []

    insights: list[Insight] = []
    sections = _split_into_sections(report_text)

    for section_title, section_body in sections:
        section_insights = _parse_section(section_title, section_body)
        insights.extend(section_insights)

    # If no sections were found, treat the whole report as one insight
    if not insights and report_text.strip():
        category = _detect_category(report_text)
        severity = _detect_severity(report_text)
        insight = Insight(
            category=category,
            title=_extract_title(report_text),
            content=report_text.strip(),
            severity=severity,
        )
        insight.suggestion = _generate_claude_md_suggestion(insight)
        insights.append(insight)

    # Generate suggestions for friction/pattern insights
    for insight in insights:
        if insight.suggestion is None:
            insight.suggestion = _generate_claude_md_suggestion(insight)

    return insights


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split report text into (title, body) sections based on headers."""
    headers = list(_SECTION_HEADERS.finditer(text))

    if not headers:
        return []

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(headers):
        title = match.group(1).strip()
        start = match.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, body))

    return sections


def _parse_section(title: str, body: str) -> list[Insight]:
    """Parse a section into individual insights."""
    insights: list[Insight] = []

    # Extract bullet points and numbered items as individual insights
    bullets = _BULLET_PATTERN.findall(body)
    numbered = _NUMBERED_PATTERN.findall(body)
    items = bullets + numbered

    if items:
        for item_text in items:
            item_text = item_text.strip()
            if not item_text or len(item_text) < 10:
                continue

            category = _detect_category(f"{title} {item_text}")
            severity = _detect_severity(item_text)

            insight = Insight(
                category=category,
                title=_truncate_title(item_text),
                content=f"{title}: {item_text}",
                severity=severity,
                metadata={"section": title},
            )
            insights.append(insight)
    else:
        # No bullets or numbered items — treat entire section body as one insight
        category = _detect_category(f"{title} {body}")
        severity = _detect_severity(body)

        insight = Insight(
            category=category,
            title=title,
            content=f"{title}\n\n{body}",
            severity=severity,
            metadata={"section": title},
        )
        insights.append(insight)

    return insights


def _extract_title(text: str) -> str:
    """Extract a short title from the first line of text."""
    first_line = text.strip().split("\n")[0]
    # Remove markdown formatting
    first_line = re.sub(r"^#+\s*", "", first_line)
    first_line = re.sub(r"^[-*]\s*", "", first_line)
    return _truncate_title(first_line)


def _truncate_title(text: str, max_length: int = 80) -> str:
    """Truncate text to a reasonable title length."""
    text = text.strip()
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."
