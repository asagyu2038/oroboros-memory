"""Chunking strategy for splitting session artifacts into sub-document chunks.

Splits content by semantic boundaries (markdown sections, paragraphs, YAML blocks)
with metadata linking each chunk back to its parent session and artifact type.

Chunking hierarchy:
1. Section-level split: Split on markdown headings (## / ###) or YAML top-level keys
2. Paragraph-level split: Split oversized sections into paragraphs
3. Hard split: Split remaining oversized paragraphs at sentence boundaries
4. Overlap: Optional token overlap between consecutive chunks for context continuity
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ouroboros_memory.models import MemoryType

# Default chunk size limits (in characters, not tokens — simpler and sufficient
# for local vector DB use; Voyage AI handles tokenization internally)
DEFAULT_MAX_CHUNK_SIZE = 1500
DEFAULT_OVERLAP_SIZE = 150
DEFAULT_MIN_CHUNK_SIZE = 100


@dataclass(frozen=True)
class Chunk:
    """A sub-document chunk with metadata linking to its parent artifact.

    Attributes:
        content: The text content of this chunk.
        chunk_index: Zero-based position of this chunk within the artifact.
        total_chunks: Total number of chunks the artifact was split into.
        section_title: The heading/section this chunk belongs to, if any.
        metadata: Additional metadata dict carried through to the Memory row.
    """

    content: str
    chunk_index: int
    total_chunks: int  # Set after all chunks are produced; may be 0 initially
    section_title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkingConfig:
    """Configuration for the chunking strategy.

    Attributes:
        max_chunk_size: Maximum character length per chunk.
        overlap_size: Number of characters to overlap between consecutive chunks.
        min_chunk_size: Minimum chunk size; smaller fragments are merged with neighbors.
    """

    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE
    overlap_size: int = DEFAULT_OVERLAP_SIZE
    min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE


# ── Regex patterns for section detection ─────────────────────────────────────

# Markdown heading: lines starting with 1-4 # characters
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)

# YAML top-level key (no leading whitespace, followed by colon)
_YAML_KEY_RE = re.compile(r"^([a-zA-Z_][\w-]*):\s*", re.MULTILINE)

# Paragraph boundary: two or more consecutive newlines
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")

# Sentence boundary (rough): period/question-mark/exclamation followed by space or end
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_artifact(
    content: str,
    session_id: str,
    project_path: str,
    artifact_type: MemoryType,
    *,
    config: ChunkingConfig | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Split a session artifact into semantically meaningful chunks.

    The strategy adapts to the artifact type:
    - **interview / evaluate**: Markdown-oriented; split on headings then paragraphs.
    - **seed**: YAML-oriented; split on top-level keys then paragraphs.
    - **run**: Log-oriented; split on paragraphs then hard-split long blocks.
    - **insight**: Markdown-oriented (same as interview/evaluate).

    Each returned Chunk carries metadata linking it to its parent session,
    project, and artifact type so that stored Memory rows are fully traceable.

    Args:
        content: Raw text content of the session artifact.
        session_id: Ouroboros session ID this artifact belongs to.
        project_path: Git root path identifying the project.
        artifact_type: The MemoryType discriminator for this artifact.
        config: Optional chunking configuration overrides.
        extra_metadata: Additional key-value pairs to attach to every chunk.

    Returns:
        A list of Chunk objects, each with metadata and position info.
        Returns an empty list if content is empty or whitespace-only.
    """
    if not content or not content.strip():
        return []

    cfg = config or ChunkingConfig()
    base_meta = {
        "session_id": session_id,
        "project_path": project_path,
        "artifact_type": artifact_type.value,
        **(extra_metadata or {}),
    }

    # Step 1: Split into sections based on artifact type
    if artifact_type == MemoryType.SEED:
        sections = _split_yaml_sections(content)
    else:
        sections = _split_markdown_sections(content)

    # Step 2: Sub-split oversized sections into paragraph-level chunks
    raw_chunks: list[tuple[str, str]] = []  # (section_title, text)
    for title, text in sections:
        if len(text) <= cfg.max_chunk_size:
            raw_chunks.append((title, text))
        else:
            paragraphs = _split_paragraphs(text)
            for para in paragraphs:
                if len(para) <= cfg.max_chunk_size:
                    raw_chunks.append((title, para))
                else:
                    # Step 3: Hard-split at sentence boundaries
                    for sentence_chunk in _hard_split(para, cfg.max_chunk_size):
                        raw_chunks.append((title, sentence_chunk))

    # Step 4: Merge tiny fragments with their predecessor
    merged = _merge_small_chunks(raw_chunks, cfg.min_chunk_size, cfg.max_chunk_size)

    # Step 5: Apply overlap between consecutive chunks
    if cfg.overlap_size > 0 and len(merged) > 1:
        merged = _apply_overlap(merged, cfg.overlap_size, cfg.max_chunk_size)

    # Step 6: Build final Chunk objects with metadata
    total = len(merged)
    chunks: list[Chunk] = []
    for idx, (title, text) in enumerate(merged):
        chunk_meta = {
            **base_meta,
            "chunk_index": idx,
            "total_chunks": total,
        }
        if title:
            chunk_meta["section_title"] = title

        chunks.append(
            Chunk(
                content=text.strip(),
                chunk_index=idx,
                total_chunks=total,
                section_title=title,
                metadata=chunk_meta,
            )
        )

    return chunks


# ── Section Splitters ─────────────────────────────────────────────────────────


def _split_markdown_sections(content: str) -> list[tuple[str, str]]:
    """Split content on markdown headings into (title, body) tuples.

    If content has no headings, the entire text becomes one section
    with an empty title.
    """
    headings = list(_MD_HEADING_RE.finditer(content))
    if not headings:
        return [("", content.strip())]

    sections: list[tuple[str, str]] = []

    # Text before the first heading (preamble)
    preamble = content[: headings[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    for i, match in enumerate(headings):
        title = match.group(2).strip()
        start = match.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(content)
        body = content[start:end].strip()
        if body:
            sections.append((title, body))

    return sections if sections else [("", content.strip())]


def _split_yaml_sections(content: str) -> list[tuple[str, str]]:
    """Split YAML content on top-level keys into (key, block) tuples.

    Each section captures the key and all content until the next top-level key.
    If content does not look like YAML, falls back to markdown splitting.
    """
    keys = list(_YAML_KEY_RE.finditer(content))
    if not keys:
        return _split_markdown_sections(content)

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(keys):
        key = match.group(1)
        start = match.start()
        end = keys[i + 1].start() if i + 1 < len(keys) else len(content)
        block = content[start:end].strip()
        if block:
            sections.append((key, block))

    return sections if sections else [("", content.strip())]


# ── Paragraph and Sentence Splitters ──────────────────────────────────────────


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs (blocks separated by blank lines)."""
    parts = _PARAGRAPH_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _hard_split(text: str, max_size: int) -> list[str]:
    """Split text at sentence boundaries to fit within max_size.

    If a single sentence exceeds max_size, it is kept whole to avoid
    breaking mid-word (quality > strict size compliance).
    """
    sentences = _SENTENCE_BOUNDARY_RE.split(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks if chunks else [text]


# ── Merge and Overlap ─────────────────────────────────────────────────────────


def _merge_small_chunks(
    chunks: list[tuple[str, str]],
    min_size: int,
    max_size: int,
) -> list[tuple[str, str]]:
    """Merge chunks smaller than min_size with their predecessor.

    Preserves section titles from the first chunk in a merged pair.
    """
    if not chunks:
        return []

    merged: list[tuple[str, str]] = [chunks[0]]

    for title, text in chunks[1:]:
        prev_title, prev_text = merged[-1]
        combined = f"{prev_text}\n\n{text}"

        if len(text) < min_size and len(combined) <= max_size:
            # Merge with predecessor, keep the predecessor's title
            merged[-1] = (prev_title or title, combined)
        else:
            merged.append((title, text))

    return merged


def _apply_overlap(
    chunks: list[tuple[str, str]],
    overlap_size: int,
    max_size: int,
) -> list[tuple[str, str]]:
    """Prepend trailing context from previous chunk to each subsequent chunk.

    This provides continuity for embedding models, improving recall at
    chunk boundaries.
    """
    if len(chunks) <= 1:
        return chunks

    result: list[tuple[str, str]] = [chunks[0]]

    for i in range(1, len(chunks)):
        prev_text = chunks[i - 1][1]
        title, text = chunks[i]

        # Take the last overlap_size characters of the previous chunk
        overlap = prev_text[-overlap_size:].strip()

        # Only prepend if it won't exceed max_size
        candidate = f"...{overlap}\n\n{text}" if overlap else text
        if len(candidate) <= max_size:
            result.append((title, candidate))
        else:
            result.append((title, text))

    return result
