"""Tests for the chunking strategy module.

Validates that session artifacts are split into meaningful sub-document chunks
with metadata linking each chunk back to its parent session and artifact type.
"""

from __future__ import annotations

from ouroboros_memory.chunking import (
    ChunkingConfig,
    _apply_overlap,
    _hard_split,
    _merge_small_chunks,
    _split_markdown_sections,
    _split_paragraphs,
    _split_yaml_sections,
    chunk_artifact,
)
from ouroboros_memory.models import MemoryType

# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_INTERVIEW = """\
# Interview Session

## Problem Statement

We need to build a caching layer that reduces database load by 80%.
The current system handles 10k requests per second but the DB can only
sustain 2k reads per second.

## Requirements

- Must support TTL-based expiration
- Must handle cache invalidation on writes
- Should be transparent to existing service code

## Constraints

Budget is limited to $500/month for infrastructure.
Timeline is 3 weeks.
"""

SAMPLE_SEED = """\
name: caching-layer
version: "1.0"
description: >
  A Redis-backed caching layer that sits between
  the API gateway and the PostgreSQL database.

acceptance_criteria:
  - Cache hit rate > 90% for read-heavy endpoints
  - P99 latency < 50ms for cached responses
  - Automatic cache invalidation on data mutations

architecture:
  pattern: read-through cache
  storage: Redis Cluster
  eviction: LRU with TTL
"""

SAMPLE_RUN = """\
Starting execution of caching-layer implementation.

Implemented the CacheManager class with read-through logic.
Added Redis connection pooling with health checks.
Created cache key generation strategy based on request fingerprinting.

Unit tests passing: 47/47.
Integration tests passing: 12/12.

Performance benchmark results:
- Cache hit rate: 94.2%
- P99 latency (cached): 12ms
- P99 latency (miss): 230ms
"""

SAMPLE_EVALUATE = """\
## Evaluation Summary

All acceptance criteria met. Implementation quality is high.

## Detailed Results

### Cache Hit Rate
Target: >90%. Actual: 94.2%. PASS.

### Latency
Target: P99 < 50ms. Actual: 12ms cached. PASS.

### Invalidation
Write-through invalidation tested with concurrent writes.
No stale reads observed in 10k iteration stress test. PASS.

## Recommendations

Consider adding metrics dashboard for ongoing monitoring.
"""

SAMPLE_INSIGHT = """\
## Friction Patterns

### Slow CI Pipeline
The CI pipeline takes 45 minutes on average. This blocks rapid iteration.
Suggestion: Parallelize test stages and cache Docker layers.

### Unclear Error Messages
Database connection errors show raw stack traces instead of actionable messages.
Suggestion: Add error middleware that translates common errors to user-friendly messages.
"""


# ── chunk_artifact: Main Entry Point ──────────────────────────────────────────


class TestChunkArtifact:
    """Tests for the main chunk_artifact function."""

    def test_empty_content_returns_empty(self):
        result = chunk_artifact("", "sess-1", "/proj", MemoryType.INTERVIEW)
        assert result == []

    def test_whitespace_only_returns_empty(self):
        result = chunk_artifact("   \n\n  ", "sess-1", "/proj", MemoryType.SEED)
        assert result == []

    def test_short_content_single_chunk(self):
        result = chunk_artifact(
            "Short content.",
            "sess-1",
            "/proj",
            MemoryType.RUN,
        )
        assert len(result) == 1
        assert result[0].content == "Short content."
        assert result[0].chunk_index == 0
        assert result[0].total_chunks == 1

    def test_interview_splits_on_headings(self):
        chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-100",
            "/proj/cache",
            MemoryType.INTERVIEW,
        )
        assert len(chunks) >= 2  # Sections split; small ones may merge
        # Every chunk has correct metadata
        for chunk in chunks:
            assert chunk.metadata["session_id"] == "sess-100"
            assert chunk.metadata["project_path"] == "/proj/cache"
            assert chunk.metadata["artifact_type"] == "interview"
            assert chunk.metadata["total_chunks"] == len(chunks)
            assert chunk.content  # No empty chunks

    def test_seed_splits_on_yaml_keys(self):
        chunks = chunk_artifact(
            SAMPLE_SEED,
            "sess-200",
            "/proj/cache",
            MemoryType.SEED,
        )
        assert len(chunks) >= 2  # Should split on YAML top-level keys
        # Check section titles reference YAML keys
        section_titles = {c.section_title for c in chunks}
        # At least some YAML keys should appear as section titles
        yaml_keys = {"name", "version", "description", "acceptance_criteria", "architecture"}
        assert section_titles & yaml_keys  # Non-empty intersection

    def test_run_splits_paragraphs(self):
        chunks = chunk_artifact(
            SAMPLE_RUN,
            "sess-300",
            "/proj/cache",
            MemoryType.RUN,
        )
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.metadata["artifact_type"] == "run"

    def test_evaluate_splits_on_headings(self):
        chunks = chunk_artifact(
            SAMPLE_EVALUATE,
            "sess-400",
            "/proj/cache",
            MemoryType.EVALUATE,
        )
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.metadata["artifact_type"] == "evaluate"

    def test_insight_splits_on_headings(self):
        chunks = chunk_artifact(
            SAMPLE_INSIGHT,
            "sess-500",
            "/proj/cache",
            MemoryType.INSIGHT,
        )
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.metadata["artifact_type"] == "insight"

    def test_chunk_indices_are_sequential(self):
        chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-1",
            "/proj",
            MemoryType.INTERVIEW,
        )
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_total_chunks_consistent(self):
        chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-1",
            "/proj",
            MemoryType.INTERVIEW,
        )
        total = len(chunks)
        for chunk in chunks:
            assert chunk.total_chunks == total
            assert chunk.metadata["total_chunks"] == total

    def test_extra_metadata_carried_through(self):
        chunks = chunk_artifact(
            "Some content here.",
            "sess-1",
            "/proj",
            MemoryType.RUN,
            extra_metadata={"model": "gpt-4", "run_id": "abc-123"},
        )
        assert len(chunks) == 1
        assert chunks[0].metadata["model"] == "gpt-4"
        assert chunks[0].metadata["run_id"] == "abc-123"

    def test_no_empty_chunks_produced(self):
        """Chunking should never produce chunks with empty content."""
        for content in [SAMPLE_INTERVIEW, SAMPLE_SEED, SAMPLE_RUN, SAMPLE_EVALUATE, SAMPLE_INSIGHT]:
            for mem_type in MemoryType:
                chunks = chunk_artifact(content, "sess-1", "/proj", mem_type)
                for chunk in chunks:
                    assert chunk.content.strip(), f"Empty chunk found for {mem_type}"

    def test_custom_config_small_chunks(self):
        """Small max_chunk_size forces more splits."""
        config = ChunkingConfig(max_chunk_size=200, overlap_size=0, min_chunk_size=20)
        chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-1",
            "/proj",
            MemoryType.INTERVIEW,
            config=config,
        )
        # With a 200-char limit, we should get more chunks than with default 1500
        default_chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-1",
            "/proj",
            MemoryType.INTERVIEW,
        )
        assert len(chunks) >= len(default_chunks)

    def test_overlap_disabled(self):
        """With overlap_size=0, chunks should not contain overlap markers."""
        config = ChunkingConfig(overlap_size=0)
        chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-1",
            "/proj",
            MemoryType.INTERVIEW,
            config=config,
        )
        for chunk in chunks:
            assert not chunk.content.startswith("...")


# ── Section Splitters ─────────────────────────────────────────────────────────


class TestMarkdownSections:
    """Tests for _split_markdown_sections."""

    def test_no_headings(self):
        sections = _split_markdown_sections("Just plain text.\nMore text.")
        assert len(sections) == 1
        assert sections[0][0] == ""  # No title
        assert "plain text" in sections[0][1]

    def test_single_heading(self):
        sections = _split_markdown_sections("## Title\n\nBody text here.")
        assert len(sections) == 1
        assert sections[0][0] == "Title"
        assert "Body text" in sections[0][1]

    def test_multiple_headings(self):
        content = "## A\nBody A\n## B\nBody B\n## C\nBody C"
        sections = _split_markdown_sections(content)
        assert len(sections) == 3
        titles = [s[0] for s in sections]
        assert titles == ["A", "B", "C"]

    def test_preamble_before_first_heading(self):
        content = "Preamble text.\n\n## First Section\nContent."
        sections = _split_markdown_sections(content)
        assert len(sections) == 2
        assert sections[0][0] == ""  # Preamble has no title
        assert "Preamble" in sections[0][1]

    def test_nested_headings(self):
        content = "# Top\nIntro\n## Sub1\nContent1\n### Sub2\nContent2"
        sections = _split_markdown_sections(content)
        assert len(sections) == 3


class TestYamlSections:
    """Tests for _split_yaml_sections."""

    def test_simple_yaml(self):
        content = "name: foo\nversion: 1.0\ndescription: bar"
        sections = _split_yaml_sections(content)
        assert len(sections) == 3
        keys = [s[0] for s in sections]
        assert keys == ["name", "version", "description"]

    def test_multiline_yaml_values(self):
        content = "key1: >\n  long\n  value\nkey2: simple"
        sections = _split_yaml_sections(content)
        assert len(sections) == 2
        assert sections[0][0] == "key1"
        assert sections[1][0] == "key2"

    def test_fallback_to_markdown(self):
        """Non-YAML content should fall back to markdown splitting."""
        content = "## Title\nSome markdown content."
        sections = _split_yaml_sections(content)
        assert len(sections) == 1
        assert sections[0][0] == "Title"


# ── Paragraph and Sentence Splitting ─────────────────────────────────────────


class TestParagraphSplit:
    def test_single_paragraph(self):
        assert _split_paragraphs("One paragraph.") == ["One paragraph."]

    def test_multiple_paragraphs(self):
        result = _split_paragraphs("Para 1.\n\nPara 2.\n\nPara 3.")
        assert result == ["Para 1.", "Para 2.", "Para 3."]

    def test_extra_blank_lines(self):
        result = _split_paragraphs("A.\n\n\n\nB.")
        assert result == ["A.", "B."]

    def test_empty_string(self):
        assert _split_paragraphs("") == []


class TestHardSplit:
    def test_short_text_no_split(self):
        result = _hard_split("Short.", 100)
        assert result == ["Short."]

    def test_splits_at_sentence_boundary(self):
        text = "First sentence. Second sentence. Third sentence."
        result = _hard_split(text, 35)
        assert len(result) >= 2
        # Each chunk should be <= max_size (or a single oversized sentence)
        for chunk in result:
            assert chunk.strip()

    def test_single_long_sentence_kept_whole(self):
        long_sentence = "A" * 200
        result = _hard_split(long_sentence, 100)
        # Single sentence exceeding limit is kept whole
        assert len(result) == 1
        assert result[0] == long_sentence


# ── Merge and Overlap ─────────────────────────────────────────────────────────


class TestMergeSmallChunks:
    def test_no_merge_needed(self):
        chunks = [("A", "x" * 200), ("B", "y" * 200)]
        result = _merge_small_chunks(chunks, min_size=100, max_size=500)
        assert len(result) == 2

    def test_tiny_chunk_merged(self):
        chunks = [("A", "x" * 200), ("B", "hi")]
        result = _merge_small_chunks(chunks, min_size=100, max_size=500)
        assert len(result) == 1
        assert "hi" in result[0][1]

    def test_merge_respects_max_size(self):
        chunks = [("A", "x" * 400), ("B", "y" * 50)]
        result = _merge_small_chunks(chunks, min_size=100, max_size=420)
        # Merging would exceed max_size, so keep separate
        assert len(result) == 2

    def test_empty_input(self):
        assert _merge_small_chunks([], min_size=100, max_size=500) == []


class TestApplyOverlap:
    def test_single_chunk_no_overlap(self):
        chunks = [("A", "content")]
        result = _apply_overlap(chunks, overlap_size=50, max_size=500)
        assert result == chunks

    def test_overlap_prepended(self):
        chunks = [("A", "First chunk content."), ("B", "Second chunk content.")]
        result = _apply_overlap(chunks, overlap_size=10, max_size=500)
        assert len(result) == 2
        assert result[0][1] == "First chunk content."  # First unchanged
        assert result[1][1].startswith("...")  # Overlap marker

    def test_overlap_skipped_if_exceeds_max(self):
        chunks = [("A", "x" * 100), ("B", "y" * 490)]
        result = _apply_overlap(chunks, overlap_size=50, max_size=500)
        # Second chunk is 490 chars; adding overlap would exceed 500
        assert result[1][1] == "y" * 490


# ── Integration: Chunk → Memory compatibility ─────────────────────────────────


class TestChunkToMemoryIntegration:
    """Verify chunks carry all metadata needed to create Memory rows."""

    def test_chunks_have_required_memory_fields(self):
        chunks = chunk_artifact(
            SAMPLE_INTERVIEW,
            "sess-int-1",
            "/proj/demo",
            MemoryType.INTERVIEW,
        )
        for chunk in chunks:
            meta = chunk.metadata
            assert "session_id" in meta
            assert "project_path" in meta
            assert "artifact_type" in meta
            assert "chunk_index" in meta
            assert "total_chunks" in meta
            assert meta["session_id"] == "sess-int-1"
            assert meta["project_path"] == "/proj/demo"
            assert meta["artifact_type"] == "interview"

    def test_all_artifact_types_produce_chunks(self):
        """Every MemoryType should produce at least one chunk for non-empty content."""
        for mem_type in MemoryType:
            chunks = chunk_artifact(
                f"Content for {mem_type.value} artifact.",
                "sess-all",
                "/proj",
                mem_type,
            )
            assert len(chunks) >= 1, f"No chunks for {mem_type}"
            assert chunks[0].metadata["artifact_type"] == mem_type.value

    def test_section_title_in_metadata_when_present(self):
        chunks = chunk_artifact(
            "## My Section\n\nContent here.",
            "sess-st",
            "/proj",
            MemoryType.EVALUATE,
        )
        titled = [c for c in chunks if c.section_title]
        assert len(titled) >= 1
        assert titled[0].metadata["section_title"] == "My Section"
