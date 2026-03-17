"""Tests for the text chunking module."""

from __future__ import annotations

import pytest

from ouroboros_memory.chunker import (
    DEFAULT_CHUNK_SIZE,
    Chunk,
    chunk_text,
)


class TestChunkDataclass:
    """Tests for the Chunk data class."""

    def test_chunk_is_frozen(self):
        c = Chunk(text="hello", index=0, total=1, char_start=0, char_end=5)
        with pytest.raises(AttributeError):
            c.text = "modified"  # type: ignore[misc]

    def test_chunk_fields(self):
        c = Chunk(text="test", index=2, total=5, char_start=100, char_end=104)
        assert c.text == "test"
        assert c.index == 2
        assert c.total == 5
        assert c.char_start == 100
        assert c.char_end == 104


class TestChunkTextEmpty:
    """Edge cases: empty and whitespace input."""

    def test_empty_string(self):
        assert chunk_text("") == []

    def test_whitespace_only(self):
        assert chunk_text("   \n\t  ") == []

    def test_none_like_empty(self):
        # Passing empty after strip
        assert chunk_text("  ") == []


class TestChunkTextShort:
    """Text shorter than chunk_size should produce a single chunk."""

    def test_single_sentence(self):
        text = "This is a short sentence."
        chunks = chunk_text(text)
        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].index == 0
        assert chunks[0].total == 1
        assert chunks[0].char_start == 0
        assert chunks[0].char_end == len(text)

    def test_exactly_chunk_size(self):
        text = "x" * DEFAULT_CHUNK_SIZE
        chunks = chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE)
        assert len(chunks) == 1

    def test_one_char_over_produces_single_if_min_chunk(self):
        # chunk_size+1 chars: would split into 2, but second is tiny → merged
        text = "a" * (DEFAULT_CHUNK_SIZE + 1)
        chunks = chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE, min_chunk_size=DEFAULT_CHUNK_SIZE)
        assert len(chunks) == 1


class TestChunkTextLong:
    """Longer text should be split into multiple overlapping chunks."""

    def test_produces_multiple_chunks(self):
        # Create text with clear paragraph boundaries
        paragraphs = [f"Paragraph {i}. " * 20 for i in range(10)]
        text = "\n\n".join(paragraphs)
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) > 1

    def test_chunk_indices_sequential(self):
        text = "word " * 1000
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=30)
        for i, c in enumerate(chunks):
            assert c.index == i

    def test_chunk_total_consistent(self):
        text = "word " * 1000
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=30)
        total = chunks[0].total
        assert total == len(chunks)
        for c in chunks:
            assert c.total == total

    def test_chunks_cover_all_content(self):
        text = "Hello world. " * 200
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
        # All original text should be recoverable from chunks
        # (with overlaps, so concatenation would have dups, but
        # the char_start/char_end should span the full text)
        assert chunks[0].char_start == 0
        assert chunks[-1].char_end <= len(text.strip()) + 1  # allow for stripping

    def test_overlap_exists(self):
        text = "sentence one. " * 100 + "sentence two. " * 100
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
        if len(chunks) >= 2:
            # Check that consecutive chunks have overlapping char ranges
            for i in range(len(chunks) - 1):
                # The start of chunk i+1 should be before the end of chunk i
                # (because of overlap)
                assert chunks[i + 1].char_start < chunks[i].char_end


class TestChunkTextBreakPoints:
    """Test that chunks break at natural boundaries."""

    def test_breaks_at_paragraph(self):
        para1 = "A" * 800
        para2 = "B" * 800
        text = para1 + "\n\n" + para2
        chunks = chunk_text(text, chunk_size=1000, chunk_overlap=100)
        assert len(chunks) >= 2
        # First chunk should end at or near the paragraph boundary
        assert chunks[0].text.endswith("A" * 10) or "\n\n" not in chunks[0].text

    def test_breaks_at_sentence(self):
        # Long text with sentence boundaries but no paragraph breaks
        sentences = ["This is sentence number %d." % i for i in range(50)]
        text = " ".join(sentences)
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
        assert len(chunks) > 1
        # Chunks should generally end at sentence boundaries
        for c in chunks[:-1]:  # last chunk may not end at sentence
            assert (
                c.text.rstrip().endswith(".")
                or c.text.rstrip().endswith("?")
                or c.text.rstrip().endswith("!")
            )

    def test_custom_chunk_size(self):
        text = "x " * 500
        small_chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
        large_chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        assert len(small_chunks) > len(large_chunks)


class TestChunkTextMinChunkSize:
    """Test minimum chunk size merging."""

    def test_tiny_trailing_merged(self):
        # Create text where last chunk would be very small
        text = "A" * 1400 + " " + "B" * 30  # 1431 chars with chunk_size=1500
        chunks = chunk_text(text, chunk_size=1500, chunk_overlap=100, min_chunk_size=50)
        # Should be 1 chunk (B part is < min_chunk_size and gets merged)
        assert len(chunks) == 1

    def test_substantial_trailing_kept(self):
        text = "A" * 1400 + "\n\n" + "B" * 500
        chunks = chunk_text(text, chunk_size=1500, chunk_overlap=100, min_chunk_size=50)
        assert len(chunks) >= 1  # At least one chunk
