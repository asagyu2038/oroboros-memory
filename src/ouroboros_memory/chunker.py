"""Text chunking for ouroboros-memory.

Splits session content into overlapping chunks suitable for embedding.
Uses a simple token-aware strategy based on paragraph and sentence boundaries
to produce semantically coherent chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A single chunk of text with positional metadata.

    Attributes:
        text: The chunk content.
        index: Zero-based chunk index within the parent content.
        total: Total number of chunks produced from the parent.
        char_start: Start character offset in the original content.
        char_end: End character offset in the original content.
    """

    text: str
    index: int
    total: int
    char_start: int
    char_end: int


# Default chunk parameters (tuned for voyage-4 which has 32k token context,
# but we want chunks small enough for fine-grained retrieval)
DEFAULT_CHUNK_SIZE = 1500  # ~375 tokens at 4 chars/token
DEFAULT_CHUNK_OVERLAP = 200  # overlap for context continuity
MIN_CHUNK_SIZE = 50  # skip tiny trailing chunks


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    min_chunk_size: int = MIN_CHUNK_SIZE,
) -> list[Chunk]:
    """Split text into overlapping chunks at natural boundaries.

    Strategy:
    1. Walk through the text in windows of ``chunk_size`` characters.
    2. At each window boundary, try to break at a paragraph boundary (\\n\\n),
       then a sentence boundary (. ! ?), then a line break (\\n), and finally
       at a word boundary (space).
    3. Successive chunks overlap by ``chunk_overlap`` characters for continuity.

    Args:
        text: The full text to chunk.
        chunk_size: Target maximum characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
        min_chunk_size: Minimum chunk size; trailing chunks smaller than this
                        are merged into the previous chunk.

    Returns:
        A list of Chunk objects. Returns a single chunk for short text.
        Returns an empty list for empty/whitespace-only input.
    """
    text = text.strip()
    if not text:
        return []

    # Short text: return as single chunk
    if len(text) <= chunk_size:
        return [Chunk(text=text, index=0, total=1, char_start=0, char_end=len(text))]

    chunks: list[Chunk] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # If we haven't reached the end, find a natural break point
        if end < len(text):
            end = _find_break_point(text, start, end)

        chunk_text_str = text[start:end].strip()

        if chunk_text_str:
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    index=len(chunks),
                    total=0,  # filled in later
                    char_start=start,
                    char_end=end,
                )
            )

        # Advance with overlap
        start = end - chunk_overlap if end < len(text) else len(text)
        # Guard against getting stuck
        if start <= chunks[-1].char_start if chunks else 0:
            start = end

    # Merge tiny trailing chunk into the previous one
    if len(chunks) > 1 and len(chunks[-1].text) < min_chunk_size:
        prev = chunks[-2]
        last = chunks[-1]
        merged_text = text[prev.char_start : last.char_end].strip()
        chunks[-2] = Chunk(
            text=merged_text,
            index=prev.index,
            total=0,
            char_start=prev.char_start,
            char_end=last.char_end,
        )
        chunks.pop()

    # Fill in total count
    total = len(chunks)
    chunks = [
        Chunk(
            text=c.text,
            index=c.index,
            total=total,
            char_start=c.char_start,
            char_end=c.char_end,
        )
        for c in chunks
    ]

    return chunks


def _find_break_point(text: str, start: int, end: int) -> int:
    """Find the best break point in text[start:end].

    Tries, in order of preference:
    1. Paragraph boundary (double newline)
    2. Sentence-ending punctuation followed by space/newline
    3. Single newline
    4. Word boundary (space)
    5. Falls back to end if nothing found
    """
    window = text[start:end]

    # 1. Paragraph boundary: find last \\n\\n
    para_break = window.rfind("\n\n")
    if para_break > len(window) // 3:
        return start + para_break + 2  # include the double newline

    # 2. Sentence boundary: last `. ` or `! ` or `? ` or `.\n`
    sentence_re = re.compile(r"[.!?][\s]", re.DOTALL)
    matches = list(sentence_re.finditer(window))
    if matches:
        last_match = matches[-1]
        pos = last_match.end()
        if pos > len(window) // 3:
            return start + pos

    # 3. Single newline
    newline = window.rfind("\n")
    if newline > len(window) // 3:
        return start + newline + 1

    # 4. Word boundary (space)
    space = window.rfind(" ")
    if space > len(window) // 3:
        return start + space + 1

    # 5. Hard cut
    return end
