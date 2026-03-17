"""Embedding generation for ouroboros-memory.

Wraps Voyage AI (voyage-4) to produce embeddings for text chunks.
Handles batching, graceful API-key-missing errors, phase-aware
content formatting, and retries.
"""

from __future__ import annotations

import logging
import os
from typing import Sequence

logger = logging.getLogger(__name__)

# Voyage AI model and constraints
VOYAGE_MODEL = "voyage-4"
VOYAGE_BATCH_SIZE = 128  # max texts per Voyage API call
EMBEDDING_DIM = 1024  # voyage-4 output dimension


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""

    pass


class ApiKeyMissing(EmbeddingError):
    """Raised when VOYAGE_API_KEY is not set."""

    def __init__(self) -> None:
        super().__init__(
            "VOYAGE_API_KEY environment variable is not set. "
            "Please set it to use embedding features:\n"
            "  export VOYAGE_API_KEY=your-key-here\n"
            "Get a key at https://dash.voyageai.com/"
        )


# Phase context prefixes — prepended to content before embedding to improve
# semantic discrimination between session phases.  The prefix helps the
# embedding model understand the *role* of the text (e.g. a seed spec vs.
# an evaluation report), yielding better recall quality when querying.
PHASE_PREFIXES: dict[str, str] = {
    "interview": "Ouroboros interview phase — discovery and requirements gathering:\n",
    "seed": "Ouroboros seed phase — specification and configuration:\n",
    "run": "Ouroboros run phase — execution output and logs:\n",
    "evaluate": "Ouroboros evaluate phase — quality assessment and results:\n",
    "insight": "Ouroboros insight — friction pattern and improvement suggestion:\n",
}


def get_voyage_client():
    """Get a Voyage AI client, raising ApiKeyMissing if no key is set.

    Returns:
        A voyageai.Client instance.

    Raises:
        ApiKeyMissing: If VOYAGE_API_KEY is not set.
    """
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise ApiKeyMissing()

    import voyageai  # type: ignore[import-untyped]

    return voyageai.Client(api_key=api_key)


def embed_texts(
    texts: Sequence[str],
    *,
    input_type: str = "document",
) -> list[list[float]]:
    """Generate embeddings for a batch of texts using Voyage AI.

    Handles batching internally for large input lists.

    Args:
        texts: Sequence of text strings to embed.
        input_type: Voyage AI input type — "document" for storage,
                     "query" for search queries.

    Returns:
        A list of embedding vectors (list of floats), one per input text.
        Each vector has EMBEDDING_DIM dimensions.

    Raises:
        ApiKeyMissing: If VOYAGE_API_KEY is not set.
        EmbeddingError: If the Voyage API call fails.
    """
    if not texts:
        return []

    client = get_voyage_client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), VOYAGE_BATCH_SIZE):
        batch = list(texts[i : i + VOYAGE_BATCH_SIZE])
        try:
            result = client.embed(
                batch,
                model=VOYAGE_MODEL,
                input_type=input_type,
            )
            all_embeddings.extend(result.embeddings)
        except Exception as exc:
            raise EmbeddingError(
                f"Voyage AI embedding failed for batch {i // VOYAGE_BATCH_SIZE}: {exc}"
            ) from exc

    return all_embeddings


def embed_query(query: str) -> list[float]:
    """Generate a single embedding for a search query.

    Uses input_type="query" for optimized retrieval performance.

    Args:
        query: The search query text.

    Returns:
        An embedding vector (list of floats) with EMBEDDING_DIM dimensions.

    Raises:
        ApiKeyMissing: If VOYAGE_API_KEY is not set.
        EmbeddingError: If the Voyage API call fails.
    """
    result = embed_texts([query], input_type="query")
    return result[0]


def format_phase_content(content: str, phase: str) -> str:
    """Prepend a phase-specific context prefix to content before embedding.

    Adding a semantic prefix helps the embedding model distinguish between
    content from different session phases (interview, seed, run, evaluate,
    insight), improving recall quality when searching across mixed memories.

    Args:
        content: The raw text content from a session phase.
        phase: The session phase name (one of: interview, seed, run,
               evaluate, insight).  Unknown phases are passed through
               without a prefix.

    Returns:
        The content with a phase prefix prepended, or the original content
        if the phase is not recognized.
    """
    prefix = PHASE_PREFIXES.get(phase, "")
    return f"{prefix}{content}" if prefix else content


def embed_session_content(
    texts: Sequence[str],
    phase: str,
    *,
    input_type: str = "document",
) -> list[list[float]]:
    """Generate embeddings for session phase content with phase-aware formatting.

    This is the primary entry point for embedding session artifacts.  It
    prepends a phase-specific prefix to each text before generating
    embeddings, which improves semantic discrimination between different
    artifact types during recall.

    Args:
        texts: Sequence of text strings (typically chunks) to embed.
        phase: Session phase name (interview, seed, run, evaluate, insight).
        input_type: Voyage AI input type — "document" for storage,
                     "query" for search queries.

    Returns:
        A list of embedding vectors (list of floats), one per input text.
        Each vector has EMBEDDING_DIM dimensions.

    Raises:
        ApiKeyMissing: If VOYAGE_API_KEY is not set.
        EmbeddingError: If the Voyage API call fails.
    """
    if not texts:
        return []

    formatted = [format_phase_content(t, phase) for t in texts]
    return embed_texts(formatted, input_type=input_type)
