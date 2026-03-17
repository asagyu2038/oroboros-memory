"""Embedding pipeline for ouroboros-memory.

Orchestrates: content → chunk → embed → store.
Each chunk is stored as its own Memory row with parent metadata,
and its vector is inserted into the vec_memory virtual table.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ouroboros_memory.chunker import chunk_text
from ouroboros_memory.embedder import (
    ApiKeyMissing,
    EmbeddingError,
    embed_session_content,
)
from ouroboros_memory.models import Memory, MemoryType

logger = logging.getLogger(__name__)


def store_session_artifact(
    db_session: Session,
    *,
    session_id: str,
    project_path: str,
    memory_type: MemoryType,
    content: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    skip_embedding: bool = False,
) -> list[Memory]:
    """Chunk, embed, and store a session artifact into the memory database.

    This is the main entry point for the embedding pipeline. It:
    1. Splits ``content`` into overlapping text chunks
    2. Generates embeddings for each chunk via Voyage AI
    3. Stores each chunk as a separate Memory row with parent metadata
    4. Inserts vectors into the vec_memory virtual table for similarity search

    Args:
        db_session: An active SQLAlchemy session (caller manages commit).
        session_id: Ouroboros session ID this content belongs to.
        project_path: Git root path identifying the project.
        memory_type: The artifact type (interview, seed, run, evaluate, insight).
        content: The full text content to chunk and embed.
        metadata: Optional extra metadata to store with each chunk.
                  Parent metadata (chunk_index, total_chunks, etc.) is added
                  automatically.
        chunk_size: Target maximum characters per chunk.
        chunk_overlap: Overlap characters between consecutive chunks.
        skip_embedding: If True, store chunks without generating embeddings.
                        Useful when VOYAGE_API_KEY is not set or for testing.

    Returns:
        List of Memory objects created (one per chunk).

    Raises:
        ValueError: If content is empty or session_id/project_path are missing.
    """
    if not content or not content.strip():
        raise ValueError("content must be a non-empty string")
    if not session_id:
        raise ValueError("session_id is required")
    if not project_path:
        raise ValueError("project_path is required")

    # Step 1: Chunk the content
    chunks = chunk_text(
        content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        logger.warning("Content produced no chunks after chunking")
        return []

    logger.info(
        "Chunked content into %d chunks for session=%s type=%s",
        len(chunks),
        session_id,
        memory_type.value,
    )

    # Step 2: Generate embeddings (unless skipped)
    embeddings: list[list[float]] | None = None
    if not skip_embedding:
        try:
            chunk_texts = [c.text for c in chunks]
            embeddings = embed_session_content(
                chunk_texts,
                memory_type.value,
                input_type="document",
            )
            logger.info("Generated %d embeddings", len(embeddings))
        except ApiKeyMissing:
            logger.warning(
                "VOYAGE_API_KEY not set — storing chunks without embeddings. "
                "Run 'ouroboros-memory embed-backfill' later to generate embeddings."
            )
            embeddings = None
        except EmbeddingError as exc:
            logger.error("Embedding generation failed: %s", exc)
            raise

    # Step 3: Create Memory rows for each chunk
    base_metadata = metadata or {}
    memories: list[Memory] = []
    now = datetime.now(timezone.utc)

    for chunk in chunks:
        # Build chunk-level metadata
        chunk_meta = {
            **base_metadata,
            "chunk_index": chunk.index,
            "total_chunks": chunk.total,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
        }

        mem = Memory(
            session_id=session_id,
            project_path=project_path,
            type=memory_type,
            content=chunk.text,
            created_at=now,
        )
        mem.meta = chunk_meta

        # Set embedding if available
        if embeddings is not None and chunk.index < len(embeddings):
            mem.embedding_vector = embeddings[chunk.index]

        db_session.add(mem)
        memories.append(mem)

    # Flush to generate IDs
    db_session.flush()

    # Step 4: Insert vectors into vec_memory virtual table
    if embeddings is not None:
        _insert_vec_memory(db_session, memories)

    logger.info(
        "Stored %d chunk memories for session=%s type=%s",
        len(memories),
        session_id,
        memory_type.value,
    )

    return memories


def _insert_vec_memory(db_session: Session, memories: list[Memory]) -> None:
    """Insert embedding vectors into the vec_memory virtual table.

    Args:
        db_session: Active SQLAlchemy session.
        memories: Memory objects with embeddings to insert.
    """
    for mem in memories:
        if mem.embedding is None:
            continue
        try:
            vector = mem.embedding_vector
            if vector is None:
                continue
            # sqlite-vec expects the vector as a JSON array
            db_session.execute(
                text(
                    "INSERT OR REPLACE INTO vec_memory (memory_id, embedding) "
                    "VALUES (:memory_id, :embedding)"
                ),
                {
                    "memory_id": mem.id,
                    "embedding": json.dumps(vector),
                },
            )
        except Exception as exc:
            logger.warning(
                "Could not insert vec_memory entry for %s: %s. Vector search may be incomplete.",
                mem.id,
                exc,
            )


def store_multiple_artifacts(
    db_session: Session,
    artifacts: list[dict[str, Any]],
    *,
    skip_embedding: bool = False,
) -> list[Memory]:
    """Store multiple session artifacts in a single batch.

    Convenience wrapper around store_session_artifact for bulk ingestion.

    Args:
        db_session: An active SQLAlchemy session.
        artifacts: List of dicts, each with keys:
            - session_id (str)
            - project_path (str)
            - memory_type (MemoryType)
            - content (str)
            - metadata (dict, optional)
        skip_embedding: If True, skip embedding generation.

    Returns:
        Flat list of all Memory objects created.
    """
    all_memories: list[Memory] = []
    for artifact in artifacts:
        memories = store_session_artifact(
            db_session,
            session_id=artifact["session_id"],
            project_path=artifact["project_path"],
            memory_type=artifact["memory_type"],
            content=artifact["content"],
            metadata=artifact.get("metadata"),
            skip_embedding=skip_embedding,
        )
        all_memories.extend(memories)
    return all_memories
