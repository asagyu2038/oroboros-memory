"""recall_context tool: chunk-level semantic search over memory store.

Embeds a query using Voyage AI (voyage-4), then performs vector similarity
search against chunk embeddings in the sqlite-vec virtual table. Returns
ranked chunk results with parent session context.

The primary search interface is ``hybrid_search``, which combines git-root
(project_path) metadata filtering with semantic similarity scoring from the
sqlite-vec vector index, returning top-5 ranked results by default.
"""

from __future__ import annotations

import json
import logging
import struct
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ouroboros_memory.lazy_store import lazy_store_unstored_sessions
from ouroboros_memory.models import Memory, MemoryType

logger = logging.getLogger(__name__)

# Voyage AI voyage-4 embedding dimension
EMBEDDING_DIM = 1024

# Default number of results for hybrid search
HYBRID_SEARCH_DEFAULT_LIMIT = 5


def _get_voyage_client():
    """Get or create a Voyage AI client.

    Returns:
        voyageai.Client instance, or None if VOYAGE_API_KEY is not set.

    Raises:
        RuntimeError: If the voyageai package is not installed.
    """
    import os

    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        return None

    try:
        import voyageai

        return voyageai.Client(api_key=api_key)
    except ImportError:
        raise RuntimeError(
            "voyageai package is required for embedding queries. Install it with: uv add voyageai"
        )


def embed_query(query: str) -> list[float] | None:
    """Embed a query string using Voyage AI voyage-4.

    Args:
        query: The search query to embed.

    Returns:
        List of floats (embedding vector), or None if VOYAGE_API_KEY is not set.
    """
    client = _get_voyage_client()
    if client is None:
        return None

    result = client.embed([query], model="voyage-3-large", input_type="query")
    return list(result.embeddings[0])


def _serialize_embedding(embedding: list[float]) -> bytes:
    """Serialize a float list to a binary blob for sqlite-vec queries.

    sqlite-vec expects embeddings as little-endian float32 blobs for
    KNN distance queries.

    Args:
        embedding: List of float values.

    Returns:
        Bytes containing little-endian float32 values.
    """
    return struct.pack(f"<{len(embedding)}f", *embedding)


def hybrid_search(
    db_session: Session,
    query: str,
    *,
    project_path: str | None = None,
    session_type: str | None = None,
    limit: int = HYBRID_SEARCH_DEFAULT_LIMIT,
    score_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Hybrid search combining git-root metadata filtering with semantic similarity.

    This is the primary search function for recall_context. It:

    1. Embeds the query using Voyage AI (voyage-4)
    2. Performs KNN vector search via sqlite-vec for candidate retrieval
    3. Applies metadata filters (project_path as git-root, session_type) on
       the candidate set using the memory table
    4. Ranks results by cosine similarity score
    5. Returns top-N results (default 5)

    When vector search is unavailable (no API key or no sqlite-vec), falls
    back to keyword-based search with the same metadata filters applied.

    Args:
        db_session: Active SQLAlchemy session.
        query: Natural language search query.
        project_path: Git root path to scope search to a single project.
            This filters against the ``project_path`` column stored during
            ingestion, which corresponds to the git repository root.
        session_type: Optional memory type filter — one of interview, seed,
            run, evaluate, or insight.
        limit: Maximum results to return (default 5, range 1–100).
        score_threshold: Minimum similarity score to include (0.0–1.0).
            Only applies to vector search mode. Default 0.0.

    Returns:
        List of result dicts, each containing:
        - memory_id: str — unique chunk ID
        - session_id: str — parent Ouroboros session
        - project_path: str — git root path
        - type: str — memory type (interview/seed/run/evaluate/insight)
        - content: str — chunk text
        - metadata: dict — additional metadata
        - created_at: str — ISO timestamp
        - score: float | None — similarity score (None for keyword search)
        - search_method: str — "vector" or "keyword"
    """
    limit = max(1, min(limit, 100))
    score_threshold = max(0.0, min(score_threshold, 1.0))

    # Attempt to embed the query for vector search
    query_embedding = None
    try:
        query_embedding = embed_query(query)
    except Exception as exc:
        logger.warning(
            "Failed to embed query for hybrid search: %s. Falling back to keyword search.",
            exc,
        )

    if query_embedding is not None:
        try:
            results = _vector_search(
                db_session,
                query_embedding,
                project_path=project_path,
                session_type=session_type,
                limit=limit,
                score_threshold=score_threshold,
            )
            return results
        except Exception as exc:
            logger.warning(
                "Vector search failed in hybrid_search: %s. Falling back to keyword search.",
                exc,
            )

    # Fallback: keyword search with same metadata filters
    return _fallback_keyword_search(
        db_session,
        query,
        project_path=project_path,
        session_type=session_type,
        limit=limit,
    )


def _fallback_keyword_search(
    db_session: Session,
    query: str,
    *,
    project_path: str | None = None,
    session_type: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Fallback keyword-based search when vector search is unavailable.

    Uses SQLite LIKE for basic substring matching. This is used when
    VOYAGE_API_KEY is not configured or sqlite-vec is not available.

    Args:
        db_session: Active SQLAlchemy session.
        query: Search query string.
        project_path: Optional project path filter.
        session_type: Optional memory type filter.
        limit: Maximum number of results.

    Returns:
        List of result dicts with chunk content and session context.
    """
    filters = []
    params: dict[str, Any] = {}

    # Basic keyword matching using LIKE
    keywords = query.split()
    if keywords:
        like_clauses = []
        for i, kw in enumerate(keywords):
            param_name = f"kw_{i}"
            like_clauses.append(f"m.content LIKE :kw_{i}")
            params[param_name] = f"%{kw}%"
        filters.append(f"({' OR '.join(like_clauses)})")

    if project_path:
        filters.append("m.project_path = :project_path")
        params["project_path"] = project_path

    if session_type:
        filters.append("m.type = :session_type")
        params["session_type"] = session_type

    where_clause = " AND ".join(filters) if filters else "1=1"

    sql = f"""
        SELECT m.id, m.session_id, m.project_path, m.type, m.content,
               m.metadata, m.created_at
        FROM memory m
        WHERE {where_clause}
        ORDER BY m.created_at DESC
        LIMIT :limit
    """
    params["limit"] = limit

    rows = db_session.execute(text(sql), params).fetchall()

    results = []
    for row in rows:
        results.append(
            {
                "memory_id": row[0],
                "session_id": row[1],
                "project_path": row[2],
                "type": row[3],
                "content": row[4],
                "metadata": json.loads(row[5]) if row[5] else {},
                "created_at": str(row[6]) if row[6] else None,
                "score": None,  # No similarity score for keyword search
                "search_method": "keyword",
            }
        )

    return results


def recall_context(
    db_session: Session,
    query: str,
    *,
    project_path: str | None = None,
    session_type: str | None = None,
    limit: int = 10,
    score_threshold: float = 0.0,
) -> dict[str, Any]:
    """Perform chunk-level semantic search over the memory store.

    Embeds the query using Voyage AI, then uses sqlite-vec to find the
    most similar chunk embeddings. Returns ranked chunks with their parent
    session context (session_id, project_path, types, etc.).

    If VOYAGE_API_KEY is not set or sqlite-vec is unavailable, falls back
    to keyword-based search.

    Args:
        db_session: Active SQLAlchemy session.
        query: Natural language search query.
        project_path: Optional filter — only search within this project.
        session_type: Optional filter — only search this memory type
                      (interview, seed, run, evaluate, insight).
        limit: Maximum number of chunks to return (1–100, default 10).
        score_threshold: Minimum similarity score to include (0.0–1.0).
                         Only applies to vector search. Default 0.0.

    Returns:
        Dict with:
        - success: bool
        - results: list of ranked chunk dicts
        - sessions: dict of session_id -> session context summary
        - total_results: number of results returned
        - search_method: "vector" or "keyword"
        - message: human-readable summary
    """
    # Validate inputs
    if not query or not query.strip():
        return {
            "success": False,
            "results": [],
            "sessions": {},
            "total_results": 0,
            "search_method": "none",
            "message": "Query must be a non-empty string.",
        }

    # Validate session_type if provided
    if session_type is not None:
        try:
            MemoryType(session_type)
        except ValueError:
            valid = [t.value for t in MemoryType]
            return {
                "success": False,
                "results": [],
                "sessions": {},
                "total_results": 0,
                "search_method": "none",
                "message": f"Invalid session_type '{session_type}'. Valid types: {valid}",
            }

    limit = max(1, min(limit, 100))
    score_threshold = max(0.0, min(score_threshold, 1.0))

    # Lazy store: detect and persist any unstored sessions before recall
    lazy_store_results = []
    try:
        lazy_store_results = lazy_store_unstored_sessions(
            db_session,
            project_path=project_path,
        )
        if lazy_store_results:
            stored_count = sum(
                r.get("total_chunks", 0) for r in lazy_store_results if r.get("success")
            )
            if stored_count > 0:
                logger.info(
                    "Lazy store: persisted %d new chunks before recall.",
                    stored_count,
                )
    except Exception as exc:
        logger.warning(
            "Lazy store trigger failed: %s. Proceeding with recall.",
            exc,
        )

    # Delegate to hybrid_search which handles vector/keyword fallback
    results = hybrid_search(
        db_session,
        query,
        project_path=project_path,
        session_type=session_type,
        limit=limit,
        score_threshold=score_threshold,
    )

    # Determine search method from results
    if results and results[0].get("search_method") == "vector":
        search_method = "vector"
    else:
        search_method = "keyword"
        import os

        if not os.environ.get("VOYAGE_API_KEY"):
            logger.info(
                "VOYAGE_API_KEY not set. Using keyword fallback. "
                "Set VOYAGE_API_KEY for semantic vector search."
            )

    # Build session context summaries
    sessions = _build_session_context(db_session, results)

    if not results:
        message = "No matching memories found"
        if project_path:
            message += f" for project '{project_path}'"
        if session_type:
            message += f" of type '{session_type}'"
        message += f" matching query: '{query[:100]}'"
    else:
        message = (
            f"Found {len(results)} relevant chunk(s) across "
            f"{len(sessions)} session(s) using {search_method} search."
        )

    # Build lazy store summary for the response
    lazy_stored_summary = []
    for lr in lazy_store_results:
        if lr.get("success") and lr.get("total_chunks", 0) > 0:
            lazy_stored_summary.append(
                {
                    "session_id": lr.get("session_id"),
                    "total_chunks": lr.get("total_chunks", 0),
                    "phases_stored": lr.get("phases_stored", {}),
                }
            )

    response: dict[str, Any] = {
        "success": True,
        "results": results,
        "sessions": sessions,
        "total_results": len(results),
        "search_method": search_method,
        "message": message,
    }

    if lazy_stored_summary:
        response["lazy_stored_sessions"] = lazy_stored_summary
        session_count = len(lazy_stored_summary)
        chunk_count = sum(s["total_chunks"] for s in lazy_stored_summary)
        response["message"] += (
            f" (Auto-stored {chunk_count} chunks from "
            f"{session_count} new session(s) before search.)"
        )

    return response


def _vector_search(
    db_session: Session,
    query_embedding: list[float],
    *,
    project_path: str | None = None,
    session_type: str | None = None,
    limit: int = 10,
    score_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Perform vector similarity search using sqlite-vec.

    Uses the vec_memory virtual table for KNN search, then joins with
    the memory table for full chunk data and session context.

    Args:
        db_session: Active SQLAlchemy session.
        query_embedding: The query embedding vector.
        project_path: Optional project path filter.
        session_type: Optional memory type filter.
        limit: Maximum results.
        score_threshold: Minimum similarity score.

    Returns:
        List of ranked result dicts.
    """
    # Serialize the embedding to binary format for sqlite-vec
    embedding_blob = _serialize_embedding(query_embedding)

    # We fetch more from vec_memory than needed, then filter in the join
    # because sqlite-vec KNN doesn't support WHERE clauses on joined tables
    fetch_limit = limit * 5 if (project_path or session_type) else limit

    # sqlite-vec KNN query returns (memory_id, distance)
    # distance is L2/cosine distance — lower is more similar
    knn_sql = """
        SELECT v.memory_id, v.distance
        FROM vec_memory v
        WHERE v.embedding MATCH :embedding
          AND k = :fetch_limit
        ORDER BY v.distance
    """

    try:
        knn_rows = db_session.execute(
            text(knn_sql),
            {"embedding": embedding_blob, "fetch_limit": fetch_limit},
        ).fetchall()
    except Exception as exc:
        logger.warning("sqlite-vec KNN query failed: %s", exc)
        raise

    if not knn_rows:
        return []

    # Collect memory IDs and their distances
    id_distance_map: dict[str, float] = {}
    for row in knn_rows:
        memory_id = row[0]
        distance = float(row[1])
        id_distance_map[memory_id] = distance

    # Fetch full memory records for matched IDs
    memory_ids = list(id_distance_map.keys())

    # Build filter query for the memory table
    filters = ["m.id IN ({})".format(", ".join(f":id_{i}" for i in range(len(memory_ids))))]
    params: dict[str, Any] = {f"id_{i}": mid for i, mid in enumerate(memory_ids)}

    if project_path:
        filters.append("m.project_path = :project_path")
        params["project_path"] = project_path

    if session_type:
        filters.append("m.type = :session_type")
        params["session_type"] = session_type

    where_clause = " AND ".join(filters)

    memory_sql = f"""
        SELECT m.id, m.session_id, m.project_path, m.type, m.content,
               m.metadata, m.created_at
        FROM memory m
        WHERE {where_clause}
    """

    memory_rows = db_session.execute(text(memory_sql), params).fetchall()

    # Build results with similarity scores
    results = []
    for row in memory_rows:
        memory_id = row[0]
        distance = id_distance_map.get(memory_id, float("inf"))

        # Convert distance to similarity score (1 / (1 + distance))
        similarity = 1.0 / (1.0 + distance)

        if similarity < score_threshold:
            continue

        results.append(
            {
                "memory_id": memory_id,
                "session_id": row[1],
                "project_path": row[2],
                "type": row[3],
                "content": row[4],
                "metadata": json.loads(row[5]) if row[5] else {},
                "created_at": str(row[6]) if row[6] else None,
                "score": round(similarity, 4),
                "search_method": "vector",
            }
        )

    # Sort by score descending and limit
    results.sort(key=lambda r: r["score"] or 0.0, reverse=True)
    return results[:limit]


def _build_session_context(
    db_session: Session,
    results: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build session context summaries for the search results.

    For each unique session in the results, queries the memory table
    to get a summary of all memory types and counts in that session.

    Args:
        db_session: Active SQLAlchemy session.
        results: List of search result dicts containing session_id.

    Returns:
        Dict mapping session_id -> session context summary dict.
    """
    if not results:
        return {}

    # Collect unique session IDs
    session_ids = list({r["session_id"] for r in results})

    sessions: dict[str, dict[str, Any]] = {}

    for sid in session_ids:
        # Query session-level aggregates
        memories = db_session.query(Memory).filter(Memory.session_id == sid).all()

        if not memories:
            continue

        types_present = sorted(set(m.type.value for m in memories))
        project_paths = sorted(set(m.project_path for m in memories))
        created_dates = [m.created_at for m in memories if m.created_at]

        sessions[sid] = {
            "session_id": sid,
            "total_chunks": len(memories),
            "types": types_present,
            "project_paths": project_paths,
            "earliest": min(created_dates).isoformat() if created_dates else None,
            "latest": max(created_dates).isoformat() if created_dates else None,
            "chunks_in_results": sum(1 for r in results if r["session_id"] == sid),
        }

    return sessions


def handle_recall_context(
    db_session: Session,
    *,
    query: str,
    project_path: str | None = None,
    session_type: str | None = None,
    limit: int = 10,
    score_threshold: float = 0.0,
) -> dict[str, Any]:
    """MCP tool handler for recall_context.

    Wraps recall_context with input validation and error handling
    suitable for MCP tool responses.

    Args:
        db_session: Active SQLAlchemy session.
        query: Natural language search query.
        project_path: Optional project path filter.
        session_type: Optional memory type filter.
        limit: Maximum results (1–100).
        score_threshold: Minimum similarity score (0.0–1.0).

    Returns:
        Dict with success status, results, sessions, and message.
    """
    return recall_context(
        db_session,
        query,
        project_path=project_path,
        session_type=session_type,
        limit=limit,
        score_threshold=score_threshold,
    )
