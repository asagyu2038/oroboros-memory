"""Tests for the chunk-level embedding pipeline.

Validates that content is chunked, embedded, and stored with
proper parent metadata at the chunk level in the database.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.embedder import EMBEDDING_DIM
from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.pipeline import (
    store_multiple_artifacts,
    store_session_artifact,
)


@pytest.fixture
def engine():
    """Create an in-memory SQLite engine for testing."""
    eng = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db_session(engine):
    """Create a test database session."""
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    sess = factory()
    yield sess
    sess.close()


def _mock_embeddings(n: int) -> list[list[float]]:
    """Generate n mock embedding vectors."""
    return [[float(i) / 100.0] * EMBEDDING_DIM for i in range(n)]


class TestStoreSessionArtifact:
    """Tests for the core pipeline function."""

    def test_short_content_single_chunk(self, db_session: Session):
        """Short content produces a single chunk stored in DB."""
        memories = store_session_artifact(
            db_session,
            session_id="sess-001",
            project_path="/proj/test",
            memory_type=MemoryType.INTERVIEW,
            content="What problem are we solving?",
            skip_embedding=True,
        )

        assert len(memories) == 1
        mem = memories[0]
        assert mem.session_id == "sess-001"
        assert mem.project_path == "/proj/test"
        assert mem.type == MemoryType.INTERVIEW
        assert mem.content == "What problem are we solving?"
        assert mem.id is not None

        # Check chunk metadata
        meta = mem.meta
        assert meta["chunk_index"] == 0
        assert meta["total_chunks"] == 1
        assert meta["char_start"] == 0
        assert meta["char_end"] == len("What problem are we solving?")

    def test_long_content_multiple_chunks(self, db_session: Session):
        """Long content produces multiple chunks, each stored separately."""
        long_content = "This is a detailed paragraph about the project. " * 100
        memories = store_session_artifact(
            db_session,
            session_id="sess-002",
            project_path="/proj/test",
            memory_type=MemoryType.SEED,
            content=long_content,
            chunk_size=500,
            chunk_overlap=50,
            skip_embedding=True,
        )

        assert len(memories) > 1

        # All chunks share same session/project/type
        for mem in memories:
            assert mem.session_id == "sess-002"
            assert mem.project_path == "/proj/test"
            assert mem.type == MemoryType.SEED

        # Chunk indices are sequential
        indices = [mem.meta["chunk_index"] for mem in memories]
        assert indices == list(range(len(memories)))

        # Total chunks is consistent
        for mem in memories:
            assert mem.meta["total_chunks"] == len(memories)

        # Each chunk has unique ID
        ids = [mem.id for mem in memories]
        assert len(set(ids)) == len(ids)

        # Each chunk has content (not empty)
        for mem in memories:
            assert len(mem.content) > 0

    def test_custom_metadata_preserved(self, db_session: Session):
        """Custom metadata is merged with chunk metadata."""
        custom_meta = {"model": "gpt-4", "source": "interview_transcript"}
        memories = store_session_artifact(
            db_session,
            session_id="sess-003",
            project_path="/proj/test",
            memory_type=MemoryType.INTERVIEW,
            content="Interview content here.",
            metadata=custom_meta,
            skip_embedding=True,
        )

        assert len(memories) == 1
        meta = memories[0].meta
        # Custom metadata preserved
        assert meta["model"] == "gpt-4"
        assert meta["source"] == "interview_transcript"
        # Chunk metadata added
        assert "chunk_index" in meta
        assert "total_chunks" in meta

    @patch("ouroboros_memory.pipeline.embed_session_content")
    def test_embeddings_stored_per_chunk(self, mock_embed, db_session: Session):
        """Each chunk gets its own embedding vector."""
        long_content = "Sentence about the project. " * 200
        # The chunker will produce N chunks; mock will return N embeddings
        mock_embed.side_effect = lambda texts, phase, **kw: _mock_embeddings(len(texts))

        memories = store_session_artifact(
            db_session,
            session_id="sess-004",
            project_path="/proj/test",
            memory_type=MemoryType.RUN,
            content=long_content,
            chunk_size=500,
            chunk_overlap=50,
        )

        assert len(memories) > 1
        mock_embed.assert_called_once()

        # Verify phase-aware embedding was called with correct phase
        call_args = mock_embed.call_args
        assert call_args[0][1] == "run"  # phase argument

        # Each chunk should have its own embedding
        for i, mem in enumerate(memories):
            vec = mem.embedding_vector
            assert vec is not None
            assert len(vec) == EMBEDDING_DIM

    def test_skip_embedding_stores_without_vectors(self, db_session: Session):
        """skip_embedding=True stores chunks without embedding vectors."""
        memories = store_session_artifact(
            db_session,
            session_id="sess-005",
            project_path="/proj/test",
            memory_type=MemoryType.EVALUATE,
            content="Evaluation results for the session.",
            skip_embedding=True,
        )

        assert len(memories) == 1
        assert memories[0].embedding is None
        assert memories[0].embedding_vector is None

    @patch("ouroboros_memory.pipeline.embed_session_content")
    def test_api_key_missing_falls_back_gracefully(self, mock_embed, db_session: Session):
        """When VOYAGE_API_KEY is missing, chunks are stored without embeddings."""
        from ouroboros_memory.embedder import ApiKeyMissing

        mock_embed.side_effect = ApiKeyMissing()

        memories = store_session_artifact(
            db_session,
            session_id="sess-006",
            project_path="/proj/test",
            memory_type=MemoryType.INSIGHT,
            content="Friction pattern: CLI exits without error message.",
        )

        assert len(memories) == 1
        assert memories[0].embedding is None  # graceful fallback

    def test_empty_content_raises(self, db_session: Session):
        with pytest.raises(ValueError, match="content must be a non-empty string"):
            store_session_artifact(
                db_session,
                session_id="sess-007",
                project_path="/proj/test",
                memory_type=MemoryType.RUN,
                content="",
                skip_embedding=True,
            )

    def test_whitespace_content_raises(self, db_session: Session):
        with pytest.raises(ValueError, match="content must be a non-empty string"):
            store_session_artifact(
                db_session,
                session_id="sess-007",
                project_path="/proj/test",
                memory_type=MemoryType.RUN,
                content="   \n  ",
                skip_embedding=True,
            )

    def test_missing_session_id_raises(self, db_session: Session):
        with pytest.raises(ValueError, match="session_id is required"):
            store_session_artifact(
                db_session,
                session_id="",
                project_path="/proj/test",
                memory_type=MemoryType.RUN,
                content="content",
                skip_embedding=True,
            )

    def test_missing_project_path_raises(self, db_session: Session):
        with pytest.raises(ValueError, match="project_path is required"):
            store_session_artifact(
                db_session,
                session_id="sess-008",
                project_path="",
                memory_type=MemoryType.RUN,
                content="content",
                skip_embedding=True,
            )

    def test_all_memory_types(self, db_session: Session):
        """Pipeline works for all five memory types."""
        for mem_type in MemoryType:
            memories = store_session_artifact(
                db_session,
                session_id=f"sess-types-{mem_type.value}",
                project_path="/proj/test",
                memory_type=mem_type,
                content=f"Content for {mem_type.value} phase.",
                skip_embedding=True,
            )
            assert len(memories) == 1
            assert memories[0].type == mem_type

    def test_chunks_queryable_by_session(self, db_session: Session):
        """Stored chunks can be queried back by session_id."""
        store_session_artifact(
            db_session,
            session_id="sess-query",
            project_path="/proj/test",
            memory_type=MemoryType.RUN,
            content="Long run output. " * 200,
            chunk_size=500,
            chunk_overlap=50,
            skip_embedding=True,
        )

        results = (
            db_session.query(Memory)
            .filter(Memory.session_id == "sess-query")
            .order_by(Memory.created_at)
            .all()
        )
        assert len(results) > 1
        # Verify chunk metadata roundtrips
        for r in results:
            meta = r.meta
            assert "chunk_index" in meta
            assert "total_chunks" in meta

    def test_chunks_queryable_by_project_and_type(self, db_session: Session):
        """Chunks support hybrid project+type filtering."""
        store_session_artifact(
            db_session,
            session_id="sess-hybrid",
            project_path="/proj/alpha",
            memory_type=MemoryType.INTERVIEW,
            content="Interview discussion.",
            skip_embedding=True,
        )
        store_session_artifact(
            db_session,
            session_id="sess-hybrid",
            project_path="/proj/alpha",
            memory_type=MemoryType.SEED,
            content="Seed specification.",
            skip_embedding=True,
        )
        store_session_artifact(
            db_session,
            session_id="sess-hybrid",
            project_path="/proj/beta",
            memory_type=MemoryType.INTERVIEW,
            content="Other project interview.",
            skip_embedding=True,
        )

        results = (
            db_session.query(Memory)
            .filter(
                Memory.project_path == "/proj/alpha",
                Memory.type == MemoryType.INTERVIEW,
            )
            .all()
        )
        assert len(results) == 1
        assert "Interview discussion" in results[0].content


class TestStoreMultipleArtifacts:
    """Tests for bulk artifact storage."""

    def test_multiple_artifacts(self, db_session: Session):
        artifacts = [
            {
                "session_id": "sess-bulk",
                "project_path": "/proj/bulk",
                "memory_type": MemoryType.INTERVIEW,
                "content": "Interview content.",
            },
            {
                "session_id": "sess-bulk",
                "project_path": "/proj/bulk",
                "memory_type": MemoryType.SEED,
                "content": "Seed content.",
            },
            {
                "session_id": "sess-bulk",
                "project_path": "/proj/bulk",
                "memory_type": MemoryType.EVALUATE,
                "content": "Evaluation content.",
            },
        ]

        memories = store_multiple_artifacts(db_session, artifacts, skip_embedding=True)

        assert len(memories) == 3
        types = {m.type for m in memories}
        assert types == {MemoryType.INTERVIEW, MemoryType.SEED, MemoryType.EVALUATE}

    def test_bulk_with_long_content_produces_chunks(self, db_session: Session):
        artifacts = [
            {
                "session_id": "sess-bulk-long",
                "project_path": "/proj/bulk",
                "memory_type": MemoryType.RUN,
                "content": "Run output line. " * 200,
            },
        ]

        memories = store_multiple_artifacts(db_session, artifacts, skip_embedding=True)

        # Should produce multiple chunks
        assert len(memories) > 1
        assert all(m.type == MemoryType.RUN for m in memories)
