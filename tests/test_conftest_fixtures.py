"""Tests validating that shared conftest.py fixtures work correctly.

Ensures the mock fixtures for Voyage AI and Ouroboros DB are properly
configured and usable by downstream test modules.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from ouroboros_memory.embedder import EMBEDDING_DIM, embed_texts
from ouroboros_memory.models import Memory, MemoryType
from ouroboros_memory.ouroboros_reader import read_latest_session

# conftest is auto-loaded by pytest but we need direct imports for tests
_tests_dir = str(Path(__file__).resolve().parent)
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)

from conftest import (  # noqa: E402
    MOCK_EMBEDDING_DIM,
    MockVoyageClient,
    MockVoyageEmbedResult,
    make_embedding,
    make_embeddings,
)

# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


class TestMakeEmbedding:
    def test_default_dimension(self):
        vec = make_embedding()
        assert len(vec) == MOCK_EMBEDDING_DIM

    def test_custom_dimension(self):
        vec = make_embedding(dim=64)
        assert len(vec) == 64

    def test_different_seeds_produce_different_vectors(self):
        v1 = make_embedding(seed=0.1)
        v2 = make_embedding(seed=0.5)
        assert v1 != v2

    def test_deterministic(self):
        assert make_embedding(seed=0.3) == make_embedding(seed=0.3)


class TestMakeEmbeddings:
    def test_count(self):
        vecs = make_embeddings(5)
        assert len(vecs) == 5

    def test_each_vector_correct_dim(self):
        for vec in make_embeddings(3):
            assert len(vec) == MOCK_EMBEDDING_DIM

    def test_vectors_are_distinguishable(self):
        vecs = make_embeddings(3)
        assert vecs[0] != vecs[1]
        assert vecs[1] != vecs[2]


# ---------------------------------------------------------------------------
# MockVoyageClient tests
# ---------------------------------------------------------------------------


class TestMockVoyageClient:
    def test_normal_response(self):
        client = MockVoyageClient()
        result = client.embed(["hello", "world"], model="voyage-4", input_type="document")
        assert isinstance(result, MockVoyageEmbedResult)
        assert len(result.embeddings) == 2
        assert len(result.embeddings[0]) == MOCK_EMBEDDING_DIM

    def test_tracks_call_count(self):
        client = MockVoyageClient()
        client.embed(["a"], model="voyage-4", input_type="document")
        client.embed(["b"], model="voyage-4", input_type="query")
        assert client.call_count == 2

    def test_tracks_call_history(self):
        client = MockVoyageClient()
        client.embed(["text1"], model="voyage-4", input_type="document")
        assert len(client.call_history) == 1
        assert client.call_history[0]["texts"] == ["text1"]
        assert client.call_history[0]["input_type"] == "document"

    def test_error_mode(self):
        client = MockVoyageClient(error=ValueError("API down"))
        with pytest.raises(ValueError, match="API down"):
            client.embed(["test"], model="voyage-4", input_type="document")

    def test_rate_limit_mode(self):
        client = MockVoyageClient(
            error=RuntimeError("429 rate limited"),
            error_after=2,
        )
        # First two calls succeed
        client.embed(["a"], model="voyage-4", input_type="document")
        client.embed(["b"], model="voyage-4", input_type="document")
        # Third call triggers the error
        with pytest.raises(RuntimeError, match="429"):
            client.embed(["c"], model="voyage-4", input_type="document")

    def test_default_error_after_message(self):
        client = MockVoyageClient(error_after=0)
        with pytest.raises(RuntimeError, match="Rate limit"):
            client.embed(["x"], model="voyage-4", input_type="document")


# ---------------------------------------------------------------------------
# Voyage AI patching fixtures
# ---------------------------------------------------------------------------


class TestPatchVoyageClient:
    def test_embed_texts_uses_mock(self, patch_voyage_client):
        """embed_texts should use the mocked client, not real Voyage API."""
        result = embed_texts(["test text"])
        assert len(result) == 1
        assert len(result[0]) == EMBEDDING_DIM
        assert patch_voyage_client.call_count == 1

    def test_embed_texts_error_fixture(self, patch_voyage_client_error):
        """Error fixture causes embed_texts to raise EmbeddingError."""
        from ouroboros_memory.embedder import EmbeddingError

        with pytest.raises(EmbeddingError):
            embed_texts(["test"])

    def test_no_api_key_fixture(self, no_voyage_api_key):
        """no_voyage_api_key fixture removes VOYAGE_API_KEY from env."""
        import os

        assert "VOYAGE_API_KEY" not in os.environ


# ---------------------------------------------------------------------------
# Memory DB fixtures
# ---------------------------------------------------------------------------


class TestMemorySession:
    def test_session_works(self, memory_session: Session):
        """Can insert and query using the in-memory session."""
        mem = Memory(
            session_id="fix-001",
            project_path="/proj",
            type=MemoryType.RUN,
            content="Fixture test content",
        )
        memory_session.add(mem)
        memory_session.flush()

        result = memory_session.query(Memory).filter(Memory.session_id == "fix-001").one()
        assert result.content == "Fixture test content"

    def test_session_isolation(self, memory_session: Session):
        """Each test gets a clean session (rollback after test)."""
        count = memory_session.query(Memory).count()
        assert count == 0  # Clean slate


class TestSeededMemorySession:
    def test_has_expected_rows(self, seeded_memory_session: Session):
        count = seeded_memory_session.query(Memory).count()
        assert count == 8

    def test_has_two_projects(self, seeded_memory_session: Session):
        projects = {r[0] for r in seeded_memory_session.query(Memory.project_path).distinct().all()}
        assert projects == {"/proj/alpha", "/proj/beta"}

    def test_has_three_sessions(self, seeded_memory_session: Session):
        sessions = {r[0] for r in seeded_memory_session.query(Memory.session_id).distinct().all()}
        assert sessions == {"alpha-001", "beta-001", "alpha-002"}

    def test_embeddings_are_set(self, seeded_memory_session: Session):
        mems = seeded_memory_session.query(Memory).all()
        for mem in mems:
            assert mem.embedding_vector is not None
            assert len(mem.embedding_vector) == MOCK_EMBEDDING_DIM


class TestFileDb:
    def test_file_db_returns_engine_and_session(self, file_db):
        engine, session = file_db
        assert session is not None
        mem = Memory(
            session_id="fdb-001",
            project_path="/proj",
            type=MemoryType.SEED,
            content="File DB test",
        )
        session.add(mem)
        session.commit()
        assert session.query(Memory).count() == 1


# ---------------------------------------------------------------------------
# Ouroboros source DB fixtures
# ---------------------------------------------------------------------------


class TestOuroborosDb:
    def test_has_sessions_table(self, ouroboros_db):
        conn = sqlite3.connect(str(ouroboros_db))
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
        conn.close()
        assert "sessions" in tables
        assert "session_artifacts" in tables

    def test_has_complete_session(self, ouroboros_db):
        conn = sqlite3.connect(str(ouroboros_db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM session_artifacts WHERE session_id = ?",
            ("ooo-sess-001",),
        ).fetchall()
        conn.close()
        phases = {row["phase"] for row in rows}
        assert phases == {"interview", "seed", "run", "evaluate"}

    def test_has_incomplete_session(self, ouroboros_db):
        conn = sqlite3.connect(str(ouroboros_db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM session_artifacts WHERE session_id = ?",
            ("ooo-sess-002",),
        ).fetchall()
        conn.close()
        phases = {row["phase"] for row in rows}
        assert "evaluate" not in phases

    def test_reader_works_with_fixture(self, ouroboros_db):
        """ouroboros_reader can read from the mock DB."""
        info = read_latest_session("/proj/alpha", db_path=ouroboros_db)
        assert info is not None
        assert info.session_id in ("ooo-sess-001", "ooo-sess-002")


class TestOuroborosDbDenormalized:
    def test_denormalized_schema(self, ouroboros_db_denormalized):
        conn = sqlite3.connect(str(ouroboros_db_denormalized))
        cursor = conn.execute("PRAGMA table_info(sessions)")
        cols = {row[1] for row in cursor.fetchall()}
        conn.close()
        assert {"interview", "seed", "run", "evaluate"} <= cols

    def test_reader_works_with_denormalized(self, ouroboros_db_denormalized):
        info = read_latest_session("/proj/gamma", db_path=ouroboros_db_denormalized)
        assert info is not None
        assert info.session_id == "denorm-001"


class TestOuroborosDbEmpty:
    def test_empty_returns_none(self, ouroboros_db_empty):
        info = read_latest_session("/proj/alpha", db_path=ouroboros_db_empty)
        assert info is None


class TestMockOuroborosDbPath:
    def test_patches_find_ouroboros_db(self, mock_ouroboros_db_path):
        """The patched reader finds the mock DB without explicit path."""
        info = read_latest_session("/proj/alpha")
        assert info is not None
