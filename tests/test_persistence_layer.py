"""Unit tests for the persistence/storage layer with mocked Ouroboros DB.

Covers the full lifecycle of store, retrieve, search, update, delete
operations on the memory database, using a mocked Ouroboros DB as the
session artifact source. Tests exercise:

- Store: Ingest session artifacts from mocked Ouroboros DB into memory
- Retrieve: Query memories by session, project, type, and combinations
- Search: Keyword fallback search with metadata filters
- Update: Re-store (overwrite) sessions, partial re-store
- Delete: Forget by session, by project, bulk wipe, and isolation
- Edge cases: Empty DB, concurrent sessions, large payloads, special chars
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.db import (
    EMBEDDING_DIM,
    create_db_engine,
    forget_by_session,
    get_session_factory,
    init_db,
)
from ouroboros_memory.models import Base, Memory, MemoryType
from ouroboros_memory.operations import forget_all
from ouroboros_memory.tools.recall import (
    _fallback_keyword_search,
    recall_context,
)
from ouroboros_memory.tools.store_session import handle_store_session

# ──────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────


@pytest.fixture
def engine():
    """In-memory SQLite engine with schema initialized."""
    eng = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db_session(engine):
    """SQLAlchemy session for the in-memory test database."""
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    sess = factory()
    yield sess
    sess.close()


@pytest.fixture
def mock_ouroboros_db(tmp_path: Path):
    """Create a mock Ouroboros SQLite database with normalized schema.

    Returns the path to the mock DB file and a helper to insert sessions.
    """
    db_path = tmp_path / "ouroboros.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT,
            created_at TEXT,
            status TEXT DEFAULT 'completed'
        )
    """)
    conn.execute("""
        CREATE TABLE session_artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            phase TEXT,
            content TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )
    """)
    conn.commit()

    def insert_session(
        session_id: str,
        project_path: str,
        artifacts: dict[str, str],
        created_at: str | None = None,
    ) -> None:
        ts = created_at or datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO sessions (id, project_path, created_at) VALUES (?, ?, ?)",
            (session_id, project_path, ts),
        )
        for phase, content in artifacts.items():
            conn.execute(
                "INSERT INTO session_artifacts (session_id, phase, content) VALUES (?, ?, ?)",
                (session_id, phase, content),
            )
        conn.commit()

    yield db_path, insert_session
    conn.close()


@pytest.fixture
def sample_artifacts() -> dict[str, str]:
    """Standard set of session artifacts for all 4 phases."""
    return {
        "interview": "We discussed the main problem: building a task manager.",
        "seed": "goal: Build a CLI task manager.\nconstraints:\n  - Python 3.12+",
        "run": "Step 1: Created models.\nStep 2: Built CLI interface.\nStep 3: Added tests.",
        "evaluate": "All acceptance criteria pass. Code coverage 92%.",
    }


def _add_memory(
    session: Session,
    session_id: str = "sess-001",
    project_path: str = "/proj/default",
    mem_type: MemoryType = MemoryType.RUN,
    content: str = "test content",
    embedding: list[float] | None = None,
    metadata: dict | None = None,
) -> Memory:
    """Helper to insert a Memory record directly."""
    mem = Memory(
        session_id=session_id,
        project_path=project_path,
        type=mem_type,
        content=content,
    )
    if embedding:
        mem.embedding_vector = embedding
    if metadata:
        mem.meta = metadata
    session.add(mem)
    session.flush()
    return mem


# ──────────────────────────────────────────────────────────────────
# Store operations
# ──────────────────────────────────────────────────────────────────


class TestStoreFromMockedOuroborosDB:
    """Store operations using a mocked Ouroboros DB as source."""

    def test_store_reads_from_ouroboros_db(
        self, db_session: Session, mock_ouroboros_db, sample_artifacts
    ):
        """handle_store_session reads artifacts from a mocked Ouroboros DB."""
        db_path, insert = mock_ouroboros_db
        insert("ouro-sess-1", "/proj/test", sample_artifacts)

        with patch("ouroboros_memory.tools.store_session.read_latest_session") as mock_read:
            from ouroboros_memory.ouroboros_reader import SessionArtifact, SessionInfo

            info = SessionInfo(
                session_id="ouro-sess-1",
                project_path="/proj/test",
                is_complete=True,
            )
            for phase, content in sample_artifacts.items():
                info.artifacts[phase] = SessionArtifact(
                    session_id="ouro-sess-1", phase=phase, content=content
                )
            mock_read.return_value = info

            result = handle_store_session(
                db_session,
                project_path="/proj/test",
                skip_embedding=True,
            )
            db_session.commit()

        assert result["success"] is True
        assert result["total_chunks"] > 0
        assert len(result["phases_stored"]) == 4

        # Verify memories are persisted
        memories = db_session.query(Memory).all()
        assert len(memories) > 0
        types = {m.type for m in memories}
        assert MemoryType.INTERVIEW in types
        assert MemoryType.SEED in types
        assert MemoryType.RUN in types
        assert MemoryType.EVALUATE in types

    def test_store_with_direct_artifacts_bypasses_ouroboros_db(
        self, db_session: Session, sample_artifacts
    ):
        """Direct artifact input does not query the Ouroboros DB."""
        with patch("ouroboros_memory.tools.store_session.read_latest_session") as mock_read:
            result = handle_store_session(
                db_session,
                project_path="/proj/test",
                session_id="direct-sess",
                artifacts=sample_artifacts,
                skip_embedding=True,
            )
            db_session.commit()

            mock_read.assert_not_called()

        assert result["success"] is True
        assert result["session_id"] == "direct-sess"
        assert result["total_chunks"] > 0

    def test_store_multiple_sessions_from_ouroboros(self, db_session: Session, sample_artifacts):
        """Multiple sessions can be stored independently."""
        for i in range(3):
            handle_store_session(
                db_session,
                project_path="/proj/multi",
                session_id=f"sess-{i}",
                artifacts=sample_artifacts,
                skip_embedding=True,
            )
        db_session.commit()

        session_ids = set(row[0] for row in db_session.query(Memory.session_id).distinct().all())
        assert session_ids == {"sess-0", "sess-1", "sess-2"}

    def test_store_partial_phases(self, db_session: Session):
        """Storing a subset of phases only creates memories for those phases."""
        result = handle_store_session(
            db_session,
            project_path="/proj/partial",
            session_id="partial-sess",
            artifacts={
                "interview": "Only the interview phase is available.",
                "run": "And the run phase output.",
            },
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert "interview" in result["phases_stored"]
        assert "run" in result["phases_stored"]
        assert "seed" not in result["phases_stored"]
        assert "evaluate" not in result["phases_stored"]

        types = {
            m.type
            for m in db_session.query(Memory).filter(Memory.session_id == "partial-sess").all()
        }
        assert types == {MemoryType.INTERVIEW, MemoryType.RUN}

    def test_store_preserves_project_path(self, db_session: Session, sample_artifacts):
        """project_path is stored correctly on each Memory record."""
        handle_store_session(
            db_session,
            project_path="/home/user/my-project",
            session_id="proj-path-sess",
            artifacts={"seed": "Some seed content for storage testing."},
            skip_embedding=True,
        )
        db_session.commit()

        memories = db_session.query(Memory).filter(Memory.session_id == "proj-path-sess").all()
        assert all(m.project_path == "/home/user/my-project" for m in memories)


# ──────────────────────────────────────────────────────────────────
# Retrieve operations
# ──────────────────────────────────────────────────────────────────


class TestRetrieveOperations:
    """Retrieve (read) operations against the memory store."""

    def test_retrieve_by_session_id(self, db_session: Session):
        """Retrieve all memories for a specific session."""
        for phase in MemoryType:
            _add_memory(
                db_session,
                session_id="ret-sess-1",
                mem_type=phase,
                content=f"Content for {phase.value}",
            )
        _add_memory(db_session, session_id="other-sess", content="Noise")
        db_session.flush()

        results = db_session.query(Memory).filter(Memory.session_id == "ret-sess-1").all()
        assert len(results) == 5
        assert all(r.session_id == "ret-sess-1" for r in results)

    def test_retrieve_by_project_path(self, db_session: Session):
        """Retrieve memories scoped to a specific project."""
        _add_memory(db_session, project_path="/proj/alpha", content="Alpha")
        _add_memory(db_session, project_path="/proj/beta", content="Beta")
        _add_memory(db_session, project_path="/proj/alpha", content="Alpha2")

        results = db_session.query(Memory).filter(Memory.project_path == "/proj/alpha").all()
        assert len(results) == 2
        assert all(r.project_path == "/proj/alpha" for r in results)

    def test_retrieve_by_type(self, db_session: Session):
        """Retrieve memories filtered by MemoryType."""
        _add_memory(db_session, mem_type=MemoryType.INTERVIEW, content="Interview data")
        _add_memory(db_session, mem_type=MemoryType.SEED, content="Seed data")
        _add_memory(db_session, mem_type=MemoryType.INTERVIEW, content="Another interview")

        results = db_session.query(Memory).filter(Memory.type == MemoryType.INTERVIEW).all()
        assert len(results) == 2
        assert all(r.type == MemoryType.INTERVIEW for r in results)

    def test_retrieve_by_project_and_type(self, db_session: Session):
        """Compound filter: project_path + type."""
        _add_memory(
            db_session,
            project_path="/proj/a",
            mem_type=MemoryType.SEED,
            content="A seed",
        )
        _add_memory(
            db_session,
            project_path="/proj/a",
            mem_type=MemoryType.RUN,
            content="A run",
        )
        _add_memory(
            db_session,
            project_path="/proj/b",
            mem_type=MemoryType.SEED,
            content="B seed",
        )

        results = (
            db_session.query(Memory)
            .filter(
                Memory.project_path == "/proj/a",
                Memory.type == MemoryType.SEED,
            )
            .all()
        )
        assert len(results) == 1
        assert results[0].content == "A seed"

    def test_retrieve_returns_metadata_and_embedding(self, db_session: Session):
        """Retrieved memory has correct metadata and embedding round-trip."""
        mem = _add_memory(
            db_session,
            content="Content with extras",
            embedding=[0.1] * EMBEDDING_DIM,
            metadata={"phase": "run", "chunk_index": 0, "total_chunks": 2},
        )

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.meta["phase"] == "run"
        assert loaded.meta["chunk_index"] == 0
        assert loaded.embedding_vector is not None
        assert len(loaded.embedding_vector) == EMBEDDING_DIM
        assert loaded.embedding_vector[0] == pytest.approx(0.1)

    def test_retrieve_empty_db_returns_no_results(self, db_session: Session):
        """Querying an empty DB returns an empty list, not an error."""
        results = db_session.query(Memory).all()
        assert results == []

    def test_retrieve_nonexistent_session_returns_empty(self, db_session: Session):
        """Querying for a session that doesn't exist returns empty."""
        _add_memory(db_session, session_id="exists")

        results = db_session.query(Memory).filter(Memory.session_id == "does-not-exist").all()
        assert results == []

    def test_retrieve_preserves_created_at(self, db_session: Session):
        """created_at timestamp is set and preserved on retrieval."""
        mem = _add_memory(db_session, content="Timestamp test")

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.created_at is not None
        # Should be a recent timestamp
        delta = datetime.now(timezone.utc) - loaded.created_at.replace(tzinfo=timezone.utc)
        assert delta.total_seconds() < 60


# ──────────────────────────────────────────────────────────────────
# Search operations
# ──────────────────────────────────────────────────────────────────


class TestSearchOperations:
    """Search operations (keyword fallback) against the memory store."""

    def _seed_search_data(self, db_session: Session) -> None:
        """Seed the DB with searchable content across projects and types."""
        data = [
            ("sess-1", "/proj/api", MemoryType.INTERVIEW, "REST API design discussion"),
            ("sess-1", "/proj/api", MemoryType.SEED, "Build a RESTful API with Flask"),
            ("sess-1", "/proj/api", MemoryType.RUN, "Created Flask routes for tasks"),
            ("sess-1", "/proj/api", MemoryType.EVALUATE, "All REST endpoints pass"),
            ("sess-2", "/proj/cli", MemoryType.INTERVIEW, "CLI tool requirements"),
            ("sess-2", "/proj/cli", MemoryType.SEED, "Build a CLI with Click"),
            ("sess-2", "/proj/cli", MemoryType.RUN, "Implemented click commands"),
            ("sess-2", "/proj/cli", MemoryType.EVALUATE, "CLI tests all passing"),
            ("sess-3", "/proj/api", MemoryType.INSIGHT, "Flask error handling friction"),
        ]
        for sid, proj, mtype, content in data:
            _add_memory(
                db_session, session_id=sid, project_path=proj, mem_type=mtype, content=content
            )

    def test_keyword_search_finds_matching_content(self, db_session: Session):
        """Keyword search returns memories matching the query terms."""
        self._seed_search_data(db_session)

        results = _fallback_keyword_search(db_session, "Flask")
        assert len(results) > 0
        assert all("Flask" in r["content"] for r in results)

    def test_keyword_search_with_project_filter(self, db_session: Session):
        """Keyword search can be scoped to a specific project."""
        self._seed_search_data(db_session)

        results = _fallback_keyword_search(db_session, "CLI", project_path="/proj/cli")
        assert len(results) > 0
        assert all(r["project_path"] == "/proj/cli" for r in results)

    def test_keyword_search_with_type_filter(self, db_session: Session):
        """Keyword search can filter by memory type."""
        self._seed_search_data(db_session)

        results = _fallback_keyword_search(db_session, "pass", session_type="evaluate")
        assert len(results) > 0
        assert all(r["type"] == "evaluate" for r in results)

    def test_keyword_search_with_project_and_type_filter(self, db_session: Session):
        """Combined project + type filter narrows results correctly."""
        self._seed_search_data(db_session)

        results = _fallback_keyword_search(
            db_session, "API", project_path="/proj/api", session_type="interview"
        )
        assert len(results) >= 1
        assert all(r["project_path"] == "/proj/api" and r["type"] == "interview" for r in results)

    def test_keyword_search_no_results(self, db_session: Session):
        """Search with no matching content returns empty list."""
        self._seed_search_data(db_session)

        results = _fallback_keyword_search(db_session, "zzz_nonexistent_term_zzz")
        assert results == []

    def test_keyword_search_respects_limit(self, db_session: Session):
        """Search result count is bounded by the limit parameter."""
        for i in range(20):
            _add_memory(db_session, session_id=f"s-{i}", content=f"task item {i}")

        results = _fallback_keyword_search(db_session, "task", limit=5)
        assert len(results) <= 5

    def test_keyword_search_result_format(self, db_session: Session):
        """Each search result has the expected keys."""
        _add_memory(
            db_session,
            session_id="fmt-sess",
            project_path="/proj/fmt",
            mem_type=MemoryType.SEED,
            content="Format test content",
            metadata={"phase": "seed"},
        )

        results = _fallback_keyword_search(db_session, "Format")
        assert len(results) == 1
        r = results[0]
        assert "memory_id" in r
        assert "session_id" in r
        assert "project_path" in r
        assert "type" in r
        assert "content" in r
        assert "metadata" in r
        assert "created_at" in r
        assert "score" in r
        assert "search_method" in r
        assert r["search_method"] == "keyword"
        assert r["score"] is None  # keyword search has no score

    def test_keyword_search_on_empty_db(self, db_session: Session):
        """Searching an empty DB returns empty list without error."""
        results = _fallback_keyword_search(db_session, "anything")
        assert results == []

    def test_recall_context_with_empty_query(self, db_session: Session):
        """recall_context rejects empty query with helpful message."""
        result = recall_context(db_session, "")
        assert result["success"] is False
        assert "non-empty" in result["message"]

    def test_recall_context_with_invalid_type(self, db_session: Session):
        """recall_context rejects invalid session_type."""
        result = recall_context(db_session, "test query", session_type="invalid_type")
        assert result["success"] is False
        assert "Invalid session_type" in result["message"]
        assert "interview" in result["message"]

    @patch("ouroboros_memory.tools.recall.lazy_store_unstored_sessions", return_value=[])
    @patch("ouroboros_memory.tools.recall.embed_query", return_value=None)
    def test_recall_context_keyword_fallback(self, mock_embed, mock_lazy, db_session: Session):
        """recall_context falls back to keyword search when no API key."""
        _add_memory(db_session, content="Python web framework discussion")

        result = recall_context(db_session, "Python")
        assert result["success"] is True
        assert result["search_method"] == "keyword"
        assert result["total_results"] >= 1


# ──────────────────────────────────────────────────────────────────
# Update (re-store / overwrite) operations
# ──────────────────────────────────────────────────────────────────


class TestUpdateOperations:
    """Update/re-store operations on the memory store."""

    def test_restore_with_skip_existing_is_noop(self, db_session: Session, sample_artifacts):
        """Re-storing with skip_existing=True does not duplicate data."""
        handle_store_session(
            db_session,
            project_path="/proj/update",
            session_id="upd-sess-1",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()
        count_before = db_session.query(Memory).count()

        result = handle_store_session(
            db_session,
            project_path="/proj/update",
            session_id="upd-sess-1",
            artifacts=sample_artifacts,
            skip_embedding=True,
            skip_existing=True,
        )
        db_session.commit()

        assert result["total_chunks"] == 0
        assert len(result["phases_skipped"]) == 4
        count_after = db_session.query(Memory).count()
        assert count_after == count_before

    def test_force_restore_creates_additional_records(self, db_session: Session, sample_artifacts):
        """Re-storing with skip_existing=False creates additional chunks."""
        handle_store_session(
            db_session,
            project_path="/proj/update",
            session_id="upd-sess-2",
            artifacts=sample_artifacts,
            skip_embedding=True,
        )
        db_session.commit()
        count_before = db_session.query(Memory).count()

        result = handle_store_session(
            db_session,
            project_path="/proj/update",
            session_id="upd-sess-2",
            artifacts=sample_artifacts,
            skip_embedding=True,
            skip_existing=False,
        )
        db_session.commit()

        assert result["success"] is True
        assert result["total_chunks"] > 0
        count_after = db_session.query(Memory).count()
        assert count_after > count_before

    def test_update_metadata_on_memory(self, db_session: Session):
        """Metadata can be updated on an existing memory record."""
        mem = _add_memory(
            db_session,
            content="Mutable metadata test",
            metadata={"version": 1},
        )
        mem_id = mem.id

        # Update metadata
        loaded = db_session.query(Memory).filter(Memory.id == mem_id).one()
        loaded.meta = {"version": 2, "updated": True}
        db_session.flush()

        reloaded = db_session.query(Memory).filter(Memory.id == mem_id).one()
        assert reloaded.meta["version"] == 2
        assert reloaded.meta["updated"] is True

    def test_update_content_on_memory(self, db_session: Session):
        """Content field can be updated on an existing memory."""
        mem = _add_memory(db_session, content="Original content")
        mem_id = mem.id

        loaded = db_session.query(Memory).filter(Memory.id == mem_id).one()
        loaded.content = "Updated content"
        db_session.flush()

        reloaded = db_session.query(Memory).filter(Memory.id == mem_id).one()
        assert reloaded.content == "Updated content"

    def test_partial_restore_adds_missing_phases(self, db_session: Session):
        """Storing a session with new phases adds them alongside existing ones."""
        # Store interview only
        handle_store_session(
            db_session,
            project_path="/proj/partial",
            session_id="partial-upd",
            artifacts={"interview": "Initial interview content here."},
            skip_embedding=True,
        )
        db_session.commit()

        # Now store seed + run (interview should be skipped)
        result = handle_store_session(
            db_session,
            project_path="/proj/partial",
            session_id="partial-upd",
            artifacts={
                "interview": "This should be skipped.",
                "seed": "New seed phase content to add.",
                "run": "New run phase content to add.",
            },
            skip_embedding=True,
            skip_existing=True,
        )
        db_session.commit()

        assert "interview" in result["phases_skipped"]
        assert "seed" in result["phases_stored"]
        assert "run" in result["phases_stored"]

        types = {
            m.type
            for m in db_session.query(Memory).filter(Memory.session_id == "partial-upd").all()
        }
        assert types == {MemoryType.INTERVIEW, MemoryType.SEED, MemoryType.RUN}


# ──────────────────────────────────────────────────────────────────
# Delete operations
# ──────────────────────────────────────────────────────────────────


class TestDeleteOperations:
    """Delete operations on the memory store."""

    def _seed_data(self, db_session: Session) -> None:
        """Seed data across 3 sessions and 2 projects."""
        data = [
            ("sess-A", "/proj/x", MemoryType.INTERVIEW, "A interview"),
            ("sess-A", "/proj/x", MemoryType.SEED, "A seed"),
            ("sess-A", "/proj/x", MemoryType.RUN, "A run"),
            ("sess-B", "/proj/x", MemoryType.EVALUATE, "B evaluate"),
            ("sess-C", "/proj/y", MemoryType.INTERVIEW, "C interview"),
            ("sess-C", "/proj/y", MemoryType.INSIGHT, "C insight"),
        ]
        for sid, proj, mtype, content in data:
            _add_memory(
                db_session, session_id=sid, project_path=proj, mem_type=mtype, content=content
            )

    def test_delete_by_session_removes_all_session_memories(self, db_session: Session):
        """Deleting by session removes all memories for that session."""
        self._seed_data(db_session)

        deleted = forget_by_session("sess-A", db_session=db_session)
        db_session.flush()

        assert deleted == 3
        remaining = db_session.query(Memory).all()
        assert len(remaining) == 3
        assert all(m.session_id != "sess-A" for m in remaining)

    def test_delete_by_session_preserves_other_sessions(self, db_session: Session):
        """Deleting one session does not affect others."""
        self._seed_data(db_session)

        forget_by_session("sess-B", db_session=db_session)
        db_session.flush()

        remaining_ids = {m.session_id for m in db_session.query(Memory).all()}
        assert remaining_ids == {"sess-A", "sess-C"}

    def test_delete_nonexistent_session_returns_zero(self, db_session: Session):
        """Deleting a session that doesn't exist returns 0."""
        self._seed_data(db_session)

        deleted = forget_by_session("nonexistent", db_session=db_session)
        assert deleted == 0
        assert db_session.query(Memory).count() == 6

    def test_delete_by_project_removes_all_project_memories(self, db_session: Session):
        """forget_all removes all memories for a given project."""
        self._seed_data(db_session)

        result = forget_all(db_session, "/proj/x")
        db_session.flush()

        assert result["deleted_count"] == 4
        remaining = db_session.query(Memory).all()
        assert len(remaining) == 2
        assert all(m.project_path == "/proj/y" for m in remaining)

    def test_delete_by_project_preserves_other_projects(self, db_session: Session):
        """Deleting one project's data doesn't affect another."""
        self._seed_data(db_session)

        forget_all(db_session, "/proj/y")
        db_session.flush()

        remaining = db_session.query(Memory).all()
        assert len(remaining) == 4
        assert all(m.project_path == "/proj/x" for m in remaining)

    def test_delete_empty_session_id_raises(self):
        """Empty session_id raises ValueError."""
        with pytest.raises(ValueError, match="non-empty"):
            forget_by_session("")

    def test_delete_none_session_id_raises(self):
        """None session_id raises ValueError."""
        with pytest.raises(ValueError, match="non-empty"):
            forget_by_session(None)  # type: ignore[arg-type]

    def test_idempotent_double_delete(self, db_session: Session):
        """Deleting the same session twice is safe (second returns 0)."""
        self._seed_data(db_session)

        first = forget_by_session("sess-A", db_session=db_session)
        db_session.flush()
        second = forget_by_session("sess-A", db_session=db_session)

        assert first == 3
        assert second == 0

    def test_delete_then_reinsert(self, db_session: Session):
        """Session can be deleted and re-stored successfully."""
        self._seed_data(db_session)

        forget_by_session("sess-A", db_session=db_session)
        db_session.flush()

        # Re-insert
        _add_memory(
            db_session,
            session_id="sess-A",
            project_path="/proj/x",
            mem_type=MemoryType.INTERVIEW,
            content="Re-inserted after delete",
        )

        results = db_session.query(Memory).filter(Memory.session_id == "sess-A").all()
        assert len(results) == 1
        assert results[0].content == "Re-inserted after delete"


# ──────────────────────────────────────────────────────────────────
# Edge cases
# ──────────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Edge cases and boundary conditions for the persistence layer."""

    def test_unicode_content_roundtrip(self, db_session: Session):
        """Unicode content (CJK, emoji, etc.) round-trips correctly."""
        unicode_content = "日本語テスト 🎉 Ñoño café résumé 中文测试"
        mem = _add_memory(db_session, content=unicode_content)

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.content == unicode_content

    def test_very_long_content(self, db_session: Session):
        """Very long content is stored and retrieved intact."""
        long_content = "A" * 100_000
        mem = _add_memory(db_session, content=long_content)

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert len(loaded.content) == 100_000
        assert loaded.content == long_content

    def test_special_characters_in_content(self, db_session: Session):
        """SQL special characters in content don't cause issues."""
        special = "O'Reilly's \"book\"; DROP TABLE memory;-- /* comment */"
        mem = _add_memory(db_session, content=special)

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.content == special

    def test_special_characters_in_project_path(self, db_session: Session):
        """Paths with spaces and special chars are handled correctly."""
        path = "/home/user/My Projects/café-app (v2)"
        _add_memory(db_session, project_path=path)

        results = db_session.query(Memory).filter(Memory.project_path == path).all()
        assert len(results) == 1

    def test_empty_metadata_roundtrip(self, db_session: Session):
        """Memory with default (empty) metadata round-trips correctly."""
        mem = _add_memory(db_session, content="No explicit metadata")

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.meta == {}

    def test_complex_nested_metadata(self, db_session: Session):
        """Complex nested metadata structures round-trip via JSON."""
        meta = {
            "chunk_index": 0,
            "total_chunks": 5,
            "tags": ["api", "rest", "flask"],
            "scores": {"relevance": 0.95, "quality": 0.88},
            "nested": {"deep": {"value": True}},
        }
        mem = _add_memory(db_session, content="Complex meta", metadata=meta)

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.meta == meta
        assert loaded.meta["tags"] == ["api", "rest", "flask"]
        assert loaded.meta["scores"]["relevance"] == 0.95
        assert loaded.meta["nested"]["deep"]["value"] is True

    def test_null_embedding_is_valid(self, db_session: Session):
        """Memory with no embedding (None) is a valid state."""
        mem = _add_memory(db_session, content="No embedding yet")

        loaded = db_session.query(Memory).filter(Memory.id == mem.id).one()
        assert loaded.embedding is None
        assert loaded.embedding_vector is None

    def test_concurrent_sessions_same_project(self, db_session: Session):
        """Multiple sessions for the same project coexist without interference."""
        for i in range(10):
            _add_memory(
                db_session,
                session_id=f"concurrent-{i}",
                project_path="/proj/shared",
                content=f"Session {i} content",
            )

        count = db_session.query(Memory).filter(Memory.project_path == "/proj/shared").count()
        assert count == 10

        # Each session can be queried independently
        for i in range(10):
            results = db_session.query(Memory).filter(Memory.session_id == f"concurrent-{i}").all()
            assert len(results) == 1

    def test_uuid_uniqueness(self, db_session: Session):
        """Every Memory gets a unique UUID."""
        ids = set()
        for i in range(50):
            mem = _add_memory(db_session, content=f"Record {i}")
            ids.add(mem.id)
        assert len(ids) == 50

    def test_store_with_empty_artifacts_fails(self, db_session: Session):
        """Storing with an empty artifacts dict returns failure."""
        result = handle_store_session(
            db_session,
            project_path="/proj/empty",
            session_id="empty-art-sess",
            artifacts={},
            skip_embedding=True,
        )
        assert result["success"] is False
        assert result["total_chunks"] == 0

    def test_store_whitespace_only_content_skipped(self, db_session: Session):
        """Whitespace-only artifact content is not stored."""
        result = handle_store_session(
            db_session,
            project_path="/proj/ws",
            session_id="ws-sess",
            artifacts={
                "interview": "   \n\n  \t  ",
                "seed": "Actual content to store here.",
            },
            skip_embedding=True,
        )
        db_session.commit()

        assert result["success"] is True
        assert "interview" not in result["phases_stored"]
        assert "seed" in result["phases_stored"]

    def test_keyword_search_special_characters(self, db_session: Session):
        """Keyword search handles SQL-special characters gracefully."""
        _add_memory(db_session, content="User's O'Reilly book recommendation")

        results = _fallback_keyword_search(db_session, "O'Reilly")
        assert len(results) >= 1

    def test_large_batch_store_and_retrieve(self, db_session: Session):
        """Storing and retrieving a large number of records works correctly."""
        for i in range(100):
            _add_memory(
                db_session,
                session_id=f"batch-{i // 10}",
                project_path=f"/proj/batch-{i % 5}",
                mem_type=list(MemoryType)[i % 5],
                content=f"Batch content item {i}",
            )

        total = db_session.query(Memory).count()
        assert total == 100

        # Filter by project
        proj_count = db_session.query(Memory).filter(Memory.project_path == "/proj/batch-0").count()
        assert proj_count == 20

        # Filter by type
        type_count = db_session.query(Memory).filter(Memory.type == MemoryType.INTERVIEW).count()
        assert type_count == 20


# ──────────────────────────────────────────────────────────────────
# Persistence across engine restarts (file-backed)
# ──────────────────────────────────────────────────────────────────


class TestFilePersistence:
    """Tests that validate data persists across engine restarts."""

    def test_data_survives_engine_restart(self, tmp_path: Path):
        """Data written by one engine is readable by another."""
        db_path = tmp_path / "persist.db"

        # Write with engine 1
        engine1 = create_db_engine(db_path)
        init_db(engine1)
        factory1 = get_session_factory(engine1)
        s1 = factory1()
        s1.add(
            Memory(
                session_id="persist-sess",
                project_path="/proj/persist",
                type=MemoryType.EVALUATE,
                content="Persisted evaluation",
            )
        )
        s1.commit()
        s1.close()
        engine1.dispose()

        # Read with engine 2
        engine2 = create_db_engine(db_path)
        init_db(engine2)
        factory2 = get_session_factory(engine2)
        s2 = factory2()
        results = s2.query(Memory).filter(Memory.session_id == "persist-sess").all()
        assert len(results) == 1
        assert results[0].content == "Persisted evaluation"
        s2.close()
        engine2.dispose()

    def test_store_then_search_across_restart(self, tmp_path: Path):
        """Full pipeline: store via handle_store_session, restart, then search."""
        db_path = tmp_path / "full_cycle.db"

        # Store phase
        engine1 = create_db_engine(db_path)
        init_db(engine1)
        factory1 = get_session_factory(engine1)
        s1 = factory1()
        handle_store_session(
            s1,
            project_path="/proj/cycle",
            session_id="cycle-sess",
            artifacts={
                "interview": "Discussion about Flask REST API patterns.",
                "seed": "Build a REST API using Flask and SQLAlchemy.",
            },
            skip_embedding=True,
        )
        s1.commit()
        s1.close()
        engine1.dispose()

        # Search phase (new engine)
        engine2 = create_db_engine(db_path)
        init_db(engine2)
        factory2 = get_session_factory(engine2)
        s2 = factory2()
        results = _fallback_keyword_search(s2, "Flask", project_path="/proj/cycle")
        assert len(results) >= 1
        assert any("Flask" in r["content"] for r in results)
        s2.close()
        engine2.dispose()

    def test_delete_then_verify_across_restart(self, tmp_path: Path):
        """Delete persists across engine restarts."""
        db_path = tmp_path / "delete_persist.db"

        # Store
        engine1 = create_db_engine(db_path)
        init_db(engine1)
        factory1 = get_session_factory(engine1)
        s1 = factory1()
        s1.add(
            Memory(
                session_id="del-persist",
                project_path="/proj/dp",
                type=MemoryType.RUN,
                content="Will be deleted",
            )
        )
        s1.commit()

        # Delete in same engine
        forget_by_session("del-persist", db_session=s1)
        s1.commit()
        s1.close()
        engine1.dispose()

        # Verify with new engine
        engine2 = create_db_engine(db_path)
        init_db(engine2)
        factory2 = get_session_factory(engine2)
        s2 = factory2()
        count = s2.query(Memory).filter(Memory.session_id == "del-persist").count()
        assert count == 0
        s2.close()
        engine2.dispose()
