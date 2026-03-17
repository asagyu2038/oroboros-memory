"""Shared test fixtures for ouroboros-memory.

Provides reusable mock fixtures for:
- Voyage AI embedding client (mock responses, errors, rate limiting)
- Ouroboros memory DB (in-memory SQLAlchemy sessions, engine, factories)
- Ouroboros source DB reader (mock session data, connection handling)
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Generator
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ouroboros_memory.db import (
    EMBEDDING_DIM,
    create_db_engine,
    get_session_factory,
    init_db,
)
from ouroboros_memory.models import Base, Memory, MemoryType

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MOCK_EMBEDDING_DIM = EMBEDDING_DIM  # 1024


def make_embedding(dim: int = MOCK_EMBEDDING_DIM, seed: float = 0.1) -> list[float]:
    """Generate a deterministic mock embedding vector.

    Args:
        dim: Vector dimensionality (default: 1024 to match voyage-4).
        seed: Base value to fill the vector with. Useful for creating
              distinguishable vectors in tests.

    Returns:
        A list of floats of length ``dim``.
    """
    return [seed + i * 0.0001 for i in range(dim)]


def make_embeddings(
    n: int,
    dim: int = MOCK_EMBEDDING_DIM,
    seed: float = 0.1,
) -> list[list[float]]:
    """Generate ``n`` distinguishable mock embedding vectors.

    Each vector uses a slightly different seed so vectors are not identical,
    which matters when testing similarity ranking.
    """
    return [make_embedding(dim, seed=seed + j * 0.01) for j in range(n)]


# ---------------------------------------------------------------------------
# Voyage AI Embedding Client Fixtures
# ---------------------------------------------------------------------------


class MockVoyageEmbedResult:
    """Mimics the voyageai.EmbedResponse returned by client.embed()."""

    def __init__(self, embeddings: list[list[float]]) -> None:
        self.embeddings = embeddings
        self.total_tokens = sum(100 for _ in embeddings)  # fake token count


class MockVoyageClient:
    """Configurable mock for voyageai.Client.

    Supports:
    - Normal embedding responses
    - Raising exceptions (API errors, rate limits)
    - Tracking call history for assertions

    Usage in tests::

        client = MockVoyageClient()
        client.embed(["hello"], model="voyage-4", input_type="document")
        assert client.call_count == 1
    """

    def __init__(
        self,
        dim: int = MOCK_EMBEDDING_DIM,
        error: Exception | None = None,
        error_after: int | None = None,
    ) -> None:
        """
        Args:
            dim: Dimensionality of returned embedding vectors.
            error: If set, ``embed()`` always raises this exception.
            error_after: If set, ``embed()`` raises ``error`` (or RuntimeError)
                         after this many successful calls. Useful for simulating
                         rate limiting mid-batch.
        """
        self.dim = dim
        self._error = error
        self._error_after = error_after
        self.call_count = 0
        self.call_history: list[dict[str, Any]] = []

    def embed(
        self,
        texts: list[str],
        *,
        model: str = "voyage-4",
        input_type: str = "document",
    ) -> MockVoyageEmbedResult:
        """Return mock embeddings or raise a configured error."""
        self.call_count += 1
        self.call_history.append(
            {
                "texts": texts,
                "model": model,
                "input_type": input_type,
            }
        )

        # Immediate error mode
        if self._error is not None and self._error_after is None:
            raise self._error

        # Error-after-N mode (rate limiting simulation)
        if self._error_after is not None and self.call_count > self._error_after:
            raise self._error or RuntimeError("Rate limit exceeded — too many requests")

        embeddings = make_embeddings(len(texts), dim=self.dim)
        return MockVoyageEmbedResult(embeddings)


@pytest.fixture()
def mock_voyage_client() -> MockVoyageClient:
    """A default MockVoyageClient that returns successful embeddings."""
    return MockVoyageClient()


@pytest.fixture()
def mock_voyage_client_error() -> MockVoyageClient:
    """A MockVoyageClient that always raises a RuntimeError."""
    return MockVoyageClient(error=RuntimeError("Voyage API internal error"))


@pytest.fixture()
def mock_voyage_client_rate_limited() -> MockVoyageClient:
    """A MockVoyageClient that raises after the first successful call.

    Simulates rate limiting during batch embedding: the first batch
    succeeds, the second triggers a rate limit error.
    """
    return MockVoyageClient(
        error=RuntimeError("429 Too Many Requests — rate limit exceeded"),
        error_after=1,
    )


@pytest.fixture()
def patch_voyage_client(mock_voyage_client: MockVoyageClient):
    """Patch ``get_voyage_client`` to return the mock client.

    Also sets a fake VOYAGE_API_KEY so ApiKeyMissing is not raised.
    Yields the MockVoyageClient so tests can inspect call history.
    """
    with (
        patch(
            "ouroboros_memory.embedder.get_voyage_client",
            return_value=mock_voyage_client,
        ),
        patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key-fake"}),
    ):
        yield mock_voyage_client


@pytest.fixture()
def patch_voyage_client_error(mock_voyage_client_error: MockVoyageClient):
    """Patch ``get_voyage_client`` with an error-raising client."""
    with (
        patch(
            "ouroboros_memory.embedder.get_voyage_client",
            return_value=mock_voyage_client_error,
        ),
        patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key-fake"}),
    ):
        yield mock_voyage_client_error


@pytest.fixture()
def patch_voyage_client_rate_limited(
    mock_voyage_client_rate_limited: MockVoyageClient,
):
    """Patch ``get_voyage_client`` with a rate-limited client."""
    with (
        patch(
            "ouroboros_memory.embedder.get_voyage_client",
            return_value=mock_voyage_client_rate_limited,
        ),
        patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key-fake"}),
    ):
        yield mock_voyage_client_rate_limited


@pytest.fixture()
def no_voyage_api_key():
    """Ensure VOYAGE_API_KEY is not set during the test."""
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VOYAGE_API_KEY", None)
        yield


# ---------------------------------------------------------------------------
# Ouroboros Memory DB Fixtures (in-memory SQLite)
# ---------------------------------------------------------------------------


@pytest.fixture()
def memory_engine() -> Generator[Engine, None, None]:
    """Create an in-memory SQLAlchemy engine with the memory schema.

    The engine has all tables created (via ``Base.metadata.create_all``).
    sqlite-vec virtual table creation is skipped (not available in-memory
    during CI without the extension), but the core memory table is present.
    """
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def memory_session_factory(memory_engine: Engine) -> sessionmaker[Session]:
    """Session factory bound to the in-memory engine."""
    return sessionmaker(bind=memory_engine, expire_on_commit=False)


@pytest.fixture()
def memory_session(
    memory_session_factory: sessionmaker[Session],
) -> Generator[Session, None, None]:
    """A ready-to-use SQLAlchemy session for memory DB tests.

    Automatically rolled back after each test for isolation.
    """
    session = memory_session_factory()
    yield session
    session.rollback()
    session.close()


@pytest.fixture()
def file_db(tmp_path: Path) -> Generator[tuple[Engine, Session], None, None]:
    """Create a file-backed SQLite memory database with full init.

    Uses ``create_db_engine`` and ``init_db`` from the real db module,
    including sqlite-vec loading (if available). This mirrors production
    conditions more closely than the in-memory fixtures.

    Yields:
        A tuple of (engine, session).
    """
    db_path = tmp_path / "test_memory.db"
    engine = create_db_engine(db_path)
    init_db(engine)
    factory = get_session_factory(engine)
    session = factory()
    yield engine, session
    session.close()
    engine.dispose()


@pytest.fixture()
def seeded_memory_session(
    memory_session: Session,
) -> Session:
    """A memory session pre-populated with sample data across projects and types.

    Inserts 8 memory rows:
    - Project /proj/alpha: interview, seed, run, evaluate (session "alpha-001")
    - Project /proj/beta: interview, seed (session "beta-001")
    - Project /proj/alpha: insight (session "alpha-002")
    - Project /proj/alpha: run (session "alpha-001", second chunk)

    Useful for testing queries, filters, list_sessions, status, and forget.
    """
    _now_meta = json.dumps({"chunk_index": 0, "total_chunks": 1})  # noqa: F841
    sample_data = [
        ("alpha-001", "/proj/alpha", MemoryType.INTERVIEW, "Alpha interview content", 0.1),
        ("alpha-001", "/proj/alpha", MemoryType.SEED, "Alpha seed spec", 0.2),
        ("alpha-001", "/proj/alpha", MemoryType.RUN, "Alpha run output chunk 1", 0.3),
        ("alpha-001", "/proj/alpha", MemoryType.EVALUATE, "Alpha evaluation results", 0.4),
        ("beta-001", "/proj/beta", MemoryType.INTERVIEW, "Beta interview content", 0.5),
        ("beta-001", "/proj/beta", MemoryType.SEED, "Beta seed spec", 0.6),
        ("alpha-002", "/proj/alpha", MemoryType.INSIGHT, "Alpha friction pattern", 0.7),
        ("alpha-001", "/proj/alpha", MemoryType.RUN, "Alpha run output chunk 2", 0.35),
    ]
    for sid, proj, mtype, content, vec_seed in sample_data:
        mem = Memory(
            session_id=sid,
            project_path=proj,
            type=mtype,
            content=content,
        )
        mem.embedding_vector = make_embedding(seed=vec_seed)
        mem.meta = {"chunk_index": 0, "total_chunks": 1}
        memory_session.add(mem)

    memory_session.flush()
    return memory_session


# ---------------------------------------------------------------------------
# Ouroboros Source DB Fixtures (mock read-only access)
# ---------------------------------------------------------------------------


@pytest.fixture()
def ouroboros_db(tmp_path: Path) -> Generator[Path, None, None]:
    """Create a mock Ouroboros source database with normalized schema.

    Creates tables ``sessions`` and ``session_artifacts`` matching the
    normalized pattern that ``ouroboros_reader.py`` expects.

    Yields:
        Path to the SQLite database file.
    """
    db_path = tmp_path / "ouroboros.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT NOT NULL,
            status TEXT DEFAULT 'completed',
            created_at TEXT NOT NULL,
            updated_at TEXT
        );

        CREATE TABLE session_artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        );
    """)

    # Insert a complete session
    conn.execute(
        "INSERT INTO sessions (id, project_path, status, created_at) VALUES (?, ?, ?, ?)",
        ("ooo-sess-001", "/proj/alpha", "completed", "2025-01-15T10:00:00Z"),
    )
    for phase, content in [
        ("interview", "Interview: discovered user wants fast search"),
        ("seed", "seed:\n  name: fast-search\n  description: Implement fast search"),
        ("run", "Building fast-search module...\n✓ All 12 tests passed"),
        ("evaluate", "Score: 9/10\nAll acceptance criteria met."),
    ]:
        conn.execute(
            "INSERT INTO session_artifacts (session_id, phase, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("ooo-sess-001", phase, content, "2025-01-15T10:00:00Z"),
        )

    # Insert an incomplete session (missing evaluate)
    conn.execute(
        "INSERT INTO sessions (id, project_path, status, created_at) VALUES (?, ?, ?, ?)",
        ("ooo-sess-002", "/proj/alpha", "running", "2025-01-15T11:00:00Z"),
    )
    for phase, content in [
        ("interview", "Interview: user wants caching"),
        ("seed", "seed:\n  name: cache-layer\n  description: Add caching"),
        ("run", "Building cache-layer...\nIn progress"),
    ]:
        conn.execute(
            "INSERT INTO session_artifacts (session_id, phase, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("ooo-sess-002", phase, content, "2025-01-15T11:00:00Z"),
        )

    # Insert a session for a different project
    conn.execute(
        "INSERT INTO sessions (id, project_path, status, created_at) VALUES (?, ?, ?, ?)",
        ("ooo-sess-003", "/proj/beta", "completed", "2025-01-15T12:00:00Z"),
    )
    for phase, content in [
        ("interview", "Beta interview content"),
        ("seed", "Beta seed content"),
        ("run", "Beta run output"),
        ("evaluate", "Beta eval: 8/10"),
    ]:
        conn.execute(
            "INSERT INTO session_artifacts (session_id, phase, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("ooo-sess-003", phase, content, "2025-01-15T12:00:00Z"),
        )

    conn.commit()
    conn.close()
    yield db_path


@pytest.fixture()
def ouroboros_db_denormalized(tmp_path: Path) -> Generator[Path, None, None]:
    """Create a mock Ouroboros DB with denormalized (single-table) schema.

    All phase content is stored as columns on the sessions table.
    """
    db_path = tmp_path / "ouroboros_denorm.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT NOT NULL,
            interview TEXT,
            seed TEXT,
            run TEXT,
            evaluate TEXT,
            created_at TEXT NOT NULL
        );
    """)
    conn.execute(
        "INSERT INTO sessions (id, project_path, interview, seed, run, evaluate, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "denorm-001",
            "/proj/gamma",
            "Denormalized interview",
            "Denormalized seed",
            "Denormalized run output",
            "Denormalized eval: 7/10",
            "2025-02-01T09:00:00Z",
        ),
    )
    conn.commit()
    conn.close()
    yield db_path


@pytest.fixture()
def ouroboros_db_empty(tmp_path: Path) -> Generator[Path, None, None]:
    """Create a mock Ouroboros DB with schema but no data."""
    db_path = tmp_path / "ouroboros_empty.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT NOT NULL,
            status TEXT DEFAULT 'completed',
            created_at TEXT NOT NULL
        );

        CREATE TABLE session_artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()
    yield db_path


@pytest.fixture()
def mock_ouroboros_db_path(ouroboros_db: Path):
    """Patch find_ouroboros_db to return the mock Ouroboros DB path.

    Also sets OUROBOROS_DB_PATH env var as a fallback.
    """
    with (
        patch(
            "ouroboros_memory.ouroboros_reader.find_ouroboros_db",
            return_value=ouroboros_db,
        ),
        patch.dict(os.environ, {"OUROBOROS_DB_PATH": str(ouroboros_db)}),
    ):
        yield ouroboros_db


# ---------------------------------------------------------------------------
# Combined convenience fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def full_test_env(
    memory_session: Session,
    patch_voyage_client: MockVoyageClient,
    ouroboros_db: Path,
) -> dict[str, Any]:
    """Full test environment with all mocks wired up.

    Returns a dict with:
        - ``db_session``: SQLAlchemy session for memory DB
        - ``voyage_client``: MockVoyageClient (patched)
        - ``ouroboros_db_path``: Path to mock Ouroboros source DB

    Useful for integration-style tests that exercise the full pipeline.
    """
    return {
        "db_session": memory_session,
        "voyage_client": patch_voyage_client,
        "ouroboros_db_path": ouroboros_db,
    }
