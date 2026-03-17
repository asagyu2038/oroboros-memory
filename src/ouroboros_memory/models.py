"""Database models for ouroboros-memory.

Single memory table with type field discrimination supporting:
interview, seed, run, evaluate, and insight memory types.
"""

from __future__ import annotations

import enum
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    DateTime,
    Enum,
    Index,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class MemoryType(str, enum.Enum):
    """Discriminator for memory artifact types.

    The four core Ouroboros session phases plus insight:
    - interview: Interview/discovery phase artifacts
    - seed: Seed/specification phase artifacts
    - run: Execution/run phase artifacts
    - evaluate: Evaluation phase artifacts
    - insight: Parsed friction patterns from /insights reports
    """

    INTERVIEW = "interview"
    SEED = "seed"
    RUN = "run"
    EVALUATE = "evaluate"
    INSIGHT = "insight"


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for ouroboros-memory models."""

    pass


class Memory(Base):
    """Single memory table storing all session artifact types.

    Uses a `type` column for discrimination between interview, seed, run,
    evaluate, and insight records. Each row represents a chunk-level
    embedding with its raw content and vector.

    The embedding column stores the vector as a JSON-serialized list of floats.
    At query time, sqlite-vec is used for similarity search over these vectors.
    """

    __tablename__ = "memory"

    # Primary key: UUID v4
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    # Ouroboros session ID reference
    session_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )

    # Git root path identifying the project
    project_path: Mapped[str] = mapped_column(
        String(1024),
        nullable=False,
        index=True,
    )

    # Type discriminator: interview | seed | run | evaluate | insight
    type: Mapped[MemoryType] = mapped_column(
        Enum(MemoryType, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
        index=True,
    )

    # Raw text content of the artifact chunk
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Vector embedding from Voyage AI (voyage-4), stored as JSON array
    # sqlite-vec virtual table references these for similarity search
    embedding: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    # Additional metadata (timestamp, model, session info) as JSON
    metadata_json: Mapped[Optional[str]] = mapped_column(
        "metadata",
        Text,
        nullable=True,
        default="{}",
    )

    # ISO 8601 timestamp
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # Composite indexes for common query patterns
    __table_args__ = (
        # Hybrid search: filter by project + type, then semantic similarity
        Index("ix_memory_project_type", "project_path", "type"),
        # Session lookup: find all chunks for a session
        Index("ix_memory_session_type", "session_id", "type"),
    )

    @property
    def embedding_vector(self) -> list[float] | None:
        """Deserialize the embedding JSON string to a list of floats."""
        if self.embedding is None:
            return None
        return list(json.loads(self.embedding))

    @embedding_vector.setter
    def embedding_vector(self, value: list[float] | None) -> None:
        """Serialize a list of floats to JSON for storage."""
        if value is None:
            self.embedding = None
        else:
            self.embedding = json.dumps(value)

    @property
    def meta(self) -> dict[str, Any]:
        """Deserialize the metadata JSON string to a dict."""
        if not self.metadata_json:
            return {}
        return dict(json.loads(self.metadata_json))

    @meta.setter
    def meta(self, value: dict[str, Any]) -> None:
        """Serialize a dict to JSON for metadata storage."""
        self.metadata_json = json.dumps(value)

    def __repr__(self) -> str:
        return (
            f"<Memory(id={self.id!r}, type={self.type.value!r}, "
            f"session_id={self.session_id!r}, "
            f"project_path={self.project_path!r})>"
        )
