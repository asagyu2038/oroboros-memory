"""Filesystem cleanup for ouroboros-memory uninstall.

Handles removal of:
- Vector database (memory.db) and related files
- The ~/.ouroboros-memory/ directory
- Any cached data within the storage directory
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from ouroboros_memory.db import DEFAULT_DB_DIR

logger = logging.getLogger(__name__)


def get_storage_dir() -> Path:
    """Get the ouroboros-memory storage directory.

    Respects the OUROBOROS_MEMORY_DB_DIR environment variable,
    falling back to ~/.ouroboros-memory/.
    """
    return Path(os.environ.get("OUROBOROS_MEMORY_DB_DIR", str(DEFAULT_DB_DIR)))


def purge_memory_storage(storage_dir: Path | None = None) -> dict[str, str | list[str]]:
    """Remove the ouroboros-memory storage directory and all its contents.

    This deletes the vector database (memory.db), any WAL/journal files,
    and cached data from the local filesystem.

    Args:
        storage_dir: Optional path to the storage directory.
                     Defaults to ~/.ouroboros-memory/ (or OUROBOROS_MEMORY_DB_DIR).

    Returns:
        A dict with:
            - status: "purged" | "not_found" | "error"
            - path: The storage directory path
            - removed: List of files/dirs removed (when status is "purged")
            - error: Error message (when status is "error")
    """
    if storage_dir is None:
        storage_dir = get_storage_dir()

    storage_dir = Path(storage_dir)

    if not storage_dir.exists():
        return {
            "status": "not_found",
            "path": str(storage_dir),
            "removed": [],
        }

    # Collect what we're about to remove for reporting
    removed: list[str] = []
    try:
        for item in sorted(storage_dir.rglob("*"), reverse=True):
            removed.append(str(item.relative_to(storage_dir)))

        shutil.rmtree(storage_dir)

        logger.info("Purged ouroboros-memory storage at %s", storage_dir)
        return {
            "status": "purged",
            "path": str(storage_dir),
            "removed": removed,
        }
    except OSError as exc:
        logger.error("Failed to purge storage at %s: %s", storage_dir, exc)
        return {
            "status": "error",
            "path": str(storage_dir),
            "removed": [],
            "error": str(exc),
        }
