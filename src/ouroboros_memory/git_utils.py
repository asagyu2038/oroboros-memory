"""Git repository root detection utility.

Resolves the git repository root for a given path, used as the
project_path filtering scope in ouroboros-memory queries.
"""

from __future__ import annotations

import logging
import subprocess
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)


def detect_git_root(path: str | Path | None = None) -> str | None:
    """Resolve the git repository root for a given path.

    Uses ``git rev-parse --show-toplevel`` to determine the repository
    root directory. The result is returned as a resolved, absolute path
    string suitable for storing in the ``project_path`` column.

    Args:
        path: A file or directory path inside a git repository.
              If *None*, the current working directory is used.

    Returns:
        The absolute path to the git repository root, or *None* if
        the path is not inside a git repository.
    """
    if path is None:
        work_dir = Path.cwd()
    else:
        work_dir = Path(path).resolve()
        # If the path points to a file, use its parent directory
        if work_dir.is_file():
            work_dir = work_dir.parent

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            root = result.stdout.strip()
            # Resolve to a canonical absolute path
            resolved = str(Path(root).resolve())
            logger.debug("Git root for %s: %s", path, resolved)
            return resolved
        else:
            logger.debug(
                "Not a git repository at %s: %s",
                work_dir,
                result.stderr.strip(),
            )
            return None
    except FileNotFoundError:
        logger.warning("git executable not found on PATH")
        return None
    except subprocess.TimeoutExpired:
        logger.warning("git rev-parse timed out for path: %s", work_dir)
        return None
    except OSError as exc:
        logger.warning("OS error detecting git root for %s: %s", work_dir, exc)
        return None


@lru_cache(maxsize=64)
def detect_git_root_cached(path: str) -> str | None:
    """Cached version of :func:`detect_git_root`.

    Caches results by the resolved directory path to avoid repeated
    subprocess calls within the same process lifetime. Useful during
    batch operations (e.g., lazy_store processing multiple sessions
    from the same repository).

    Args:
        path: A file or directory path inside a git repository.

    Returns:
        The absolute path to the git repository root, or *None*.
    """
    return detect_git_root(path)
