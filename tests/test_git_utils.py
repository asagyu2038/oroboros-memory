"""Tests for ouroboros_memory.git_utils module."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from ouroboros_memory.git_utils import detect_git_root, detect_git_root_cached


class TestDetectGitRoot:
    """Tests for detect_git_root()."""

    def test_returns_root_for_valid_repo(self, tmp_path: Path) -> None:
        """Should return the git root when inside a repository."""
        # Initialize a git repo in tmp_path
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)

        result = detect_git_root(tmp_path)
        assert result is not None
        assert result == str(tmp_path.resolve())

    def test_returns_root_for_subdirectory(self, tmp_path: Path) -> None:
        """Should resolve git root from a nested subdirectory."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)

        subdir = tmp_path / "a" / "b" / "c"
        subdir.mkdir(parents=True)

        result = detect_git_root(subdir)
        assert result == str(tmp_path.resolve())

    def test_returns_root_for_file_path(self, tmp_path: Path) -> None:
        """Should resolve git root when given a file path (uses parent dir)."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)

        file_path = tmp_path / "some_file.txt"
        file_path.write_text("hello")

        result = detect_git_root(file_path)
        assert result == str(tmp_path.resolve())

    def test_returns_none_outside_repo(self, tmp_path: Path) -> None:
        """Should return None when the path is not inside a git repo."""
        # tmp_path is not a git repo
        result = detect_git_root(tmp_path)
        assert result is None

    def test_uses_cwd_when_path_is_none(self) -> None:
        """Should use the current working directory when path is None."""
        # We're running from a git repo (the project itself)
        result = detect_git_root(None)
        # The test suite is run from the project root which is a git repo
        # so this should return something (or None if not in a repo)
        # We just verify it doesn't raise
        assert result is None or isinstance(result, str)

    def test_returns_none_when_git_not_found(self, tmp_path: Path) -> None:
        """Should return None gracefully when git is not installed."""
        with patch(
            "ouroboros_memory.git_utils.subprocess.run",
            side_effect=FileNotFoundError("git not found"),
        ):
            result = detect_git_root(tmp_path)
            assert result is None

    def test_returns_none_on_timeout(self, tmp_path: Path) -> None:
        """Should return None gracefully when git times out."""
        with patch(
            "ouroboros_memory.git_utils.subprocess.run",
            side_effect=subprocess.TimeoutExpired("git", 5),
        ):
            result = detect_git_root(tmp_path)
            assert result is None

    def test_returns_none_on_os_error(self, tmp_path: Path) -> None:
        """Should return None gracefully on OS errors."""
        with patch(
            "ouroboros_memory.git_utils.subprocess.run",
            side_effect=OSError("Permission denied"),
        ):
            result = detect_git_root(tmp_path)
            assert result is None

    def test_returns_resolved_absolute_path(self, tmp_path: Path) -> None:
        """Should return a fully resolved, absolute path."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)

        result = detect_git_root(tmp_path)
        assert result is not None
        result_path = Path(result)
        assert result_path.is_absolute()
        # Path should be resolved (no symlinks or ..)
        assert str(result_path) == str(result_path.resolve())


class TestDetectGitRootCached:
    """Tests for detect_git_root_cached()."""

    def setup_method(self) -> None:
        """Clear the LRU cache before each test."""
        detect_git_root_cached.cache_clear()

    def test_caches_results(self, tmp_path: Path) -> None:
        """Should cache results to avoid repeated subprocess calls."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)

        path_str = str(tmp_path)

        with patch(
            "ouroboros_memory.git_utils.subprocess.run",
            wraps=subprocess.run,
        ) as mock_run:
            # First call
            result1 = detect_git_root_cached(path_str)
            # Second call - should be cached
            result2 = detect_git_root_cached(path_str)

            assert result1 == result2
            # subprocess.run should only be called once
            assert mock_run.call_count == 1

    def test_returns_same_as_uncached(self, tmp_path: Path) -> None:
        """Cached version should return identical results."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)

        path_str = str(tmp_path)
        uncached = detect_git_root(path_str)
        cached = detect_git_root_cached(path_str)
        assert uncached == cached
