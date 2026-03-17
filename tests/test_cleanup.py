"""Tests for ouroboros-memory cleanup (purge storage on uninstall)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ouroboros_memory.cli import main
from ouroboros_memory.cli.cleanup import get_storage_dir, purge_memory_storage


@pytest.fixture
def storage_dir(tmp_path: Path) -> Path:
    """Create a temporary storage directory with realistic contents."""
    d = tmp_path / ".ouroboros-memory"
    d.mkdir()
    # Simulate the vector database file
    db_file = d / "memory.db"
    db_file.write_bytes(b"\x00" * 4096)  # 4KB fake DB
    # Simulate SQLite WAL file
    wal_file = d / "memory.db-wal"
    wal_file.write_bytes(b"\x00" * 1024)
    # Simulate SQLite SHM file
    shm_file = d / "memory.db-shm"
    shm_file.write_bytes(b"\x00" * 32)
    return d


@pytest.fixture
def settings_path(tmp_path: Path) -> Path:
    return tmp_path / "settings.json"


@pytest.fixture
def project_path(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    return project


class TestPurgeMemoryStorage:
    """Tests for the purge_memory_storage function."""

    def test_purge_removes_directory(self, storage_dir: Path) -> None:
        """Purge should remove the entire storage directory."""
        assert storage_dir.exists()

        result = purge_memory_storage(storage_dir)

        assert result["status"] == "purged"
        assert not storage_dir.exists()
        assert result["path"] == str(storage_dir)

    def test_purge_reports_removed_files(self, storage_dir: Path) -> None:
        """Purge should list all removed files."""
        result = purge_memory_storage(storage_dir)

        assert result["status"] == "purged"
        removed = result["removed"]
        assert len(removed) > 0
        # Should include the db file
        assert "memory.db" in removed

    def test_purge_not_found(self, tmp_path: Path) -> None:
        """Purge should return not_found when directory doesn't exist."""
        nonexistent = tmp_path / "nonexistent"

        result = purge_memory_storage(nonexistent)

        assert result["status"] == "not_found"
        assert result["path"] == str(nonexistent)
        assert result["removed"] == []

    def test_purge_empty_directory(self, tmp_path: Path) -> None:
        """Purge should handle an empty storage directory."""
        empty_dir = tmp_path / ".ouroboros-memory"
        empty_dir.mkdir()

        result = purge_memory_storage(empty_dir)

        assert result["status"] == "purged"
        assert not empty_dir.exists()

    def test_purge_nested_files(self, tmp_path: Path) -> None:
        """Purge should remove nested subdirectories and files."""
        d = tmp_path / ".ouroboros-memory"
        d.mkdir()
        subdir = d / "cache" / "embeddings"
        subdir.mkdir(parents=True)
        (subdir / "cached_vec.bin").write_bytes(b"\x00" * 100)
        (d / "memory.db").write_bytes(b"\x00" * 50)

        result = purge_memory_storage(d)

        assert result["status"] == "purged"
        assert not d.exists()
        removed = result["removed"]
        assert len(removed) >= 2  # At least the two files


class TestGetStorageDir:
    """Tests for get_storage_dir."""

    def test_default_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default storage dir should be ~/.ouroboros-memory/."""
        monkeypatch.delenv("OUROBOROS_MEMORY_DB_DIR", raising=False)
        result = get_storage_dir()
        assert result == Path.home() / ".ouroboros-memory"

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """OUROBOROS_MEMORY_DB_DIR env var should override the default."""
        custom = tmp_path / "custom-memory"
        monkeypatch.setenv("OUROBOROS_MEMORY_DB_DIR", str(custom))
        result = get_storage_dir()
        assert result == custom


class TestUninstallWithPurge:
    """Tests for the CLI uninstall --purge flow."""

    def test_uninstall_purge_removes_storage(
        self,
        settings_path: Path,
        project_path: Path,
        storage_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """uninstall --purge should remove the storage directory."""
        monkeypatch.setenv("OUROBOROS_MEMORY_DB_DIR", str(storage_dir))

        # Install first
        main(
            [
                "install",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
            ]
        )

        assert storage_dir.exists()

        # Uninstall with purge
        ret = main(
            [
                "uninstall",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--purge",
                "--yes",
            ]
        )

        assert ret == 0
        assert not storage_dir.exists()

    def test_uninstall_without_purge_preserves_storage(
        self,
        settings_path: Path,
        project_path: Path,
        storage_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """uninstall without --purge should keep the storage directory."""
        monkeypatch.setenv("OUROBOROS_MEMORY_DB_DIR", str(storage_dir))

        # Install first
        main(
            [
                "install",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
            ]
        )

        # Uninstall without purge
        ret = main(
            [
                "uninstall",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--yes",
            ]
        )

        assert ret == 0
        assert storage_dir.exists()  # Still there

    def test_uninstall_purge_dry_run(
        self,
        settings_path: Path,
        project_path: Path,
        storage_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """uninstall --purge --dry-run should show storage but not delete."""
        monkeypatch.setenv("OUROBOROS_MEMORY_DB_DIR", str(storage_dir))

        # Install first
        main(
            [
                "install",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
            ]
        )

        # Dry run
        ret = main(
            [
                "uninstall",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--purge",
                "--dry-run",
            ]
        )

        assert ret == 0
        assert storage_dir.exists()  # Not deleted
        captured = capsys.readouterr()
        assert "Storage directory" in captured.out
        assert "Dry run" in captured.out

    def test_uninstall_purge_nonexistent_storage(
        self,
        settings_path: Path,
        project_path: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """uninstall --purge should succeed when storage doesn't exist."""
        nonexistent = tmp_path / "no-such-dir"
        monkeypatch.setenv("OUROBOROS_MEMORY_DB_DIR", str(nonexistent))

        # Install first
        main(
            [
                "install",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
            ]
        )

        ret = main(
            [
                "uninstall",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--purge",
                "--yes",
            ]
        )

        assert ret == 0

    def test_remove_alias_supports_purge(
        self,
        settings_path: Path,
        project_path: Path,
        storage_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The 'remove' alias should also support --purge."""
        monkeypatch.setenv("OUROBOROS_MEMORY_DB_DIR", str(storage_dir))

        main(
            [
                "install",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
            ]
        )

        ret = main(
            [
                "remove",
                "--settings-path",
                str(settings_path),
                "--project",
                str(project_path),
                "--purge",
                "--yes",
            ]
        )

        assert ret == 0
        assert not storage_dir.exists()
