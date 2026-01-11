"""Tests for eval storage utilities."""

import pytest

from mle_eval.storage import find_repo_root, write_record


def test_find_repo_root_success(tmp_path, monkeypatch):
    """Test finding repo root when registry directory exists."""
    # Create a mock repo structure
    registry_dir = tmp_path / "registry"
    registry_dir.mkdir()
    (tmp_path / "pyproject.toml").touch()

    # Change to a subdirectory
    subdir = tmp_path / "some" / "nested" / "path"
    subdir.mkdir(parents=True)

    monkeypatch.chdir(subdir)
    result = find_repo_root()

    assert result == tmp_path.resolve()


def test_find_repo_root_failure(tmp_path, monkeypatch):
    """Test that find_repo_root raises error when registry not found."""
    # Create a directory without registry
    some_dir = tmp_path / "some" / "dir"
    some_dir.mkdir(parents=True)

    monkeypatch.chdir(some_dir)

    with pytest.raises(RuntimeError, match="Could not locate repo root"):
        find_repo_root()


def test_write_record(tmp_path, monkeypatch):
    """Test writing an eval record to disk."""
    # Create repo structure
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "registry").mkdir()
    monkeypatch.chdir(repo_root)

    record = {
        "run_id": "test-run-123",
        "feature": "test_feature",
        "candidate_version": "v1",
        "dataset_version": "v1",
        "started_at": "2026-01-11T00:00:00Z",
        "finished_at": "2026-01-11T00:00:01Z",
        "case_count": 5,
        "success_count": 5,
        "passed": True,
        "failures": [],
        "artifacts": {},
    }

    path = write_record(record)

    assert path.exists()
    assert path.name == "test-run-123.json"
    assert path.parent == repo_root / "results" / "eval_runs"

    # Verify JSON content
    import json

    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["run_id"] == "test-run-123"
    assert content["feature"] == "test_feature"
    assert content["passed"] is True
    assert content["failures"] == []


def test_write_record_creates_directory(tmp_path, monkeypatch):
    """Test that write_record creates the output directory if it doesn't exist."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "registry").mkdir()
    monkeypatch.chdir(repo_root)

    record = {"run_id": "test-123", "feature": "test", "candidate_version": "v1"}

    path = write_record(record)

    assert (repo_root / "results" / "eval_runs").exists()
    assert path.exists()
