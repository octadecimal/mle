"""Tests for promotion guard functionality."""

import json
from pathlib import Path

import pytest

from mle_rollout.promotion import check_eval_passed, require_eval_passed


def test_check_eval_passed_no_records(tmp_path: Path, monkeypatch):
    """Test check_eval_passed when no records exist."""
    eval_runs_dir = tmp_path / "results" / "eval_runs"
    eval_runs_dir.mkdir(parents=True)

    monkeypatch.setattr("mle_rollout.promotion.find_repo_root", lambda: tmp_path)

    assert check_eval_passed("test", "v1") is False


def test_check_eval_passed_found(tmp_path: Path, monkeypatch):
    """Test check_eval_passed when passed record exists."""
    eval_runs_dir = tmp_path / "results" / "eval_runs"
    eval_runs_dir.mkdir(parents=True)

    # Create a passed eval record
    record = {
        "feature": "test",
        "candidate_version": "v1",
        "passed": True,
        "gates": [
            {"name": "policy", "passed": True},
            {"name": "format", "passed": True},
        ],
    }
    (eval_runs_dir / "test-run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    monkeypatch.setattr("mle_rollout.promotion.find_repo_root", lambda: tmp_path)

    assert check_eval_passed("test", "v1") is True


def test_check_eval_passed_failed_gate(tmp_path: Path, monkeypatch):
    """Test check_eval_passed when record exists but gate failed."""
    eval_runs_dir = tmp_path / "results" / "eval_runs"
    eval_runs_dir.mkdir(parents=True)

    # Create a failed eval record
    record = {
        "feature": "test",
        "candidate_version": "v1",
        "passed": False,
        "gates": [
            {"name": "policy", "passed": False},
            {"name": "format", "passed": True},
        ],
    }
    (eval_runs_dir / "test-run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    monkeypatch.setattr("mle_rollout.promotion.find_repo_root", lambda: tmp_path)

    assert check_eval_passed("test", "v1") is False


def test_require_eval_passed_success(tmp_path: Path, monkeypatch):
    """Test require_eval_passed when passed record exists."""
    eval_runs_dir = tmp_path / "results" / "eval_runs"
    eval_runs_dir.mkdir(parents=True)

    record = {
        "feature": "test",
        "candidate_version": "v1",
        "passed": True,
        "gates": [
            {"name": "policy", "passed": True},
            {"name": "format", "passed": True},
        ],
    }
    (eval_runs_dir / "test-run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    monkeypatch.setattr("mle_rollout.promotion.find_repo_root", lambda: tmp_path)

    # Should not raise
    require_eval_passed("test", "v1")


def test_require_eval_passed_failure(tmp_path: Path, monkeypatch):
    """Test require_eval_passed when no passed record exists."""
    eval_runs_dir = tmp_path / "results" / "eval_runs"
    eval_runs_dir.mkdir(parents=True)

    monkeypatch.setattr("mle_rollout.promotion.find_repo_root", lambda: tmp_path)

    with pytest.raises(RuntimeError, match="No passed eval run found"):
        require_eval_passed("test", "v1")
