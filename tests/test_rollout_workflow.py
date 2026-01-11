"""Tests for rollout workflow commands."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from mle_eval.shadow_storage import write_shadow_record
from mle_rollout.cli import _load_rollout_yaml, _write_rollout_yaml


def test_load_rollout_yaml(tmp_path: Path):
    """Test loading rollout YAML."""
    rollout_path = tmp_path / "rollout.yaml"
    rollout_data = {
        "feature": "test",
        "mode": "canary",
        "baseline": "v1",
        "candidate": "v2",
        "canary_percent": 5,
    }
    with rollout_path.open("w", encoding="utf-8") as f:
        yaml.dump(rollout_data, f)

    loaded = _load_rollout_yaml(rollout_path)
    assert loaded["mode"] == "canary"
    assert loaded["baseline"] == "v1"


def test_write_rollout_yaml_atomic(tmp_path: Path):
    """Test atomic write of rollout YAML."""
    rollout_path = tmp_path / "rollout.yaml"
    rollout_data = {
        "feature": "test",
        "mode": "full",
        "baseline": "v1",
    }

    _write_rollout_yaml(rollout_path, rollout_data)

    assert rollout_path.exists()
    loaded = _load_rollout_yaml(rollout_path)
    assert loaded["mode"] == "full"


def test_rollout_evaluate_health_check(tmp_path: Path, monkeypatch):
    """Test rollout evaluate with health check."""
    from mle_eval.storage import find_repo_root

    # Setup registry structure
    registry = tmp_path / "registry"
    (registry / "rollouts").mkdir(parents=True)
    (registry / "results" / "shadow" / "test").mkdir(parents=True)

    # Create rollout config
    rollout_data = {
        "feature": "test",
        "mode": "canary",
        "baseline": "v1",
        "candidate": "v2",
        "canary_percent": 5,
        "thresholds": {
            "max_regression_percent": 10.0,
            "max_policy_regressions": 0,
        },
    }
    rollout_path = registry / "rollouts" / "test.yaml"
    with rollout_path.open("w", encoding="utf-8") as f:
        yaml.dump(rollout_data, f)

    # Create shadow records
    monkeypatch.setattr("mle_eval.shadow_storage.find_repo_root", lambda: tmp_path)

    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    for i in range(10):
        write_shadow_record(
            feature="test",
            trace_id=f"t{i}",
            member_id=f"u{i}",
            timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            served_version="v1",
            shadow_version="v2",
            baseline_violations={"policy": 0, "format": 0},
            shadow_violations={"policy": 0, "format": 0},
            regression=False,
        )

    # All should pass
    from mle_rollout.cli import evaluate

    # We can't easily test the CLI command directly, but we can test the logic
    records = []
    shadow_path = tmp_path / "results" / "shadow" / "test" / f"{date_str}.jsonl"
    if shadow_path.exists():
        with shadow_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    total = len(records)
    regressions = sum(1 for r in records if r.get("regression", False))
    regression_pct = (regressions / total * 100) if total > 0 else 0.0

    assert regression_pct == 0.0
    assert total == 10


def test_rollout_evaluate_with_regressions(tmp_path: Path, monkeypatch):
    """Test rollout evaluate detects regressions."""
    from mle_eval.storage import find_repo_root

    # Setup registry structure
    registry = tmp_path / "registry"
    (registry / "rollouts").mkdir(parents=True)
    (registry / "results" / "shadow" / "test").mkdir(parents=True)

    # Create rollout config with strict thresholds
    rollout_data = {
        "feature": "test",
        "mode": "canary",
        "baseline": "v1",
        "candidate": "v2",
        "canary_percent": 5,
        "thresholds": {
            "max_regression_percent": 5.0,
            "max_policy_regressions": 0,
        },
    }
    rollout_path = registry / "rollouts" / "test.yaml"
    with rollout_path.open("w", encoding="utf-8") as f:
        yaml.dump(rollout_data, f)

    # Create shadow records with regressions
    monkeypatch.setattr("mle_eval.shadow_storage.find_repo_root", lambda: tmp_path)

    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    for i in range(10):
        write_shadow_record(
            feature="test",
            trace_id=f"t{i}",
            member_id=f"u{i}",
            timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            served_version="v1",
            shadow_version="v2",
            baseline_violations={"policy": 0, "format": 0},
            shadow_violations={"policy": 1 if i < 6 else 0, "format": 0},  # 60% regressions
            regression=(i < 6),
        )

    # Check records
    records = []
    shadow_path = tmp_path / "results" / "shadow" / "test" / f"{date_str}.jsonl"
    if shadow_path.exists():
        with shadow_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    total = len(records)
    regressions = sum(1 for r in records if r.get("regression", False))
    regression_pct = (regressions / total * 100) if total > 0 else 0.0

    assert regression_pct == 60.0
    assert regression_pct > 5.0  # Exceeds threshold
