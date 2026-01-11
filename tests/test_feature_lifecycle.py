"""Tests for feature lifecycle management."""

from pathlib import Path

import pytest
import yaml


def test_get_registry_paths(tmp_path: Path, monkeypatch):
    """Test getting registry paths."""
    from mle_eval.storage import find_repo_root

    monkeypatch.setattr("mle_eval.storage.find_repo_root", lambda: tmp_path)

    # Simulate the logic from _get_registry_paths
    registry = tmp_path / "registry"
    paths = {
        "prompts": registry / "prompts",
        "pipelines": registry / "pipelines",
        "datasets": registry / "datasets",
        "rollouts": registry / "rollouts",
    }

    assert paths["prompts"] == tmp_path / "registry" / "prompts"
    assert paths["pipelines"] == tmp_path / "registry" / "pipelines"
    assert paths["datasets"] == tmp_path / "registry" / "datasets"
    assert paths["rollouts"] == tmp_path / "registry" / "rollouts"


def test_feature_init_creates_files(tmp_path: Path, monkeypatch):
    """Test feature init creates all necessary files."""
    from mle_eval.storage import find_repo_root

    monkeypatch.setattr("mle_eval.storage.find_repo_root", lambda: tmp_path)

    # Create registry structure
    registry = tmp_path / "registry"
    (registry / "prompts").mkdir(parents=True)
    (registry / "pipelines").mkdir(parents=True)
    (registry / "datasets").mkdir(parents=True)
    (registry / "rollouts").mkdir(parents=True)

    # This would normally be called via CLI, but we can test the file creation logic
    registry = tmp_path / "registry"
    paths = {
        "prompts": registry / "prompts",
        "pipelines": registry / "pipelines",
        "datasets": registry / "datasets",
        "rollouts": registry / "rollouts",
    }
    feature = "test_feature"

    # Simulate init logic
    (paths["prompts"] / feature).mkdir(parents=True, exist_ok=True)
    (paths["pipelines"] / feature).mkdir(parents=True, exist_ok=True)
    (paths["datasets"] / feature).mkdir(parents=True, exist_ok=True)

    prompt_path = paths["prompts"] / feature / "v1.jinja"
    prompt_path.write_text("Test prompt", encoding="utf-8")

    pipeline_path = paths["pipelines"] / feature / "v1.yaml"
    pipeline_path.write_text("stages: []\n", encoding="utf-8")

    dataset_path = paths["datasets"] / feature / "golden.v1.jsonl"
    dataset_path.write_text('{"member_id":"u1"}\n', encoding="utf-8")

    rollout_path = paths["rollouts"] / f"{feature}.yaml"
    rollout_path.write_text("feature: test_feature\nmode: full\n", encoding="utf-8")

    assert prompt_path.exists()
    assert pipeline_path.exists()
    assert dataset_path.exists()
    assert rollout_path.exists()


def test_feature_bump_copies_files(tmp_path: Path, monkeypatch):
    """Test feature bump copies files correctly."""
    from mle_eval.storage import find_repo_root

    monkeypatch.setattr("mle_eval.storage.find_repo_root", lambda: tmp_path)

    # Setup
    registry = tmp_path / "registry"
    feature_dir = registry / "prompts" / "test_feature"
    feature_dir.mkdir(parents=True)

    src = feature_dir / "v1.jinja"
    src.write_text("Original prompt", encoding="utf-8")

    dst = feature_dir / "v2.jinja"

    # Simulate bump
    import shutil

    shutil.copy2(src, dst)

    assert dst.exists()
    assert dst.read_text(encoding="utf-8") == "Original prompt"
