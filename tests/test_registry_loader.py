"""Tests for registry loader functionality."""

from pathlib import Path

import pytest

from mle_registry.loader import (
    FeatureBundle,
    RegistryError,
    RegistryPaths,
    load_pipeline,
    load_policy,
    load_prompt,
)


def test_registry_paths_construction():
    """Test RegistryPaths path construction methods."""
    root = Path("/test/registry")
    paths = RegistryPaths(root=root)

    assert paths.prompt_path("test_feature", "v1") == root / "prompts" / "test_feature" / "v1.jinja"
    assert paths.pipeline_path("test_feature", "v1") == root / "pipelines" / "test_feature" / "v1.yaml"
    assert paths.policy_path("default", "v1") == root / "policies" / "default" / "v1.yaml"
    assert paths.dataset_path("test_feature", "v1") == root / "datasets" / "test_feature" / "golden.v1.jsonl"
    assert paths.rollout_path("test_feature", "v1") == root / "rollouts" / "test_feature" / "v1.yaml"


def test_load_prompt_missing_file(tmp_path):
    """Test that loading a missing prompt raises RegistryError."""
    paths = RegistryPaths(root=tmp_path)

    with pytest.raises(RegistryError, match="Missing artifact"):
        load_prompt(paths, "nonexistent", "v1")


def test_load_prompt_success(tmp_path):
    """Test loading a valid prompt file."""
    paths = RegistryPaths(root=tmp_path)
    prompt_dir = tmp_path / "prompts" / "test_feature"
    prompt_dir.mkdir(parents=True)
    prompt_file = prompt_dir / "v1.jinja"
    prompt_file.write_text("Hello {{ member_id }}", encoding="utf-8")

    result = load_prompt(paths, "test_feature", "v1")
    assert result == "Hello {{ member_id }}"


def test_load_pipeline_missing_file(tmp_path):
    """Test that loading a missing pipeline raises RegistryError."""
    paths = RegistryPaths(root=tmp_path)

    with pytest.raises(RegistryError, match="Missing artifact"):
        load_pipeline(paths, "nonexistent", "v1")


def test_load_pipeline_invalid_yaml(tmp_path):
    """Test that invalid YAML raises RegistryError."""
    paths = RegistryPaths(root=tmp_path)
    pipeline_dir = tmp_path / "pipelines" / "test_feature"
    pipeline_dir.mkdir(parents=True)
    pipeline_file = pipeline_dir / "v1.yaml"
    pipeline_file.write_text("invalid: yaml: content: [", encoding="utf-8")

    with pytest.raises(RegistryError, match="Failed to parse pipeline YAML"):
        load_pipeline(paths, "test_feature", "v1")


def test_load_pipeline_not_dict(tmp_path):
    """Test that non-dict pipeline raises RegistryError."""
    paths = RegistryPaths(root=tmp_path)
    pipeline_dir = tmp_path / "pipelines" / "test_feature"
    pipeline_dir.mkdir(parents=True)
    pipeline_file = pipeline_dir / "v1.yaml"
    pipeline_file.write_text("- item1\n- item2", encoding="utf-8")

    with pytest.raises(RegistryError, match="must be a YAML mapping"):
        load_pipeline(paths, "test_feature", "v1")


def test_load_pipeline_success(tmp_path):
    """Test loading a valid pipeline file."""
    paths = RegistryPaths(root=tmp_path)
    pipeline_dir = tmp_path / "pipelines" / "test_feature"
    pipeline_dir.mkdir(parents=True)
    pipeline_file = pipeline_dir / "v1.yaml"
    pipeline_file.write_text("stages:\n  - validate_input\n  - render_prompt", encoding="utf-8")

    result = load_pipeline(paths, "test_feature", "v1")
    assert result == {"stages": ["validate_input", "render_prompt"]}


def test_load_policy_success(tmp_path):
    """Test loading a valid policy file."""
    paths = RegistryPaths(root=tmp_path)
    policy_dir = tmp_path / "policies" / "default"
    policy_dir.mkdir(parents=True)
    policy_file = policy_dir / "v1.yaml"
    policy_file.write_text("banned_phrases:\n  - 'test'\nmax_output_chars: 100", encoding="utf-8")

    result = load_policy(paths, "default", "v1")
    assert result["banned_phrases"] == ["test"]
    assert result["max_output_chars"] == 100


def test_feature_bundle_creation():
    """Test FeatureBundle dataclass creation."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="test prompt",
        pipeline={"stages": ["validate"]},
        policy_name="default",
        policy_version="v1",
        policy={"banned_phrases": []},
        golden=[{"input_text": "test"}],
    )

    assert bundle.feature == "test"
    assert bundle.version == "v1"
    assert bundle.prompt == "test prompt"
    assert bundle.pipeline == {"stages": ["validate"]}
    assert len(bundle.golden) == 1
