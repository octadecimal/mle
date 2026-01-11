"""Tests for runtime routing integration."""

from pathlib import Path

from mle_contracts.feature_request import FeatureRequest
from mle_registry.loader import RegistryPaths
from mle_runtime.runtime import invoke_active_feature


def test_invoke_active_feature_full_mode(tmp_path: Path):
    """Test invoke_active_feature with full mode."""
    # Create minimal registry structure
    registry = tmp_path / "registry"
    (registry / "rollouts").mkdir(parents=True)
    (registry / "prompts" / "test").mkdir(parents=True)
    (registry / "pipelines" / "test").mkdir(parents=True)
    (registry / "policies" / "default").mkdir(parents=True)
    (registry / "datasets" / "test").mkdir(parents=True)

    # Create rollout config
    rollout_yaml = """feature: test
mode: full
baseline: v1
"""
    (registry / "rollouts" / "test.yaml").write_text(rollout_yaml)

    # Create v1 artifacts
    (registry / "prompts" / "test" / "v1.jinja").write_text("Input: {{ input_text }}")
    (registry / "pipelines" / "test" / "v1.yaml").write_text("stages:\n  - validate_input\n  - render_prompt\n  - invoke_model\n  - postprocess\n  - observe\n")
    (registry / "policies" / "default" / "v1.yaml").write_text("banned_phrases: []\nmax_output_chars: 240\nterms: []\n")
    (registry / "datasets" / "test" / "golden.v1.jsonl").write_text('{"member_id":"u1","input_text":"test"}\n')

    paths = RegistryPaths(root=registry)
    request = FeatureRequest(member_id="u1", input_text="Hello")

    response = invoke_active_feature(paths=paths, feature="test", request=request)

    assert response.metadata.rollout_mode == "full"
    assert response.metadata.served_version == "v1"
    assert response.metadata.shadow_version is None


def test_invoke_active_feature_canary_mode(tmp_path: Path):
    """Test invoke_active_feature with canary mode."""
    # Create minimal registry structure
    registry = tmp_path / "registry"
    (registry / "rollouts").mkdir(parents=True)
    (registry / "prompts" / "test").mkdir(parents=True)
    (registry / "pipelines" / "test").mkdir(parents=True)
    (registry / "policies" / "default").mkdir(parents=True)
    (registry / "datasets" / "test").mkdir(parents=True)

    # Create rollout config
    rollout_yaml = """feature: test
mode: canary
baseline: v1
candidate: v2
canary_percent: 50
"""
    (registry / "rollouts" / "test.yaml").write_text(rollout_yaml)

    # Create v1 and v2 artifacts
    for version in ["v1", "v2"]:
        (registry / "prompts" / "test" / f"{version}.jinja").write_text(f"Input {version}: {{ {{ input_text }} }}")
        (registry / "pipelines" / "test" / f"{version}.yaml").write_text(
            "stages:\n  - validate_input\n  - render_prompt\n  - invoke_model\n  - postprocess\n  - observe\n"
        )
        (registry / "datasets" / "test" / f"golden.{version}.jsonl").write_text('{"member_id":"u1","input_text":"test"}\n')
    (registry / "policies" / "default" / "v1.yaml").write_text("banned_phrases: []\nmax_output_chars: 240\nterms: []\n")

    paths = RegistryPaths(root=registry)
    request = FeatureRequest(member_id="u1", input_text="Hello")

    response = invoke_active_feature(paths=paths, feature="test", request=request)

    assert response.metadata.rollout_mode == "canary"
    assert response.metadata.served_version in ("v1", "v2")
    assert response.metadata.shadow_version is None

    # Same member_id should route to same version (deterministic)
    response2 = invoke_active_feature(paths=paths, feature="test", request=request)
    assert response2.metadata.served_version == response.metadata.served_version


def test_invoke_active_feature_shadow_mode(tmp_path: Path):
    """Test invoke_active_feature with shadow mode."""
    # Create minimal registry structure
    registry = tmp_path / "registry"
    (registry / "rollouts").mkdir(parents=True)
    (registry / "prompts" / "test").mkdir(parents=True)
    (registry / "pipelines" / "test").mkdir(parents=True)
    (registry / "policies" / "default").mkdir(parents=True)
    (registry / "datasets" / "test").mkdir(parents=True)

    # Create rollout config
    rollout_yaml = """feature: test
mode: shadow
baseline: v1
candidate: v2
"""
    (registry / "rollouts" / "test.yaml").write_text(rollout_yaml)

    # Create v1 and v2 artifacts
    for version in ["v1", "v2"]:
        (registry / "prompts" / "test" / f"{version}.jinja").write_text(f"Input {version}: {{ {{ input_text }} }}")
        (registry / "pipelines" / "test" / f"{version}.yaml").write_text(
            "stages:\n  - validate_input\n  - render_prompt\n  - invoke_model\n  - postprocess\n  - observe\n"
        )
        (registry / "datasets" / "test" / f"golden.{version}.jsonl").write_text('{"member_id":"u1","input_text":"test"}\n')
    (registry / "policies" / "default" / "v1.yaml").write_text("banned_phrases: []\nmax_output_chars: 240\nterms: []\n")

    paths = RegistryPaths(root=registry)
    request = FeatureRequest(member_id="u1", input_text="Hello")

    response = invoke_active_feature(paths=paths, feature="test", request=request)

    assert response.metadata.rollout_mode == "shadow"
    assert response.metadata.served_version == "v1"  # Shadow always serves baseline
    assert response.metadata.shadow_version == "v2"  # Shadow version is candidate
