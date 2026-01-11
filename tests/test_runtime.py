"""Tests for runtime invoke_feature functionality."""

import pytest

from mle_contracts.feature_request import FeatureRequest
from mle_registry.loader import FeatureBundle
from mle_runtime.pipeline.engine import PipelineError
from mle_runtime.runtime import invoke_feature


def test_invoke_feature_success():
    """Test successful feature invocation."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="Hello {{ member_id }}",
        pipeline={"stages": ["validate_input", "render_prompt", "invoke_model", "postprocess", "observe"]},
        policy_name="default",
        policy_version="v1",
        policy={"banned_phrases": [], "max_output_chars": 1000},
        golden=[],
    )
    request = FeatureRequest(
        member_id="user123",
        input_text="test message",
    )

    response = invoke_feature(bundle=bundle, request=request)

    assert response.output_text is not None
    assert response.output_text != ""
    assert response.metadata.trace_id is not None
    assert response.metadata.feature == "test"
    assert response.metadata.pipeline_version == "v1"


def test_invoke_feature_invalid_pipeline_stages():
    """Test that invalid pipeline stages raises ValueError."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="",
        pipeline={"stages": "not a list"},
        policy_name="default",
        policy_version="v1",
        policy={},
        golden=[],
    )
    request = FeatureRequest(
        member_id="user123",
        input_text="test",
    )

    with pytest.raises(ValueError, match="must contain 'stages' as a list"):
        invoke_feature(bundle=bundle, request=request)


def test_invoke_feature_missing_stages():
    """Test that missing stages key uses empty list."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="",
        pipeline={},
        policy_name="default",
        policy_version="v1",
        policy={},
        golden=[],
    )
    request = FeatureRequest(
        member_id="user123",
        input_text="test",
    )

    with pytest.raises(PipelineError, match="without producing output_text"):
        invoke_feature(bundle=bundle, request=request)


def test_invoke_feature_metadata():
    """Test that metadata is correctly populated."""
    bundle = FeatureBundle(
        feature="messaging_rewrite",
        version="v2",
        prompt="",
        pipeline={"stages": ["validate_input", "render_prompt", "invoke_model", "postprocess", "observe"]},
        policy_name="custom",
        policy_version="v3",
        policy={"banned_phrases": [], "max_output_chars": 1000},
        golden=[],
    )
    request = FeatureRequest(
        member_id="user456",
        input_text="test",
    )

    response = invoke_feature(bundle=bundle, request=request)

    assert response.metadata.feature == "messaging_rewrite"
    assert response.metadata.pipeline_version == "v2"
    assert response.metadata.prompt_version == "v2"
    assert response.metadata.policy_name == "custom"
    assert response.metadata.policy_version == "v3"
    assert response.metadata.model_id == "stub"
