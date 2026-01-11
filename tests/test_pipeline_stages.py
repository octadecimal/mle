"""Tests for pipeline stage functions."""

import pytest

from mle_contracts.feature_request import FeatureRequest
from mle_registry.loader import FeatureBundle
from mle_runtime.pipeline.stages.invoke import invoke_model
from mle_runtime.pipeline.stages.postprocess import postprocess
from mle_runtime.pipeline.stages.prompt import render_prompt
from mle_runtime.pipeline.stages.validate import validate_input


def test_validate_input_success():
    """Test validate_input with valid input."""
    req = FeatureRequest(
        member_id="test123",
        input_text="Valid input text",
    )
    state = {"request": req}

    validate_input(state)  # Should not raise


def test_validate_input_empty():
    """Test validate_input with empty input raises ValueError."""
    req = FeatureRequest(
        member_id="test123",
        input_text="",
    )
    state = {"request": req}

    with pytest.raises(ValueError, match="input_text must be non-empty"):
        validate_input(state)


def test_validate_input_whitespace_only():
    """Test validate_input with whitespace-only input raises ValueError."""
    req = FeatureRequest(
        member_id="test123",
        input_text="   ",
    )
    state = {"request": req}

    with pytest.raises(ValueError, match="input_text must be non-empty"):
        validate_input(state)


def test_render_prompt():
    """Test render_prompt stage."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="Hello {{ member_id }}, input: {{ input_text }}",
        pipeline={},
        policy_name="default",
        policy_version="v1",
        policy={},
        golden=[],
    )
    req = FeatureRequest(
        member_id="user123",
        input_text="test message",
    )
    state = {
        "bundle": bundle,
        "request": req,
    }

    render_prompt(state)

    assert "prompt" in state
    assert "Hello user123, input: test message" in state["prompt"]


def test_invoke_model():
    """Test invoke_model stage."""
    state = {"prompt": "test prompt content"}

    invoke_model(state)

    assert "raw_output" in state
    assert state["raw_output"].startswith("[stub:")
    assert "test prompt content" in state["raw_output"]


def test_postprocess_no_banned_phrases():
    """Test postprocess with no banned phrases."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="",
        pipeline={},
        policy_name="default",
        policy_version="v1",
        policy={"banned_phrases": [], "max_output_chars": 1000},
        golden=[],
    )
    state = {
        "bundle": bundle,
        "raw_output": "Clean output text",
        "safety_flags": [],
    }

    postprocess(state)

    assert state["output_text"] == "Clean output text"
    assert len(state["safety_flags"]) == 0


def test_postprocess_with_banned_phrase():
    """Test postprocess detects banned phrases."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="",
        pipeline={},
        policy_name="default",
        policy_version="v1",
        policy={"banned_phrases": ["password"], "max_output_chars": 1000},
        golden=[],
    )
    state = {
        "bundle": bundle,
        "raw_output": "Your password is invalid",
        "safety_flags": [],
    }

    postprocess(state)

    assert "banned_phrase:password" in state["safety_flags"]


def test_postprocess_truncates_long_output():
    """Test postprocess truncates output exceeding max_output_chars."""
    bundle = FeatureBundle(
        feature="test",
        version="v1",
        prompt="",
        pipeline={},
        policy_name="default",
        policy_version="v1",
        policy={"banned_phrases": [], "max_output_chars": 10},
        golden=[],
    )
    state = {
        "bundle": bundle,
        "raw_output": "This is a very long output that should be truncated",
        "safety_flags": [],
    }

    postprocess(state)

    assert len(state["output_text"]) == 10
    assert "truncated:max_output_chars" in state["safety_flags"]
