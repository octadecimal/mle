"""Tests for pipeline engine functionality."""

import pytest

from mle_runtime.pipeline.engine import PipelineError, run_stages


def test_run_stages_success():
    """Test running stages successfully."""
    state = {}
    stage_registry = {
        "stage1": lambda s: s.update({"step1": "done"}),
        "stage2": lambda s: s.update({"step2": "done", "output_text": "result"}),
    }

    result = run_stages(["stage1", "stage2"], stage_registry, state)

    assert result["step1"] == "done"
    assert result["step2"] == "done"
    assert result["output_text"] == "result"
    assert "timings_ms" in result
    assert "stage1" in result["timings_ms"]
    assert "stage2" in result["timings_ms"]


def test_run_stages_unknown_stage():
    """Test that unknown stage raises PipelineError."""
    state = {}
    stage_registry = {"stage1": lambda s: None}

    with pytest.raises(PipelineError, match="Unknown stage"):
        run_stages(["unknown_stage"], stage_registry, state)


def test_run_stages_records_timings():
    """Test that stage timings are recorded."""
    state = {}
    stage_registry = {
        "slow_stage": lambda s: s.update({"done": True, "output_text": "result"}),
    }

    result = run_stages(["slow_stage"], stage_registry, state)

    assert "timings_ms" in result
    assert "slow_stage" in result["timings_ms"]
    assert isinstance(result["timings_ms"]["slow_stage"], float)
    assert result["timings_ms"]["slow_stage"] >= 0


def test_run_stages_requires_output_text():
    """Test that pipeline must produce output_text."""
    state = {}
    stage_registry = {
        "stage1": lambda s: s.update({"other": "value"}),
    }

    with pytest.raises(PipelineError, match="without producing output_text"):
        run_stages(["stage1"], stage_registry, state)


def test_run_stages_with_output_text():
    """Test that pipeline with output_text succeeds."""
    state = {}
    stage_registry = {
        "stage1": lambda s: s.update({"output_text": "result"}),
    }

    result = run_stages(["stage1"], stage_registry, state)

    assert result["output_text"] == "result"
