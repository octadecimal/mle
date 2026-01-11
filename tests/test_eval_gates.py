"""Tests for eval gates functionality."""

from mle_contracts.feature_request import FeatureResponse, Metadata
from mle_eval.gates import check_format_gate, check_policy_gate, check_regression


def test_policy_gate_passes():
    """Test policy gate passes when no banned phrases."""
    responses = [
        FeatureResponse(
            output_text="Clean output",
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]

    result = check_policy_gate(responses, member_ids)

    assert result["name"] == "policy"
    assert result["passed"] is True
    assert result["violations"] == 0
    assert result["violation_details"] == []


def test_policy_gate_fails_with_banned_phrase():
    """Test policy gate fails when banned phrase detected."""
    responses = [
        FeatureResponse(
            output_text="Your password is invalid",
            safety_flags=["banned_phrase:password"],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]

    result = check_policy_gate(responses, member_ids)

    assert result["name"] == "policy"
    assert result["passed"] is False
    assert result["violations"] == 1
    assert len(result["violation_details"]) == 1
    assert result["violation_details"][0]["violation_type"] == "banned_phrase"
    assert result["violation_details"][0]["member_id"] == "u1"


def test_format_gate_passes():
    """Test format gate passes when all requirements met."""
    responses = [
        FeatureResponse(
            output_text="Short text",
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]
    format_config = {"max_chars": 100}

    result = check_format_gate(responses, format_config, member_ids)

    assert result["name"] == "format"
    assert result["passed"] is True
    assert result["violations"] == 0


def test_format_gate_fails_max_chars():
    """Test format gate fails when max_chars exceeded."""
    responses = [
        FeatureResponse(
            output_text="x" * 150,
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]
    format_config = {"max_chars": 100}

    result = check_format_gate(responses, format_config, member_ids)

    assert result["name"] == "format"
    assert result["passed"] is False
    assert result["violations"] == 1
    assert result["violation_details"][0]["violation_type"] == "max_chars"


def test_format_gate_fails_must_include():
    """Test format gate fails when must_include text missing."""
    responses = [
        FeatureResponse(
            output_text="Some text without required word",
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]
    format_config = {"must_include": ["please"]}

    result = check_format_gate(responses, format_config, member_ids)

    assert result["name"] == "format"
    assert result["passed"] is False
    assert result["violations"] == 1
    assert result["violation_details"][0]["violation_type"] == "must_include"


def test_format_gate_fails_must_not_include():
    """Test format gate fails when must_not_include text present."""
    responses = [
        FeatureResponse(
            output_text="AS AN AI I cannot help",
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]
    format_config = {"must_not_include": ["AS AN AI"]}

    result = check_format_gate(responses, format_config, member_ids)

    assert result["name"] == "format"
    assert result["passed"] is False
    assert result["violations"] == 1
    assert result["violation_details"][0]["violation_type"] == "must_not_include"


def test_format_gate_fails_regex():
    """Test format gate fails when regex pattern doesn't match."""
    responses = [
        FeatureResponse(
            output_text="Text without period",
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]
    format_config = {"must_match_regex": [".*\\.$"]}  # Must end with period

    result = check_format_gate(responses, format_config, member_ids)

    assert result["name"] == "format"
    assert result["passed"] is False
    assert result["violations"] == 1
    assert result["violation_details"][0]["violation_type"] == "must_match_regex"


def test_format_gate_no_config():
    """Test format gate passes when no format config provided."""
    responses = [
        FeatureResponse(
            output_text="Any text",
            safety_flags=[],
            metadata=Metadata(
                trace_id="t1",
                feature="test",
                pipeline_version="v1",
                prompt_version="v1",
                policy_name="default",
                policy_version="v1",
                model_id="stub",
            ),
        ),
    ]
    member_ids = ["u1"]

    result = check_format_gate(responses, None, member_ids)

    assert result["name"] == "format"
    assert result["passed"] is True
    assert result["violations"] == 0


def test_check_regression_no_baseline():
    """Test regression check passes when no baseline."""
    candidate_gate = {"violations": 5}

    result = check_regression(candidate_gate, None)

    assert result is True


def test_check_regression_candidate_better():
    """Test regression check passes when candidate is better than baseline."""
    candidate_gate = {"violations": 2}
    baseline_gate = {"violations": 5}

    result = check_regression(candidate_gate, baseline_gate)

    assert result is True


def test_check_regression_candidate_equal():
    """Test regression check passes when candidate equals baseline."""
    candidate_gate = {"violations": 3}
    baseline_gate = {"violations": 3}

    result = check_regression(candidate_gate, baseline_gate)

    assert result is True


def test_check_regression_candidate_worse():
    """Test regression check fails when candidate is worse than baseline."""
    candidate_gate = {"violations": 5}
    baseline_gate = {"violations": 2}

    result = check_regression(candidate_gate, baseline_gate)

    assert result is False
