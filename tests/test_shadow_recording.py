"""Tests for shadow recording functionality."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from mle_contracts.feature_request import FeatureRequest, FeatureResponse, Metadata
from mle_eval.shadow_analysis import compute_regression, compute_violations
from mle_eval.shadow_storage import read_shadow_records, write_shadow_record


def test_compute_violations_no_violations():
    """Test compute_violations with no violations."""
    response = FeatureResponse(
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
    )

    violations = compute_violations(response, None)

    assert violations["policy"] == 0
    assert violations["format"] == 0


def test_compute_violations_with_policy_violation():
    """Test compute_violations with policy violation."""
    response = FeatureResponse(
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
    )

    violations = compute_violations(response, None)

    assert violations["policy"] == 1
    assert violations["format"] == 0


def test_compute_violations_with_format_violation():
    """Test compute_violations with format violation."""
    response = FeatureResponse(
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
    )

    format_config = {"max_chars": 100}
    violations = compute_violations(response, format_config)

    assert violations["policy"] == 0
    assert violations["format"] == 1


def test_compute_regression_no_regression():
    """Test compute_regression when shadow is better."""
    baseline = {"policy": 2, "format": 1}
    shadow = {"policy": 1, "format": 0}

    assert compute_regression(baseline, shadow) is False


def test_compute_regression_with_regression():
    """Test compute_regression when shadow is worse."""
    baseline = {"policy": 0, "format": 0}
    shadow = {"policy": 1, "format": 1}

    assert compute_regression(baseline, shadow) is True


def test_write_and_read_shadow_record(tmp_path: Path, monkeypatch):
    """Test writing and reading shadow records."""
    monkeypatch.setattr("mle_eval.shadow_storage.find_repo_root", lambda: tmp_path)

    timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    write_shadow_record(
        feature="test",
        trace_id="t1",
        member_id="u1",
        timestamp=timestamp,
        served_version="v1",
        shadow_version="v2",
        baseline_violations={"policy": 0, "format": 0},
        shadow_violations={"policy": 1, "format": 0},
        regression=True,
    )

    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    records = read_shadow_records("test", date_str)

    assert len(records) == 1
    assert records[0]["trace_id"] == "t1"
    assert records[0]["regression"] is True
    assert records[0]["baseline_violations"]["policy"] == 0
    assert records[0]["shadow_violations"]["policy"] == 1
