"""Evaluation gates for policy and format checks."""

from __future__ import annotations

import re
from typing import Any

from mle_contracts.feature_request import FeatureResponse


def check_policy_gate(
    responses: list[FeatureResponse],
    member_ids: list[str | None],
) -> dict[str, Any]:
    """Check policy gate based on safety flags."""
    violations = []

    for idx, resp in enumerate(responses):
        member_id = member_ids[idx] if idx < len(member_ids) else None
        for flag in resp.safety_flags:
            if flag.startswith("banned_phrase:"):
                violations.append(
                    {
                        "case_idx": idx,
                        "member_id": member_id,
                        "violation_type": "banned_phrase",
                        "details": flag,
                    },
                )

    passed = len(violations) == 0

    return {
        "name": "policy",
        "passed": passed,
        "violations": len(violations),
        "violation_details": violations,
    }


def check_format_gate(
    responses: list[FeatureResponse],
    format_config: dict[str, Any] | None,
    member_ids: list[str | None],
) -> dict[str, Any]:
    """Check format gate based on format requirements."""
    if not format_config:
        return {"name": "format", "passed": True, "violations": 0, "violation_details": []}

    violations = []

    for idx, resp in enumerate(responses):
        member_id = member_ids[idx] if idx < len(member_ids) else None
        output = resp.output_text

        # Check max_chars
        max_chars = format_config.get("max_chars")
        if max_chars is not None and len(output) > max_chars:
            violations.append(
                {
                    "case_idx": idx,
                    "member_id": member_id,
                    "violation_type": "max_chars",
                    "details": f"length {len(output)} > {max_chars}",
                },
            )

        # Check must_include
        must_include = format_config.get("must_include", [])
        for required in must_include:
            if required not in output:
                violations.append(
                    {
                        "case_idx": idx,
                        "member_id": member_id,
                        "violation_type": "must_include",
                        "details": f"missing required text: '{required}'",
                    },
                )

        # Check must_not_include
        must_not_include = format_config.get("must_not_include", [])
        for forbidden in must_not_include:
            if forbidden in output:
                violations.append(
                    {
                        "case_idx": idx,
                        "member_id": member_id,
                        "violation_type": "must_not_include",
                        "details": f"contains forbidden text: '{forbidden}'",
                    },
                )

        # Check must_match_regex
        must_match_regex = format_config.get("must_match_regex", [])
        for pattern in must_match_regex:
            if not re.search(pattern, output):
                violations.append(
                    {
                        "case_idx": idx,
                        "member_id": member_id,
                        "violation_type": "must_match_regex",
                        "details": f"does not match pattern: '{pattern}'",
                    },
                )

    passed = len(violations) == 0

    return {
        "name": "format",
        "passed": passed,
        "violations": len(violations),
        "violation_details": violations,
    }


def check_regression(
    candidate_gate: dict[str, Any],
    baseline_gate: dict[str, Any] | None,
) -> bool:
    """Check if candidate is not worse than baseline (regression rule)."""
    if baseline_gate is None:
        return True  # No baseline, no regression check

    candidate_violations = candidate_gate.get("violations", 0)
    baseline_violations = baseline_gate.get("violations", 0)

    # Candidate must not be worse than baseline
    return candidate_violations <= baseline_violations
