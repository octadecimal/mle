"""Analysis utilities for shadow runs."""

from __future__ import annotations

from typing import Any

from mle_contracts.feature_request import FeatureResponse


def compute_violations(
    response: FeatureResponse,
    format_config: dict[str, Any] | None,
) -> dict[str, int]:
    """
    Compute violation counts for a single response.

    Returns dict with "policy" and "format" violation counts.
    """
    # Policy violations
    policy_violations = 0
    for flag in response.safety_flags:
        if flag.startswith("banned_phrase:"):
            policy_violations += 1

    # Format violations
    format_violations = 0
    if format_config:
        output = response.output_text

        # Check max_chars
        max_chars = format_config.get("max_chars")
        if max_chars is not None and len(output) > max_chars:
            format_violations += 1

        # Check must_include
        must_include = format_config.get("must_include", [])
        for required in must_include:
            if required not in output:
                format_violations += 1

        # Check must_not_include
        must_not_include = format_config.get("must_not_include", [])
        for forbidden in must_not_include:
            if forbidden in output:
                format_violations += 1

        # Check must_match_regex
        import re  # noqa: PLC0415

        must_match_regex = format_config.get("must_match_regex", [])
        for pattern in must_match_regex:
            if not re.search(pattern, output):
                format_violations += 1

    return {
        "policy": policy_violations,
        "format": format_violations,
    }


def compute_regression(
    baseline_violations: dict[str, int],
    shadow_violations: dict[str, int],
) -> bool:
    """
    Check if shadow has more violations than baseline (regression).

    Returns True if shadow is worse (has more total violations).
    """
    baseline_total = sum(baseline_violations.values())
    shadow_total = sum(shadow_violations.values())
    return shadow_total > baseline_total
