"""Promotion guard to check eval passed before allowing rollout."""

from __future__ import annotations

import json

from mle_eval.storage import find_repo_root


def check_eval_passed(feature: str, candidate_version: str) -> bool:
    """
    Check if there is a passed eval run for the candidate version.

    Returns True if a passed eval record exists, False otherwise.
    """
    repo_root = find_repo_root()
    eval_runs_dir = repo_root / "results" / "eval_runs"

    if not eval_runs_dir.exists():
        return False

    # Search for eval records matching feature and candidate
    for record_file in eval_runs_dir.glob("*.json"):
        try:
            record = json.loads(record_file.read_text(encoding="utf-8"))
            if (
                record.get("feature") == feature
                and record.get("candidate_version") == candidate_version
                and record.get("passed") is True
            ):
                # Check that all gates passed
                gates = record.get("gates", [])
                if all(gate.get("passed", False) for gate in gates):
                    return True
        except Exception:
            # Skip invalid records
            continue

    return False


def require_eval_passed(feature: str, candidate_version: str) -> None:
    """
    Require that eval passed before allowing rollout.

    Raises RuntimeError if no passed eval record found.
    """
    if not check_eval_passed(feature, candidate_version):
        raise RuntimeError(
            f"No passed eval run found for feature={feature} candidate={candidate_version}. "
            "Run evaluation and ensure all gates pass before promoting to rollout.",
        )
