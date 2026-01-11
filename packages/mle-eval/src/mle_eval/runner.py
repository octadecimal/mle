"""Core evaluation runner that collects all failures."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from mle_contracts.feature_request import FeatureRequest
from mle_registry.loader import RegistryPaths, load_feature_bundle
from mle_runtime.runtime import invoke_feature

from mle_eval.storage import find_repo_root, write_record


def make_run_id() -> str:
    """Generate a unique run ID with timestamp."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    short_hash = str(uuid4()).split("-")[0]
    return f"{timestamp}-{short_hash}"


def now_iso() -> str:
    """Get current time in ISO format."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def run_eval(
    feature: str,
    candidate: str,
    dataset_version: str | None = None,
    limit: int | None = None,
) -> dict:
    """Run evaluation on a feature candidate version."""
    started_at = now_iso()
    run_id = make_run_id()

    repo_root = find_repo_root()
    paths = RegistryPaths(root=repo_root / "registry")

    bundle = load_feature_bundle(
        paths,
        feature=feature,
        version=candidate,
        dataset_version=dataset_version,
    )

    cases = bundle.golden
    if limit:
        cases = cases[:limit]

    failures = []
    success_count = 0

    for idx, case in enumerate(cases):
        try:
            req = FeatureRequest(**case)  # contract check #1 (input)
            resp = invoke_feature(bundle=bundle, request=req)  # must not throw
            _ = resp.model_dump()  # contract check #2 (output is serializable)

            # Metadata sanity check
            if resp.metadata.feature != bundle.feature:
                raise ValueError(
                    f"Metadata feature mismatch: {resp.metadata.feature} != {bundle.feature}",
                )
            if resp.metadata.pipeline_version != bundle.version:
                raise ValueError(
                    f"Metadata pipeline_version mismatch: {resp.metadata.pipeline_version} != {bundle.version}",
                )

            success_count += 1
        except Exception as e:
            failures.append(
                {
                    "case_idx": idx,
                    "member_id": case.get("member_id"),
                    "error": f"{type(e).__name__}: {e}",
                },
            )

    passed = len(failures) == 0

    finished_at = now_iso()

    record = {
        "run_id": run_id,
        "feature": feature,
        "candidate_version": candidate,
        "dataset_version": dataset_version or candidate,
        "started_at": started_at,
        "finished_at": finished_at,
        "case_count": len(cases),
        "success_count": success_count,
        "passed": passed,
        "failures": failures,
        "artifacts": {
            "prompt_version": bundle.version,
            "pipeline_version": bundle.version,
            "policy": f"{bundle.policy_name}/{bundle.policy_version}",
        },
    }

    write_record(record)
    return record
