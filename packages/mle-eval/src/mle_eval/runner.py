"""Core evaluation runner that collects all failures."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from mle_contracts.feature_request import FeatureRequest, FeatureResponse
from mle_eval.gates import check_format_gate, check_policy_gate, check_regression
from mle_eval.storage import find_repo_root, write_record
from mle_registry.loader import RegistryPaths, load_feature_bundle
from mle_runtime.runtime import invoke_feature


def make_run_id() -> str:
    """Generate a unique run ID with timestamp."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    short_hash = str(uuid4()).split("-", maxsplit=1)[0]
    return f"{timestamp}-{short_hash}"


def now_iso() -> str:
    """Get current time in ISO format."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def run_eval(
    feature: str,
    candidate: str,
    dataset_version: str | None = None,
    baseline: str | None = None,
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
    candidate_responses: list[FeatureResponse] = []
    case_member_ids: list[str | None] = []  # Track member_id for each case

    # Run candidate
    for idx, case in enumerate(cases):
        member_id = case.get("member_id")
        case_member_ids.append(member_id)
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

            candidate_responses.append(resp)
            success_count += 1
        except Exception as e:
            failures.append(
                {
                    "case_idx": idx,
                    "member_id": member_id,
                    "error": f"{type(e).__name__}: {e}",
                },
            )

    # Run baseline if provided
    baseline_responses: list[FeatureResponse] = []
    baseline_bundle = None
    if baseline:
        baseline_bundle = load_feature_bundle(
            paths,
            feature=feature,
            version=baseline,
            dataset_version=dataset_version,
        )
        for case in cases:
            try:
                req = FeatureRequest(**case)
                resp = invoke_feature(bundle=baseline_bundle, request=req)
                baseline_responses.append(resp)
            except Exception:
                # Baseline failures don't count against candidate
                pass

    # Evaluate gates (with member_id mapping)
    policy_gate = check_policy_gate(candidate_responses, case_member_ids)
    format_config = bundle.pipeline.get("format")
    format_gate = check_format_gate(candidate_responses, format_config, case_member_ids)

    # Check regression if baseline provided
    baseline_policy_gate = None
    baseline_format_gate = None
    if baseline and baseline_responses:
        baseline_policy_gate = check_policy_gate(baseline_responses, case_member_ids)
        baseline_format_config = baseline_bundle.pipeline.get("format") if baseline_bundle else None
        baseline_format_gate = check_format_gate(baseline_responses, baseline_format_config, case_member_ids)

        # Apply regression rule
        if not check_regression(policy_gate, baseline_policy_gate):
            policy_gate["passed"] = False
            policy_gate["regression"] = True
        if not check_regression(format_gate, baseline_format_gate):
            format_gate["passed"] = False
            format_gate["regression"] = True

    gates = [policy_gate, format_gate]

    # Overall passed: contract checks pass AND all gates pass
    contract_passed = len(failures) == 0
    gates_passed = all(gate["passed"] for gate in gates)
    passed = contract_passed and gates_passed

    finished_at = now_iso()

    record = {
        "run_id": run_id,
        "feature": feature,
        "candidate_version": candidate,
        "baseline_version": baseline,
        "dataset_version": dataset_version or candidate,
        "started_at": started_at,
        "finished_at": finished_at,
        "case_count": len(cases),
        "success_count": success_count,
        "passed": passed,
        "failures": failures,
        "gates": gates,
        "artifacts": {
            "prompt_version": bundle.version,
            "pipeline_version": bundle.version,
            "policy": f"{bundle.policy_name}/{bundle.policy_version}",
        },
    }

    write_record(record)
    return record
