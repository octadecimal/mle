"""CLI for running evaluations."""

from __future__ import annotations

import sys

import typer

from mle_eval.runner import run_eval
from mle_eval.shadow_storage import read_shadow_records

app = typer.Typer(help="MLE evaluation harness.")


@app.callback(invoke_without_command=True)
def default_callback(ctx: typer.Context) -> None:
    """Default callback - show help if no command provided."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


@app.command()
def run(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name to evaluate"),
    candidate: str = typer.Option(..., "--candidate", "-c", help="Candidate version to test"),
    dataset_version: str | None = typer.Option(None, "--dataset-version", "-d", help="Dataset version (defaults to candidate)"),
    baseline: str | None = typer.Option(None, "--baseline", "-b", help="Baseline version for regression comparison"),
    limit: int | None = typer.Option(None, "--limit", "-l", help="Limit number of test cases"),
) -> None:
    """Run evaluation on a feature candidate version."""
    record = run_eval(
        feature=feature,
        candidate=candidate,
        dataset_version=dataset_version,
        baseline=baseline,
        limit=limit,
    )

    # Print summary
    print(f"RUN_ID={record['run_id']}")
    baseline_str = f" BASELINE={record.get('baseline_version')}" if record.get("baseline_version") else ""
    print(f"FEATURE={record['feature']} CANDIDATE={record['candidate_version']}{baseline_str} DATASET={record['dataset_version']}")
    print(
        f"CASES={record['case_count']} SUCCESS={record['success_count']} "
        f"FAILURES={len(record['failures'])} PASSED={str(record['passed']).lower()}",
    )

    # Print gate results
    if "gates" in record:
        print("\nGates:")
        for gate in record["gates"]:
            status = "PASS" if gate["passed"] else "FAIL"
            violations = gate.get("violations", 0)
            regression = " (REGRESSION)" if gate.get("regression") else ""
            print(f"  {gate['name']}: {status} (violations={violations}){regression}")

    print(f"WROTE=results/eval_runs/{record['run_id']}.json")

    # Print top failures if any
    if record["failures"]:
        print("\nTop contract failures:")
        for failure in record["failures"][:5]:
            member_id = failure.get("member_id") or "unknown"
            print(f"FAIL[{failure['case_idx']}] member_id={member_id} {failure['error']}")

    # Print top gate violations if any
    if "gates" in record:
        for gate in record["gates"]:
            if not gate["passed"] and gate.get("violation_details"):
                print(f"\nTop {gate['name']} violations:")
                for violation in gate["violation_details"][:5]:
                    member_id = violation.get("member_id") or "unknown"
                    print(f"  [{violation['case_idx']}] member_id={member_id} {violation['violation_type']}: {violation['details']}")

    # Exit with appropriate code
    sys.exit(0 if record["passed"] else 1)


@app.command()
def shadow_report(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    date: str = typer.Option(..., "--date", "-d", help="Date in YYYY-MM-DD format"),
    fail_on_threshold: bool = typer.Option(False, "--fail-on-threshold", help="Exit with code 1 if regression% exceeds threshold"),
) -> None:
    """Generate shadow health report from shadow records."""
    records = read_shadow_records(feature, date)

    if not records:
        print(f"No shadow records found for feature={feature} date={date}")
        sys.exit(1)

    total = len(records)
    regressions = sum(1 for r in records if r.get("regression", False))
    regression_pct = (regressions / total * 100) if total > 0 else 0.0

    # Aggregate violation counts
    baseline_policy_violations = sum(r.get("baseline_violations", {}).get("policy", 0) for r in records)
    baseline_format_violations = sum(r.get("baseline_violations", {}).get("format", 0) for r in records)
    shadow_policy_violations = sum(r.get("shadow_violations", {}).get("policy", 0) for r in records)
    shadow_format_violations = sum(r.get("shadow_violations", {}).get("format", 0) for r in records)

    # Version breakdown
    version_counts: dict[str, int] = {}
    for r in records:
        key = f"{r.get('served_version')}->{r.get('shadow_version')}"
        version_counts[key] = version_counts.get(key, 0) + 1

    print(f"SHADOW REPORT: feature={feature} date={date}")
    print(f"Total shadowed requests: {total}")
    print(f"Regressions: {regressions} ({regression_pct:.1f}%)")
    print("\nViolation Summary:")
    print(f"  Baseline: policy={baseline_policy_violations} format={baseline_format_violations}")
    print(f"  Shadow:   policy={shadow_policy_violations} format={shadow_format_violations}")
    print("\nVersion Breakdown:")
    for version_pair, count in sorted(version_counts.items()):
        print(f"  {version_pair}: {count}")

    # Recommendation mode by default
    if regression_pct >= 10.0:
        print(f"\n⚠️  RECOMMENDATION: Regression rate ({regression_pct:.1f}%) exceeds threshold (10%). Consider rollback.")
    else:
        print(f"\n✓ Shadow health acceptable (regression rate: {regression_pct:.1f}%)")

    # Only fail if explicitly requested
    sys.exit(1 if (fail_on_threshold and regression_pct >= 10.0) else 0)


def main() -> None:
    """Entry point for mle-eval CLI."""
    app(prog_name="mle-eval")


if __name__ == "__main__":
    main()
