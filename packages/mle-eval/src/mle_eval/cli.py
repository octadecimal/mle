"""CLI for running evaluations."""

from __future__ import annotations

import sys

import typer

from mle_eval.runner import run_eval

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
    limit: int | None = typer.Option(None, "--limit", "-l", help="Limit number of test cases"),
) -> None:
    """Run evaluation on a feature candidate version."""
    record = run_eval(
        feature=feature,
        candidate=candidate,
        dataset_version=dataset_version,
        limit=limit,
    )

    # Print summary
    print(f"RUN_ID={record['run_id']}")
    print(f"FEATURE={record['feature']} CANDIDATE={record['candidate_version']} DATASET={record['dataset_version']}")
    print(
        f"CASES={record['case_count']} SUCCESS={record['success_count']} "
        f"FAILURES={len(record['failures'])} PASSED={str(record['passed']).lower()}",
    )
    print(f"WROTE=results/eval_runs/{record['run_id']}.json")

    # Print top failures if any
    if record["failures"]:
        print("\nTop failures:")
        for failure in record["failures"][:5]:
            member_id = failure.get("member_id") or "unknown"
            print(f"FAIL[{failure['case_idx']}] member_id={member_id} {failure['error']}")

    # Exit with appropriate code
    sys.exit(0 if record["passed"] else 1)


def main() -> None:
    """Entry point for mle-eval CLI."""
    app(prog_name="mle-eval")


if __name__ == "__main__":
    main()
