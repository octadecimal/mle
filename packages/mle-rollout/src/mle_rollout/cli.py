"""CLI for rollout control plane operations."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import typer
import yaml

from mle_eval.shadow_storage import read_shadow_records
from mle_rollout.promotion import check_eval_passed

app = typer.Typer(help="MLE rollout control plane.")


def _load_rollout_yaml(rollout_path: Path) -> dict:
    """Load rollout YAML file."""
    if not rollout_path.exists():
        raise typer.BadParameter(f"Rollout config not found: {rollout_path}")
    with rollout_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_rollout_yaml(rollout_path: Path, data: dict) -> None:
    """Write rollout YAML atomically."""
    # Write to temp file first
    temp_path = rollout_path.with_suffix(".yaml.tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    # Atomic rename
    temp_path.replace(rollout_path)


@app.command()
def evaluate(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    date: str = typer.Option(..., "--date", "-d", help="Date in YYYY-MM-DD format"),
) -> None:
    """
    Evaluate rollout health and recommend action.

    Reads shadow records and compares against thresholds.
    """
    from mle_eval.storage import find_repo_root

    repo_root = find_repo_root()
    rollout_path = repo_root / "registry" / "rollouts" / f"{feature}.yaml"

    try:
        rollout = _load_rollout_yaml(rollout_path)
    except Exception as e:
        typer.echo(f"Error loading rollout config: {e}", err=True)
        sys.exit(1)

    # Read shadow records
    records = read_shadow_records(feature, date)

    if not records:
        typer.echo(f"No shadow records found for feature={feature} date={date}")
        typer.echo("RECOMMENDATION: hold (insufficient data)")
        sys.exit(0)

    # Compute metrics
    total = len(records)
    regressions = sum(1 for r in records if r.get("regression", False))
    regression_pct = (regressions / total * 100) if total > 0 else 0.0

    shadow_policy_violations = sum(r.get("shadow_violations", {}).get("policy", 0) for r in records)

    # Get thresholds from rollout config
    thresholds = rollout.get("thresholds", {})
    max_regression_percent = thresholds.get("max_regression_percent", 10.0)
    max_policy_regressions = thresholds.get("max_policy_regressions", 0)

    # Evaluate
    regression_ok = regression_pct <= max_regression_percent
    policy_ok = shadow_policy_violations <= max_policy_regressions

    # Determine recommendation
    if regression_ok and policy_ok:
        recommendation = "continue"
        status = "PASS"
    elif regression_pct > max_regression_percent * 2 or shadow_policy_violations > max_policy_regressions * 2:
        recommendation = "rollback"
        status = "FAIL"
    else:
        recommendation = "hold"
        status = "WARN"

    # Print report
    typer.echo(f"ROLLOUT EVALUATION: feature={feature} date={date}")
    typer.echo(f"Status: {status}")
    typer.echo(f"Total requests: {total}")
    typer.echo(f"Regression rate: {regression_pct:.1f}% (threshold: {max_regression_percent}%)")
    typer.echo(f"Shadow policy violations: {shadow_policy_violations} (threshold: {max_policy_regressions})")
    typer.echo(f"\nRECOMMENDATION: {recommendation.upper()}")

    if recommendation == "rollback":
        typer.echo("  → Health metrics exceed thresholds. Recommend immediate rollback.")
    elif recommendation == "hold":
        typer.echo("  → Health metrics near thresholds. Monitor before advancing.")
    else:
        typer.echo("  → Health metrics acceptable. Safe to advance.")

    sys.exit(0 if status == "PASS" else 1)


@app.command()
def advance(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    to_mode: str = typer.Option(..., "--to", help="Target mode: canary or full"),
    apply: bool = typer.Option(False, "--apply", help="Actually write changes (dry-run by default)"),
    date: str | None = typer.Option(None, "--date", "-d", help="Date for shadow health check (defaults to today)"),
) -> None:
    """
    Advance rollout (canary → full, or promote candidate to canary).

    Requires:
    - Offline eval passed
    - Shadow/canary health within thresholds
    """
    from mle_eval.storage import find_repo_root

    if to_mode not in ("canary", "full"):
        typer.echo(f"Invalid target mode: {to_mode}. Must be 'canary' or 'full'", err=True)
        sys.exit(1)

    repo_root = find_repo_root()
    rollout_path = repo_root / "registry" / "rollouts" / f"{feature}.yaml"

    try:
        rollout = _load_rollout_yaml(rollout_path)
    except Exception as e:
        typer.echo(f"Error loading rollout config: {e}", err=True)
        sys.exit(1)

    current_mode = rollout.get("mode")
    candidate = rollout.get("candidate")
    baseline = rollout.get("baseline")

    # Validate transition
    if to_mode == "canary" and current_mode != "full":
        typer.echo(f"Cannot advance to canary from {current_mode}. Must be in 'full' mode.", err=True)
        sys.exit(1)

    if to_mode == "full" and current_mode not in ("canary", "shadow"):
        typer.echo(f"Cannot advance to full from {current_mode}. Must be in 'canary' or 'shadow' mode.", err=True)
        sys.exit(1)

    if to_mode == "canary" and not candidate:
        typer.echo("Cannot advance to canary: no candidate specified in rollout config.", err=True)
        sys.exit(1)

    # Check offline eval passed
    if candidate:
        if not check_eval_passed(feature, candidate):
            typer.echo(f"❌ Cannot advance: No passed eval run found for candidate={candidate}", err=True)
            typer.echo("  Run: mle-eval run --feature {feature} --candidate {candidate}", err=True)
            sys.exit(1)
        typer.echo(f"✓ Offline eval passed for candidate={candidate}")

    # Check shadow/canary health if advancing to full
    if to_mode == "full":
        if not date:
            date = datetime.now(UTC).strftime("%Y-%m-%d")
        records = read_shadow_records(feature, date)
        if records:
            regressions = sum(1 for r in records if r.get("regression", False))
            regression_pct = (regressions / len(records) * 100) if records else 0.0
            thresholds = rollout.get("thresholds", {})
            max_regression_percent = thresholds.get("max_regression_percent", 10.0)

            if regression_pct > max_regression_percent:
                typer.echo(f"❌ Cannot advance: Regression rate ({regression_pct:.1f}%) exceeds threshold ({max_regression_percent}%)", err=True)
                sys.exit(1)
            typer.echo(f"✓ Shadow health acceptable (regression rate: {regression_pct:.1f}%)")
        else:
            typer.echo(f"⚠️  No shadow records found for date={date}, skipping health check")

    # Compute new rollout config
    new_rollout = rollout.copy()
    if to_mode == "full":
        new_rollout["mode"] = "full"
        new_rollout["baseline"] = candidate  # Promote candidate to baseline
        new_rollout.pop("candidate", None)
        new_rollout.pop("canary_percent", None)
    elif to_mode == "canary":
        new_rollout["mode"] = "canary"
        new_rollout["canary_percent"] = 5  # Start at 5%

    # Show what would change
    typer.echo("\nProposed changes:")
    typer.echo(f"  mode: {current_mode} → {new_rollout['mode']}")
    if to_mode == "full":
        typer.echo(f"  baseline: {baseline} → {new_rollout['baseline']}")
        typer.echo(f"  candidate: {candidate} → (removed)")

    if not apply:
        typer.echo("\n⚠️  DRY RUN: Use --apply to actually update rollout config")
        sys.exit(0)

    # Write atomically
    try:
        _write_rollout_yaml(rollout_path, new_rollout)
        typer.echo(f"\n✓ Rollout config updated: {rollout_path}")
    except Exception as e:
        typer.echo(f"❌ Failed to write rollout config: {e}", err=True)
        sys.exit(1)


@app.command()
def rollback(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    apply: bool = typer.Option(False, "--apply", help="Actually write changes (dry-run by default)"),
) -> None:
    """
    Rollback rollout to baseline-only (full mode).

    Removes candidate and sets mode=full.
    """
    from mle_eval.storage import find_repo_root

    repo_root = find_repo_root()
    rollout_path = repo_root / "registry" / "rollouts" / f"{feature}.yaml"

    try:
        rollout = _load_rollout_yaml(rollout_path)
    except Exception as e:
        typer.echo(f"Error loading rollout config: {e}", err=True)
        sys.exit(1)

    baseline = rollout.get("baseline")
    current_mode = rollout.get("mode")

    # Compute new rollout config
    new_rollout = rollout.copy()
    new_rollout["mode"] = "full"
    new_rollout.pop("candidate", None)
    new_rollout.pop("canary_percent", None)

    # Show what would change
    typer.echo("Proposed rollback:")
    typer.echo(f"  mode: {current_mode} → full")
    typer.echo(f"  baseline: {baseline} (unchanged)")
    typer.echo(f"  candidate: {rollout.get('candidate')} → (removed)")

    if not apply:
        typer.echo("\n⚠️  DRY RUN: Use --apply to actually update rollout config")
        sys.exit(0)

    # Write atomically
    try:
        _write_rollout_yaml(rollout_path, new_rollout)
        typer.echo(f"\n✓ Rollout rolled back: {rollout_path}")
    except Exception as e:
        typer.echo(f"❌ Failed to write rollout config: {e}", err=True)
        sys.exit(1)


def main() -> None:
    """Entry point for mle-rollout CLI."""
    app(prog_name="mle-rollout")


if __name__ == "__main__":
    main()
