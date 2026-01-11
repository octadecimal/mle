"""CLI for feature lifecycle management."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import typer

from mle_eval.storage import find_repo_root

app = typer.Typer(help="MLE feature lifecycle management.")


def _get_registry_paths() -> dict[str, Path]:
    """Get registry directory paths."""
    repo_root = find_repo_root()
    registry = repo_root / "registry"
    return {
        "prompts": registry / "prompts",
        "pipelines": registry / "pipelines",
        "datasets": registry / "datasets",
        "rollouts": registry / "rollouts",
        "policies": registry / "policies",
    }


@app.command()
def init(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    _policy: str = typer.Option("default", "--policy", "-p", help="Policy name (default: default)"),
) -> None:
    """
    Initialize a new feature with scaffolded files.

    Creates prompt, pipeline, dataset, and rollout config files.
    """
    paths = _get_registry_paths()

    # Create directories
    (paths["prompts"] / feature).mkdir(parents=True, exist_ok=True)
    (paths["pipelines"] / feature).mkdir(parents=True, exist_ok=True)
    (paths["datasets"] / feature).mkdir(parents=True, exist_ok=True)

    # Create prompt template
    prompt_path = paths["prompts"] / feature / "v1.jinja"
    if prompt_path.exists():
        typer.echo(f"⚠️  Prompt already exists: {prompt_path}", err=True)
    else:
        prompt_path.write_text(
            "Rewrite the following message for clarity and friendliness.\n\nLocale: {{ locale }}\nInput: {{ input_text }}\n",
            encoding="utf-8",
        )
        typer.echo(f"✓ Created prompt: {prompt_path}")

    # Create pipeline config
    pipeline_path = paths["pipelines"] / feature / "v1.yaml"
    if pipeline_path.exists():
        typer.echo(f"⚠️  Pipeline already exists: {pipeline_path}", err=True)
    else:
        pipeline_content = """stages:
  - validate_input
  - render_prompt
  - invoke_model
  - postprocess
  - observe

format:
  max_chars: 240
  must_include: []
  must_not_include: []
  must_match_regex: []
"""
        pipeline_path.write_text(pipeline_content, encoding="utf-8")
        typer.echo(f"✓ Created pipeline: {pipeline_path}")

    # Create dataset
    dataset_path = paths["datasets"] / feature / "golden.v1.jsonl"
    if dataset_path.exists():
        typer.echo(f"⚠️  Dataset already exists: {dataset_path}", err=True)
    else:
        dataset_content = '{"member_id":"u1","surface":"in_app","locale":"en-US","input_text":"Example input text"}\n'
        dataset_path.write_text(dataset_content, encoding="utf-8")
        typer.echo(f"✓ Created dataset: {dataset_path}")

    # Create rollout config
    rollout_path = paths["rollouts"] / f"{feature}.yaml"
    if rollout_path.exists():
        typer.echo(f"⚠️  Rollout config already exists: {rollout_path}", err=True)
    else:
        rollout_content = f"""feature: {feature}
mode: full
baseline: v1

thresholds:
  max_regression_percent: 10
  max_policy_regressions: 0
"""
        rollout_path.write_text(rollout_content, encoding="utf-8")
        typer.echo(f"✓ Created rollout config: {rollout_path}")

    typer.echo(f"\n✓ Feature '{feature}' initialized successfully!")
    typer.echo("\nNext steps:")
    typer.echo(f"  1. Edit {prompt_path} to customize your prompt")
    typer.echo(f"  2. Add test cases to {dataset_path}")
    typer.echo(f"  3. Run: mle-eval run --feature {feature} --candidate v1")


@app.command()
def bump(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    from_version: str = typer.Option(..., "--from", help="Source version (e.g., v1)"),
    to_version: str = typer.Option(..., "--to", help="Target version (e.g., v2)"),
) -> None:
    """
    Bump feature version by copying artifacts forward.

    Copies prompt, pipeline, and dataset from one version to another.
    """
    paths = _get_registry_paths()

    # Copy prompt
    src_prompt = paths["prompts"] / feature / f"{from_version}.jinja"
    dst_prompt = paths["prompts"] / feature / f"{to_version}.jinja"
    if not src_prompt.exists():
        typer.echo(f"❌ Source prompt not found: {src_prompt}", err=True)
        sys.exit(1)
    if dst_prompt.exists():
        typer.echo(f"⚠️  Target prompt already exists: {dst_prompt}", err=True)
        if not typer.confirm("Overwrite?"):
            sys.exit(1)
    shutil.copy2(src_prompt, dst_prompt)
    typer.echo(f"✓ Copied prompt: {from_version} → {to_version}")

    # Copy pipeline
    src_pipeline = paths["pipelines"] / feature / f"{from_version}.yaml"
    dst_pipeline = paths["pipelines"] / feature / f"{to_version}.yaml"
    if not src_pipeline.exists():
        typer.echo(f"❌ Source pipeline not found: {src_pipeline}", err=True)
        sys.exit(1)
    if dst_pipeline.exists():
        typer.echo(f"⚠️  Target pipeline already exists: {dst_pipeline}", err=True)
        if not typer.confirm("Overwrite?"):
            sys.exit(1)
    shutil.copy2(src_pipeline, dst_pipeline)
    typer.echo(f"✓ Copied pipeline: {from_version} → {to_version}")

    # Copy dataset
    src_dataset = paths["datasets"] / feature / f"golden.{from_version}.jsonl"
    dst_dataset = paths["datasets"] / feature / f"golden.{to_version}.jsonl"
    if not src_dataset.exists():
        typer.echo(f"⚠️  Source dataset not found: {src_dataset} (skipping)", err=True)
    else:
        if dst_dataset.exists():
            typer.echo(f"⚠️  Target dataset already exists: {dst_dataset}", err=True)
            if not typer.confirm("Overwrite?"):
                sys.exit(1)
        shutil.copy2(src_dataset, dst_dataset)
        typer.echo(f"✓ Copied dataset: {from_version} → {to_version}")

    typer.echo(f"\n✓ Version bump complete: {from_version} → {to_version}")
    typer.echo("\nNext steps:")
    typer.echo(f"  1. Edit {dst_prompt} and {dst_pipeline} as needed")
    typer.echo(f"  2. Run: mle-eval run --feature {feature} --candidate {to_version}")


@app.command()
def promote(
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    candidate: str = typer.Option(..., "--candidate", "-c", help="Candidate version to promote"),
    to_mode: str = typer.Option("canary", "--to", help="Target mode: canary or full"),
    apply: bool = typer.Option(False, "--apply", help="Actually apply changes (dry-run by default)"),
    skip_eval: bool = typer.Option(False, "--skip-eval", help="Skip offline eval check (not recommended)"),
) -> None:
    """
    Promote a candidate version through the deployment pipeline.

    Runs offline eval, then advances rollout if gates pass.
    This is a convenience wrapper around mle-eval and mle-rollout.
    """
    import subprocess  # noqa: PLC0415

    typer.echo(f"🚀 Promoting {feature} candidate={candidate} to {to_mode}")

    # Step 1: Run offline eval
    if not skip_eval:
        typer.echo("\n📊 Step 1: Running offline evaluation...")
        eval_result = subprocess.run(
            ["uv", "run", "mle-eval", "run", "--feature", feature, "--candidate", candidate],
            capture_output=True,
            text=True,
            check=False,
        )
        typer.echo(eval_result.stdout)
        if eval_result.stderr:
            typer.echo(eval_result.stderr, err=True)

        if eval_result.returncode != 0:
            typer.echo("\n❌ Offline eval failed. Cannot promote.", err=True)
            typer.echo("Fix issues and re-run eval before promoting.", err=True)
            sys.exit(1)
        typer.echo("✓ Offline eval passed")
    else:
        typer.echo("⚠️  Skipping offline eval (--skip-eval)")

    # Step 2: Advance rollout
    typer.echo("\n📈 Step 2: Advancing rollout...")
    advance_cmd = ["uv", "run", "mle-rollout", "advance", "--feature", feature, "--to", to_mode]
    if apply:
        advance_cmd.append("--apply")

    advance_result = subprocess.run(advance_cmd, capture_output=True, text=True, check=False)
    typer.echo(advance_result.stdout)
    if advance_result.stderr:
        typer.echo(advance_result.stderr, err=True)

    if advance_result.returncode != 0:
        typer.echo("\n❌ Rollout advance failed.", err=True)
        sys.exit(1)

    if apply:
        typer.echo(f"\n✓ Promotion complete: {feature} candidate={candidate} → {to_mode}")
    else:
        typer.echo("\n⚠️  DRY RUN: Use --apply to actually promote")


def main() -> None:
    """Entry point for mle-feature CLI."""
    app(prog_name="mle-feature")


if __name__ == "__main__":
    main()
