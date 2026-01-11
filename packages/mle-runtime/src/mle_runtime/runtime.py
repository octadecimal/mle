"""Runtime for invoking features."""

from __future__ import annotations

import logging
import uuid

from mle_contracts.feature_request import FeatureRequest, FeatureResponse, Metadata
from mle_registry.loader import FeatureBundle, RegistryPaths, load_feature_bundle, load_rollout
from mle_runtime.pipeline.engine import run_stages
from mle_runtime.pipeline.stages.invoke import invoke_model
from mle_runtime.pipeline.stages.observe import observe
from mle_runtime.pipeline.stages.postprocess import postprocess
from mle_runtime.pipeline.stages.prompt import render_prompt
from mle_runtime.pipeline.stages.validate import validate_input
from mle_runtime.routing import get_shadow_version, select_served_version

try:
    from mle_eval.shadow_analysis import compute_regression, compute_violations
    from mle_eval.shadow_storage import write_shadow_record
except ImportError:
    # mle-eval is optional
    compute_violations = None
    compute_regression = None
    write_shadow_record = None

try:
    from mle_rollout.promotion import require_eval_passed
except ImportError:
    # mle-rollout is optional
    require_eval_passed = None

logger = logging.getLogger(__name__)

STAGES = {
    "validate_input": validate_input,
    "render_prompt": render_prompt,
    "invoke_model": invoke_model,
    "postprocess": postprocess,
    "observe": observe,
}


def invoke_feature(
    *,
    bundle: FeatureBundle,
    request: FeatureRequest,
    rollout_mode: str | None = None,
    served_version: str | None = None,
    shadow_version: str | None = None,
) -> FeatureResponse:
    """
    Execute a feature pipeline with the given bundle and request, returning the response.

    Args:
        bundle: Feature bundle to execute
        request: Feature request
        rollout_mode: Rollout mode (full/shadow/canary) for metadata
        served_version: Version that was served (for metadata)
        shadow_version: Version that was shadowed (for metadata)
    """
    trace_id = str(uuid.uuid4())

    state: dict = {
        "bundle": bundle,
        "request": request,
        "safety_flags": [],
        "timings_ms": {},
    }

    stage_names = bundle.pipeline.get("stages", [])
    if not isinstance(stage_names, list) or not all(isinstance(name, str) for name in stage_names):
        raise ValueError("pipeline.yaml must contain 'stages' as a list of strings")

    run_stages(stage_names, STAGES, state)

    md = Metadata(
        trace_id=trace_id,
        feature=bundle.feature,
        pipeline_version=bundle.version,
        prompt_version=bundle.version,
        policy_name=bundle.policy_name,
        policy_version=bundle.policy_version,
        model_id="stub",
        rollout_mode=rollout_mode,
        served_version=served_version,
        shadow_version=shadow_version,
    )

    return FeatureResponse(
        output_text=state.get("output_text") or "",
        safety_flags=state["safety_flags"] or [],
        metadata=md,
    )


def invoke_active_feature(
    *,
    paths: RegistryPaths,
    feature: str,
    request: FeatureRequest,
    policy_name: str = "default",
    policy_version: str = "v1",
) -> FeatureResponse:
    """
    Invoke feature with automatic rollout routing.

    This is the "paved path" entry point that resolves rollouts internally.
    """
    # Load rollout config
    try:
        rollout = load_rollout(paths, feature)
    except Exception as e:
        # If no rollout config, fall back to baseline-only mode
        logger.warning(f"No rollout config for {feature}, using baseline-only mode: {e}")
        baseline_bundle = load_feature_bundle(
            paths,
            feature=feature,
            version="v1",  # Default to v1 if no rollout
            policy_name=policy_name,
            policy_version=policy_version,
        )
        return invoke_feature(
            bundle=baseline_bundle,
            request=request,
            rollout_mode="full",
            served_version=baseline_bundle.version,
        )

    mode = rollout["mode"]
    member_id = request.member_id

    # Promotion guard: check eval passed for candidate if in shadow/canary mode
    if mode in ("shadow", "canary") and require_eval_passed:
        candidate_version = rollout.get("candidate")
        if candidate_version:
            try:
                require_eval_passed(feature, candidate_version)
            except RuntimeError as e:
                logger.warning(f"Promotion guard failed: {e}. Proceeding anyway (guard is advisory).")

    # Select served version
    served_version = select_served_version(rollout, member_id)

    # Load served bundle
    served_bundle = load_feature_bundle(
        paths,
        feature=feature,
        version=served_version,
        policy_name=policy_name,
        policy_version=policy_version,
    )

    # Execute served bundle
    served_response = invoke_feature(
        bundle=served_bundle,
        request=request,
        rollout_mode=mode,
        served_version=served_version,
    )

    # Handle shadow execution
    shadow_version = get_shadow_version(rollout)
    if shadow_version and shadow_version != served_version:
        try:
            shadow_bundle = load_feature_bundle(
                paths,
                feature=feature,
                version=shadow_version,
                policy_name=policy_name,
                policy_version=policy_version,
            )
            # Execute shadow (don't fail if shadow fails)
            try:
                shadow_response = invoke_feature(
                    bundle=shadow_bundle,
                    request=request,
                    rollout_mode=mode,
                    served_version=served_version,
                    shadow_version=shadow_version,
                )
                logger.info(
                    f"Shadow execution completed: feature={feature} "
                    f"served={served_version} shadow={shadow_version} "
                    f"trace_id={shadow_response.metadata.trace_id}",
                )
                # Update served response metadata to include shadow version
                served_response.metadata.shadow_version = shadow_version

                # Record shadow diff if analysis available
                if compute_violations and compute_regression and write_shadow_record:
                    try:
                        baseline_format_config = served_bundle.pipeline.get("format")
                        shadow_format_config = shadow_bundle.pipeline.get("format")

                        baseline_violations = compute_violations(served_response, baseline_format_config)
                        shadow_violations = compute_violations(shadow_response, shadow_format_config)
                        has_regression = compute_regression(baseline_violations, shadow_violations)

                        from datetime import UTC, datetime

                        write_shadow_record(
                            feature=feature,
                            trace_id=served_response.metadata.trace_id,
                            member_id=request.member_id,
                            timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                            served_version=served_version,
                            shadow_version=shadow_version,
                            baseline_violations=baseline_violations,
                            shadow_violations=shadow_violations,
                            regression=has_regression,
                            output_lengths={
                                "baseline": len(served_response.output_text),
                                "shadow": len(shadow_response.output_text),
                            },
                        )
                    except Exception as e:
                        logger.warning(f"Failed to record shadow diff: {e}")
            except Exception as e:
                logger.warning(
                    f"Shadow execution failed (non-blocking): feature={feature} "
                    f"shadow={shadow_version} error={e}",
                )
        except Exception as e:
            logger.warning(f"Failed to load shadow bundle: {e}")

    return served_response
