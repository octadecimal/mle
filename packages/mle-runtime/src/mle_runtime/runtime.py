"""Runtime for invoking features."""

from __future__ import annotations

import uuid

from mle_contracts.feature_request import FeatureRequest, FeatureResponse, Metadata
from mle_registry.loader import FeatureBundle
from mle_runtime.pipeline.engine import run_stages
from mle_runtime.pipeline.stages.invoke import invoke_model
from mle_runtime.pipeline.stages.observe import observe
from mle_runtime.pipeline.stages.postprocess import postprocess
from mle_runtime.pipeline.stages.prompt import render_prompt
from mle_runtime.pipeline.stages.validate import validate_input

STAGES = {
    "validate_input": validate_input,
    "render_prompt": render_prompt,
    "invoke_model": invoke_model,
    "postprocess": postprocess,
    "observe": observe,
}


def invoke_feature(*, bundle: FeatureBundle, request: FeatureRequest) -> FeatureResponse:
    """Execute a feature pipeline with the given bundle and request, returning the response."""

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
    )

    return FeatureResponse(
        output_text=state.get("output_text") or "",
        safety_flags=state["safety_flags"] or [],
        metadata=md,
    )
