"""Pydantic models for feature requests and responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FeatureRequest(BaseModel):
    """
    Request model for feature processing with member context and input.
    """

    member_id: str = Field(..., description="Stable identifier used for the routing/bucketing.")
    surface: Literal["email", "push", "in_app", "help_center"] = "in_app"
    locale: str = "en-US"
    input_text: str
    context: dict[str, Any] = Field(default_factory=dict, description="Contextual information about the request.")


class ArtifactRef(BaseModel):
    """
    Reference to a specific versioned artifact in the registry.
    """

    feature: str
    version: str
    kind: Literal["prompt", "pipeline", "policy", "dataset", "rollout"]


class Metadata(BaseModel):
    """
    Metadata tracking information for feature execution and tracing.
    """

    trace_id: str
    feature: str
    pipeline_version: str
    prompt_version: str
    policy_name: str
    policy_version: str
    model_id: str = "stub"
    rollout_mode: str | None = Field(None, description="Rollout mode: full, shadow, or canary")
    served_version: str | None = Field(None, description="Version that was served to the user")
    shadow_version: str | None = Field(None, description="Version that was shadow-executed (if any)")


class FeatureResponse(BaseModel):
    """
    Response model containing the processed feature output with safety flags and metadata.
    """

    output_text: str
    safety_flags: list[str] = Field(default_factory=list)
    metadata: Metadata
