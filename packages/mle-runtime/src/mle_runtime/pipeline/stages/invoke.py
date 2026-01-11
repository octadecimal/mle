"""Pipeline stages for invoking the model."""

from __future__ import annotations

import hashlib


def invoke_model(state: dict) -> None:
    """Invoke the model."""
    prompt = state.get("prompt") or ""
    h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
    state["raw_output"] = f"[stub:{h} {prompt[:400]}]"
