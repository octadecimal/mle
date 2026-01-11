"""Pipeline stages for validating input data."""

from __future__ import annotations

def validate_input(state: dict) -> None:
    """Validate the input data."""
    req = state["request"]
    if not req.input_text or not req.input_text.strip():
        raise ValueError("input_text must be non-empty") 
