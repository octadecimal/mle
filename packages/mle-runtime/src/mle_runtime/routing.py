"""Routing logic for rollout modes (full/shadow/canary)."""

from __future__ import annotations

import hashlib
from typing import Any


def bucket(member_id: str | None, salt: str = "") -> int:
    """
    Deterministic bucketing function.

    Returns an integer 0-99 based on member_id and salt.
    """
    if member_id is None:
        member_id = ""
    key = f"{salt}:{member_id}".encode()
    hash_bytes = hashlib.md5(key).digest()
    # Use first byte to get 0-255, then mod 100 to get 0-99
    return int(hash_bytes[0]) % 100


def select_served_version(
    rollout: dict[str, Any],
    member_id: str | None,
) -> str:
    """
    Select which version to serve based on rollout config and member_id.

    Returns 'baseline' or 'candidate'.
    """
    mode = rollout["mode"]
    baseline = rollout["baseline"]

    if mode == "full":
        return baseline

    if mode == "shadow":
        # Shadow always serves baseline
        return baseline

    if mode == "canary":
        candidate = rollout["candidate"]
        canary_percent = rollout["canary_percent"]
        bucket_value = bucket(member_id, salt=rollout.get("feature", ""))
        if bucket_value < canary_percent:
            return candidate
        return baseline

    raise ValueError(f"Unknown rollout mode: {mode}")


def should_run_shadow(rollout: dict[str, Any]) -> bool:
    """Check if shadow execution should run."""
    return rollout["mode"] == "shadow"


def get_shadow_version(rollout: dict[str, Any]) -> str | None:
    """Get shadow version if shadow mode is enabled."""
    if rollout["mode"] == "shadow":
        return rollout["candidate"]
    return None
