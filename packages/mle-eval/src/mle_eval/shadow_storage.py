"""Storage utilities for shadow run records."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from mle_eval.storage import find_repo_root


def hash_member_id(member_id: str | None) -> str | None:
    """
    Hash member_id for privacy.

    Returns None if input is None, otherwise returns SHA256 hash (first 16 chars).
    """
    if member_id is None:
        return None
    return hashlib.sha256(member_id.encode()).hexdigest()[:16]


def write_shadow_record(
    feature: str,
    trace_id: str,
    member_id: str | None,
    timestamp: str,
    served_version: str,
    shadow_version: str,
    baseline_violations: dict[str, int],
    shadow_violations: dict[str, int],
    regression: bool,
    output_lengths: dict[str, int] | None = None,
) -> Path:
    """
    Write a shadow record to disk as JSONL.

    Args:
        feature: Feature name
        trace_id: Trace ID for correlation
        member_id: Member ID (or None)
        timestamp: ISO timestamp
        served_version: Version that was served
        shadow_version: Version that was shadow-executed
        baseline_violations: Dict of violation counts for baseline (e.g., {"policy": 0, "format": 1})
        shadow_violations: Dict of violation counts for shadow
        regression: Whether shadow has more violations than baseline
        output_lengths: Optional dict with "baseline" and "shadow" output lengths

    Returns:
        Path to the written file
    """
    root = find_repo_root()
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = root / "results" / "shadow" / feature
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / f"{date_str}.jsonl"

    record = {
        "trace_id": trace_id,
        "member_id": hash_member_id(member_id),  # Hash for privacy
        "timestamp": timestamp,
        "served_version": served_version,
        "shadow_version": shadow_version,
        "baseline_violations": baseline_violations,
        "shadow_violations": shadow_violations,
        "regression": regression,
    }

    if output_lengths:
        record["output_lengths"] = output_lengths

    # Append as JSONL
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return path


def read_shadow_records(feature: str, date: str) -> list[dict]:
    """
    Read shadow records for a feature and date.

    Args:
        feature: Feature name
        date: Date in YYYY-MM-DD format

    Returns:
        List of shadow records
    """
    root = find_repo_root()
    path = root / "results" / "shadow" / feature / f"{date}.jsonl"

    if not path.exists():
        return []

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip invalid lines
                continue

    return records
