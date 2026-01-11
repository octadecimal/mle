"""Storage utilities for eval run records."""

from __future__ import annotations

import json
from pathlib import Path


def find_repo_root() -> Path:
    """Find the repository root by looking for the registry directory."""
    p = Path.cwd().resolve()
    for _ in range(10):
        if (p / "registry").exists():
            return p
        p = p.parent
    raise RuntimeError("Could not locate repo root (registry/ not found). Run from repo root.")


def write_record(record: dict) -> Path:
    """Write an eval run record to disk as JSON."""
    root = find_repo_root()
    out_dir = root / "results" / "eval_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / f"{record['run_id']}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path
