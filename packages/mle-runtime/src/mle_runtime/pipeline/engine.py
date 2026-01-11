"""Pipeline execution engine for running stages with timing."""

from __future__ import annotations


import time
from typing import Callable


class PipelineError(RuntimeError):
    """Exception raised for pipeline execution errors."""


StageFn = Callable[[dict], None]


def run_stages(stage_names: list[str], stage_registry: dict[str, StageFn], state: dict) -> dict:
    """Execute pipeline stages in order, recording timing for each stage."""
    timings = state.setdefault("timings_ms", {})

    for name in stage_names:
        fn = stage_registry.get(name)
        if fn is None:
            raise PipelineError(f"Unknown stage '{name}'. Known: {sorted(stage_registry.keys())}")
        
        t0 = time.perf_counter()
        fn(state)

        t1 = time.perf_counter()
        timings[name] = (t1 - t0) * 1000.0
    
    if "output_text" not in state:
        raise PipelineError("Pipeline completed without producing output_text")
    
    return state