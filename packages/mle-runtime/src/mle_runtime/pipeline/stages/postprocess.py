"""Pipeline stages for postprocessing the output."""

from __future__ import annotations


def postprocess(state: dict) -> None:
    """Postprocess the output."""

    bundle = state["bundle"]
    policy = bundle.policy
    raw = state.get("raw_output") or ""

    flags: list[str] = state.setdefault("safety_flags", [])

    banned = policy.get("banned_phrases", [])

    for phrase in banned:
        if phrase and phrase.lower() in raw.lower():
            flags.append(f"banned_phrase:{phrase}")

    max_chars = policy.get("max_output_chars")
    if isinstance(max_chars, int) and max_chars > 0 and len(raw) > max_chars:
        flags.append("truncated:max_output_chars")
        raw = raw[:max_chars]

    state["output_text"] = raw
