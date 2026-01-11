"""Pipeline stages for rendering the prompt template."""

from __future__ import annotations

from jinja2 import Template


def render_prompt(state: dict) -> None:
    """Render the prompt template."""

    bundle = state["bundle"]
    req = state["request"]

    tmpl = Template(bundle.prompt)
    state["prompt"] = tmpl.render(
        member_id=req.member_id,
        surface=req.surface,
        locale=req.locale,
        input_text=req.input_text,
        context=req.context,
    )
