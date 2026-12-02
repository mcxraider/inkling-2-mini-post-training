"""Prompt rendering for the planned Kimi generation stage."""

from pathlib import Path

from jinja2 import Environment, StrictUndefined


def render_prompt(template: Path, **context: str) -> str:
    environment = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
    return environment.from_string(template.read_text(encoding="utf-8")).render(context)
