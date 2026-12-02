from pathlib import Path

import pytest
from jinja2 import UndefinedError

from singlish.data.generate import render_prompt
from singlish.data.schema import validate_chat_example


def test_chat_input_accepts_system_and_alternating_turns():
    messages = [
        {"role": "system", "content": "Match the speaker's register."},
        {"role": "user", "content": "Can or not?"},
        {"role": "assistant", "content": "Can."},
        {"role": "user", "content": "Today?"},
        {"role": "assistant", "content": "Tomorrow better."},
    ]
    validate_chat_example({"id": "multi-turn", "messages": messages})
    with pytest.raises(ValueError, match="turn pairs"):
        validate_chat_example({"id": "unfinished", "messages": messages[:-1]})


def test_generation_template_requires_context():
    template = Path(__file__).resolve().parents[1] / "prompts/generation/en2sg.jinja"
    rendered = render_prompt(template, style_guide="Preserve intent.", text="Can you come?")
    assert "Can you come?" in rendered
    assert "Preserve intent." in rendered
    with pytest.raises(UndefinedError):
        render_prompt(template, text="Can you come?")
