"""Render every main-plan prompt (author and distillation) and reject slot-fill grammar slips."""

import re

import pytest
import yaml

from singlish.data.grid import build_jobs
from singlish.data.prompt_builder import PromptBuilder, pool_key
from singlish.utils.run import PROJECT_ROOT


COVERAGE = yaml.safe_load((PROJECT_ROOT / "configs/data/sft_coverage.yaml").read_text())
STYLE = (PROJECT_ROOT / "prompts/style_guide.md").read_text()
# Quoted feature items ("play play", "jalan jalan") may legitimately repeat a word.
QUOTED = re.compile(r'"[^"\n]*"')
RULES = {
    "a before a vowel sound": re.compile(r"\b[Aa] (?!one\b|us[aeu]|uni|Euro)[aeiouAEIOU]\w"),
    "an before a consonant sound": re.compile(r"\b[Aa]n (?!hour|honest|MRT|NS\b)[b-df-hj-np-tv-zB-DF-HJ-NP-TV-Z]\w"),
    "doubled word": re.compile(r"\b(\w+) \1\b", re.IGNORECASE),
    "length phrase after a comma": re.compile(r", (?:short, just|a few sentences|a full paragraph)"),
    "double space": re.compile(r"\S  +\S"),
    "indented line": re.compile(r"^[ \t]+\S", re.MULTILINE),
    "space before punctuation": re.compile(r" [.,;:!?](?:\s|$)"),
    "lowercase sentence start": re.compile(r"(?<![.\d])[.!?] [a-z]"),
    # trim_blocks eats the newline after a line-final block tag, gluing two sentences.
    "missing space after a sentence": re.compile(r"[a-z)\]][.!?][A-Z]"),
    "leftover template syntax": re.compile(r"\{\{|\{%|%\}|\}\}"),
    "rendered None": re.compile(r"\bNone\b"),
    "empty parentheses": re.compile(r"\(\s*\)"),
}


def problems(text):
    found = []
    for name, rule in RULES.items():
        target = QUOTED.sub('""', text) if name == "doubled word" else text
        for match in rule.finditer(target):
            found.append((name, target[max(0, match.start() - 40):match.end() + 40]))
    return found


@pytest.fixture(scope="module")
def renders():
    builder = PromptBuilder(PROJECT_ROOT / "prompts/distill", STYLE, 42)
    rendered = []
    for job in build_jobs(COVERAGE, "main", 42):
        key = pool_key(job)
        if builder.needs_author(job):
            for attempt in range(2):
                system, user, _ = builder.build_author(job, attempt)
                rendered += [(key, "author system", system), (key, "author user", user)]
        system, user, _ = builder.build_stub(job)
        rendered += [(key, "system", system), (key, "user", user)]
    for key, job in {pool_key(job): job for job in build_jobs(COVERAGE, "main", 42)}.items():
        rendered.append((key, "answer format", builder.answer_format(job)))
    return rendered


def test_every_main_plan_prompt_is_clean(renders):
    failures = {}
    for key, field, text in renders:
        for name, excerpt in problems(text):
            failures.setdefault((key, field, name), excerpt)
    assert not failures, "\n".join(f"{key} [{field}] {name}: …{excerpt}…" for (key, field, name), excerpt in sorted(failures.items()))


def test_lint_rules_catch_known_slips():
    assert problems("Translate it into a Indonesian message.")
    assert problems("I need to offer help with with my friend.")
    assert problems("Write it, a full paragraph long.")
    assert problems("The situation: lunch.\n    In light Singlish, write it.")
    assert problems("The situation: returning something borrowed.Make it heavy Singlish.")
    assert not problems('It must use "see see", the way a real speaker would.')
