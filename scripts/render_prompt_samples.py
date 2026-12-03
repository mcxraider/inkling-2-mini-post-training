"""Render every distillation and author template for human review.

Writes reports/prompt_samples.md: for each pool, one render per system template and per user
template, plus the 5x5 system x user pairing grid (each cell shows the opening of the pair).
Call-2 renders use the fixed stub input; author renders use the pool's first pilot job.
"""

import argparse
from pathlib import Path

import yaml

from singlish.data.answer_format import with_output_block
from singlish.data.grid import build_jobs
from singlish.data.prompt_builder import STUB, PromptBuilder, context, pool_key
from singlish.utils.run import PROJECT_ROOT


def opening(text, limit=70):
    line = " ".join(text.split())
    return (line[:limit] + "…") if len(line) > limit else line


def fenced(text):
    return f"```text\n{text.strip()}\n```\n"


def render_pool(builder, key, job):
    meta = builder.meta[key]
    content = STUB["content"] if meta["input"] != "none" else None
    question = STUB["question"] if meta["input"] == "passage_question" else None
    values = context(job, builder.style_guide, meta, content, question)
    shared = builder.shared.render(values).strip()
    systems = [template.render(values | {"shared": shared}).strip() for template in builder.pools[key]["system"]]
    users = [template.render(values).strip() for template in builder.pools[key]["user"]]
    flow = "one call" if meta["input"] == "none" else f"two calls (author writes {meta['input']} input)"
    lines = [
        f"## {key}\n",
        f"kind `{meta['kind']}`, input `{meta['input']}`, feature in `{meta['feature_in']}`, "
        f"Singlish output `{meta['singlish']}`: {flow}.\n",
    ]
    if builder.needs_author(job):
        attempts = {builder.build_author(job, attempt)[2]["user"]: attempt for attempt in range(25)}
        lines.append("### Author call (call 1, not trained on)\n")
        system, _, _ = builder.build_author(job, 0)
        lines += ["System:\n", fenced(system)]
        for index in sorted(attempts):
            _, user, _ = builder.build_author(job, attempts[index])
            lines += [f"User template {index}:\n", fenced(user)]
    lines.append("### Distillation call (call 2, trained on)\n")
    for index, system in enumerate(systems):
        lines += [f"System template {index}:\n", fenced(system)]
    for index, user in enumerate(users):
        lines += [f"User template {index}:\n", fenced(user)]
    lines += [
        "Answer-format spec (appended to every system prompt sent to Kimi):\n", fenced(builder.answer_format(job)),
        "Saved user turn (template 0; OUTPUT_BLOCK is appended after the call):\n", fenced(with_output_block(users[0])),
    ]
    lines.append("Pairing grid (opening of system / user):\n")
    lines.append("| system \\ user | " + " | ".join(str(index) for index in range(len(users))) + " |")
    lines.append("|---" * (len(users) + 1) + "|")
    for index, system in enumerate(systems):
        # The shared block dominates every system render; show what precedes it.
        head = system.split(shared)[0] or system
        cells = [f"{opening(head, 40)} / {opening(user, 40)}".replace("|", "\\|") for user in users]
        lines.append(f"| {index} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/data/gen_sft.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports/prompt_samples.md")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    coverage = yaml.safe_load((PROJECT_ROOT / config["coverage"]).read_text(encoding="utf-8"))
    style_guide = (PROJECT_ROOT / config["style_guide"]).read_text(encoding="utf-8")
    builder = PromptBuilder(PROJECT_ROOT / config["prompt_pools"], style_guide, config["seed"])
    examples = {}
    for job in build_jobs(coverage, "pilot", config["seed"]):
        examples.setdefault(pool_key(job), job)
    sections = [render_pool(builder, key, examples[key]) for key in sorted(examples)]
    header = f"# Prompt samples\n\nPrompt pools version `{builder.version}`. Call-2 input stub: {STUB['content']!r}.\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(header + "\n" + "\n".join(sections), encoding="utf-8")
    print(f"Wrote {len(sections)} pools to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
