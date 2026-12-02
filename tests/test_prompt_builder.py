from collections import Counter
from itertools import product
import shutil

import pytest
import yaml

from singlish.data.grid import build_jobs
from singlish.data.prompt_builder import ENVIRONMENT, POOL_SIZE, PromptBuilder, context, expected_pools, pool_key
from singlish.utils.run import PROJECT_ROOT


COVERAGE = yaml.safe_load((PROJECT_ROOT / "configs/data/sft_coverage.yaml").read_text())
STYLE = (PROJECT_ROOT / "prompts/style_guide.md").read_text()
ROOT = PROJECT_ROOT / "prompts/distill"


def test_every_subtype_has_five_system_and_five_user_templates():
    builder = PromptBuilder(ROOT, STYLE, 42)
    assert set(builder.pools) == set(expected_pools())
    for pool in builder.pools.values():
        assert len(pool["system"]) == len(pool["user"]) == POOL_SIZE
    jobs = build_jobs(COVERAGE, "main", 42)
    assert {pool_key(job) for job in jobs} == set(expected_pools())


def test_all_twenty_five_combinations_render_for_every_subtype():
    builder = PromptBuilder(ROOT, STYLE, 42)
    examples = {}
    for job in build_jobs(COVERAGE, "pilot", 42):
        examples.setdefault(pool_key(job), job)
    for key, job in examples.items():
        values = context(job, builder.style_guide)
        shared = builder.shared.render(values).strip()
        for system, user in product(builder.pools[key]["system"], builder.pools[key]["user"]):
            rendered_system = system.render(values | {"shared": shared})
            rendered_user = user.render(values)
            assert shared in rendered_system
            assert rendered_user.strip() and "None" not in rendered_user, (key, rendered_user)


def test_sampling_is_deterministic_per_seed_and_job():
    job = build_jobs(COVERAGE, "spike", 42)[0]
    first = PromptBuilder(ROOT, STYLE, 42)
    assert first.build(job) == PromptBuilder(ROOT, STYLE, 42).build(job)
    picks = {PromptBuilder(ROOT, STYLE, seed).build(job)[2]["system"] for seed in range(30)}
    assert len(picks) > 1


def test_every_template_gets_used_across_the_pilot():
    builder = PromptBuilder(ROOT, STYLE, 42)
    used = {}
    for job in build_jobs(COVERAGE, "pilot", 42):
        _, _, chosen = builder.build(job)
        pool = used.setdefault(pool_key(job), {"system": Counter(), "user": Counter()})
        pool["system"][chosen["system"]] += 1
        pool["user"][chosen["user"]] += 1
    for key, pool in used.items():
        # The spike-sized formal pools have too few pilot jobs to guarantee full coverage.
        if sum(pool["system"].values()) >= 40:
            assert set(pool["system"]) == set(pool["user"]) == set(range(POOL_SIZE)), key


def test_pools_must_have_exactly_five_templates(tmp_path):
    shutil.copytree(ROOT, tmp_path / "distill")
    path = tmp_path / "distill/singlish/en2sg/rewrite.yaml"
    pool = yaml.safe_load(path.read_text())
    pool["user"] = pool["user"][:4]
    path.write_text(yaml.safe_dump(pool))
    with pytest.raises(ValueError, match="exactly 5"):
        PromptBuilder(tmp_path / "distill", STYLE, 42)


def test_jobs_with_sources_need_a_source_template():
    builder = PromptBuilder(ROOT, STYLE, 42)
    neighbour = next(job for job in build_jobs(COVERAGE, "spike", 42) if job["subtype"] == "target_to_en")
    with pytest.raises(ValueError, match="cannot take a supplied source"):
        builder.build(neighbour | {"source_text": "Reference sentence."})
    translate = next(job for job in build_jobs(COVERAGE, "spike", 42) if job["subtype"] == "en_to_target")
    _, user, chosen = builder.build(translate | {"source_text": "Meet at six."})
    assert "Meet at six." in user and chosen["user_field"] == "user_with_source"


def test_indefinite_article_filter():
    render = lambda noun: ENVIRONMENT.from_string("{{ x | indefinite }}").render(x=noun)
    assert render("email") == "an email" and render("memo") == "a memo"
