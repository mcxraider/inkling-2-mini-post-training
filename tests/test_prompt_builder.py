from collections import Counter
from itertools import product
import re
import shutil

import pytest
import yaml

from singlish.data.grid import build_jobs, singlish_input, singlish_output
from singlish.data.prompt_builder import (
    AUTHOR_DIR, ENVIRONMENT, POOL_SIZE, STUB, SINGLISH_AUTHOR_SYSTEM, VERBATIM_USER, PromptBuilder,
    context, described, expected_pools, pool_key, required_token,
)
from singlish.utils.run import PROJECT_ROOT


COVERAGE = yaml.safe_load((PROJECT_ROOT / "configs/data/sft_coverage.yaml").read_text())
STYLE = (PROJECT_ROOT / "prompts/style_guide.md").read_text()
ROOT = PROJECT_ROOT / "prompts/distill"
BUILDER = PromptBuilder(ROOT, STYLE, 42)
# The user's fixed system prompt for Singlish author calls; it must stay verbatim.
SINGLISH_AUTHOR_PROMPT = """You are a native Singaporean fluent in authentic, everyday Singlish.
Convert the given English sentences into natural Singlish while preserving their original meaning, tone and intent.
Guidelines:
Use natural Singlish grammar, sentence structures and local vocabulary.
Use discourse particles (lah, leh, lor, meh, hor, sia) only where contextually appropriate.
Vary the intensity between light, moderate and heavy Singlish.
Avoid exaggerated or stereotypical Singlish.
Not every sentence requires slang or discourse particles.
Examples:
English: Have you eaten yet?
Singlish: Eat already or not?
English: Why didn't you tell me earlier?
Singlish: Eh, why never tell me earlier?
English: I'll go there later.
Singlish: Later then I go.
English: Is this possible?
Singlish: Like that can ah?
English: There's no need to rush.
Singlish: No need so kancheong.
English: Why didn't you invite me?
Singlish: Wah, bo jio sia.
English: I don't think we can finish this today.
Singlish: Today confirm cannot finish one.
English: Are you sure it's that expensive?
Singlish: So expensive meh?
English: I'm embarrassed to ask him again.
Singlish: Paiseh to ask him again leh.
English: If you don't want to go, that's fine.
Singlish: Don't want go then never mind lor.
English: I haven't decided yet.
Singlish: Haven't decide yet.
English: You should have told me before I left.
Singlish: You should've told me before I leave mah.
Generate sentences that sound like spontaneous conversations between Singaporeans, rather than standard English artificially modified with Singlish particles.
"""


def first_jobs(mode="pilot"):
    examples = {}
    for job in build_jobs(COVERAGE, mode, 42):
        examples.setdefault(pool_key(job), job)
    return examples


def test_every_subtype_has_five_system_and_five_user_templates():
    assert set(BUILDER.pools) == set(expected_pools())
    for key, pool in BUILDER.pools.items():
        assert len(pool["system"]) == POOL_SIZE
        assert len(pool["user"]) in {POOL_SIZE, len(VERBATIM_USER)}, key
    assert {pool_key(job) for job in build_jobs(COVERAGE, "main", 42)} == set(expected_pools())


def test_pool_metadata_matches_the_job_plan():
    for key, job in first_jobs("main").items():
        meta = BUILDER.meta[key]
        assert meta["singlish"] == (job["mix"] == "singlish" and singlish_output(job["task"], job["subtype"])), key
        assert (meta["input"] == "singlish") == singlish_input(job), key
        if job["mix"] == "singlish":
            assert meta["feature_in"] in {"input", "output"}, key
        else:
            assert meta["feature_in"] == "none", key
    assert [key for key, meta in BUILDER.meta.items() if meta["input"] == "none"] == ["singlish/dual_register/side_by_side"]


def test_all_combinations_render_for_every_subtype():
    for key, job in first_jobs().items():
        meta = BUILDER.meta[key]
        content = STUB["content"] if meta["input"] != "none" else None
        question = STUB["question"] if meta["input"] == "passage_question" else None
        values = context(job, BUILDER.style_guide, meta, content, question)
        shared = BUILDER.shared.render(values).strip()
        for system, user in product(BUILDER.pools[key]["system"], BUILDER.pools[key]["user"]):
            rendered_system = system.render(values | {"shared": shared})
            rendered_user = user.render(values)
            assert shared in rendered_system
            assert STUB["content"] not in rendered_system
            assert rendered_user.strip() and "None" not in rendered_user, (key, rendered_user)
            if content:
                assert content in rendered_user


def test_sampling_is_deterministic_per_seed_and_job():
    job = build_jobs(COVERAGE, "spike", 42)[0]
    assert BUILDER.build_author(job) == PromptBuilder(ROOT, STYLE, 42).build_author(job)
    assert BUILDER.build(job, "text") == PromptBuilder(ROOT, STYLE, 42).build(job, "text")
    picks = {PromptBuilder(ROOT, STYLE, seed).templates(job)["system"] for seed in range(30)}
    assert len(picks) > 1
    # Retries sample a fresh author template; the distillation templates never move.
    assert len({BUILDER.build_author(job, attempt)[2]["user"] for attempt in range(10)}) > 1
    assert BUILDER.build(job, "one")[2] == BUILDER.build(job, "two")[2] == BUILDER.templates(job)


def test_every_template_gets_used_across_the_pilot():
    used = {}
    for job in build_jobs(COVERAGE, "pilot", 42):
        chosen = BUILDER.templates(job)
        pool = used.setdefault(pool_key(job), {"system": Counter(), "user": Counter()})
        pool["system"][chosen["system"]] += 1
        pool["user"][chosen["user"]] += 1
    for key, pool in used.items():
        # The spike-sized formal pools have too few pilot jobs to guarantee full coverage.
        if sum(pool["system"].values()) >= 40:
            assert set(pool["system"]) == set(range(POOL_SIZE)), key
            assert set(pool["user"]) == set(range(len(BUILDER.pools[key]["user"]))), key


def test_singlish_author_calls_use_the_fixed_system_prompt():
    assert (ROOT / AUTHOR_DIR / SINGLISH_AUTHOR_SYSTEM).read_text() == SINGLISH_AUTHOR_PROMPT
    for key, job in first_jobs().items():
        authored = BUILDER.build_author(job)
        if BUILDER.meta[key]["input"] == "singlish":
            assert authored[0] == SINGLISH_AUTHOR_PROMPT.strip()
            assert "Singlish" in authored[1], (key, authored[1])
        elif authored:
            assert authored[0] != SINGLISH_AUTHOR_PROMPT.strip() and "Output only" in authored[0] or "JSON" in authored[0]
        else:
            assert key == "singlish/dual_register/side_by_side"


def test_features_go_where_the_pool_says():
    for job in build_jobs(COVERAGE, "pilot", 42)[:600]:
        meta = BUILDER.pool(job)
        system, _, _ = BUILDER.build_stub(job)
        feature = (job.get("features") or [None])[0]
        if feature is None:
            continue
        authored = BUILDER.build_author(job)
        if meta["feature_in"] == "output":
            assert "Linguistic focus" in system and "must" in system
            assert authored is None or "It must" not in authored[1]
        else:
            # The input carries the feature; the training system prompt never gives the answer away.
            assert "Linguistic focus" not in system
            assert "It must" in authored[1] or "particles" in authored[1]


def test_feature_tokens_and_descriptions():
    feature = lambda group, item, subgroup="x", function=None: {"group": group, "item": item, "subgroup": subgroup, "function": function}
    assert required_token(feature("discourse_particles", "leh")) == "leh"
    assert required_token(feature("verb_constructions", "kena plus verb or noun")) == "kena"
    assert required_token(feature("aspect_time", "never meaning did not")) == "never"
    assert required_token(feature("degree_reduplication", "so ... for what")) == "for what"
    assert required_token(feature("grammar_syntax", "dropped copula")) is None
    assert required_token(feature("pragmatics", "sarcasm")) is None
    assert described(feature("verb_constructions", "keep meaning put away")) == '"keep" meaning put away'
    assert described(feature("discourse_particles", "leh", function="softening")) == '"leh" (softening)'


def test_pools_must_have_exactly_five_templates(tmp_path):
    shutil.copytree(ROOT, tmp_path / "distill")
    path = tmp_path / "distill/singlish/en2sg/rewrite.yaml"
    pool = yaml.safe_load(path.read_text())
    pool["user"] = pool["user"][:4]
    path.write_text(yaml.safe_dump(pool))
    with pytest.raises(ValueError, match="exactly 5"):
        PromptBuilder(tmp_path / "distill", STYLE, 42)


@pytest.mark.parametrize("change, message", [
    (lambda pool: pool.update(kind="essay"), "kind must be"),
    (lambda pool: pool["user"].__setitem__(0, "Rewrite my message in Singlish."), "content"),
    (lambda pool: pool.pop("author"), "author brief"),
    (lambda pool: pool["user"].__setitem__(0, "About {{ setting }}: {{ content }}"), "drop setting"),
    (lambda pool: pool["system"].__setitem__(0, "Rewrite {{ content }}. {{ shared }}"), "never contain"),
])
def test_pool_metadata_is_validated(tmp_path, change, message):
    shutil.copytree(ROOT, tmp_path / "distill")
    path = tmp_path / "distill/singlish/en2sg/rewrite.yaml"
    pool = yaml.safe_load(path.read_text())
    change(pool)
    path.write_text(yaml.safe_dump(pool))
    with pytest.raises(ValueError, match=message):
        PromptBuilder(tmp_path / "distill", STYLE, 42)


def test_supplied_sources_replace_the_author_call_only_in_their_language():
    spike = build_jobs(COVERAGE, "spike", 42)
    literal = next(job for job in spike if job["subtype"] == "literal") | {"id": "s", "source_text": "Tomorrow then say lah.", "input_source": "human_authored"}
    assert not BUILDER.needs_author(literal) and BUILDER.build_author(literal) is None
    assert "Tomorrow then say lah." in BUILDER.build(literal)[1]
    translate = next(job for job in spike if job["subtype"] == "en_to_target") | {"id": "t", "source_text": "Meet at six.", "input_source": "public_dataset"}
    assert "Meet at six." in BUILDER.build(translate)[1]
    reverse = next(job for job in spike if job["subtype"] == "target_to_en") | {"id": "r", "source_text": "Meet at six.", "input_source": "public_dataset"}
    with pytest.raises(ValueError, match="cannot take a supplied"):
        BUILDER.build(reverse)
    with pytest.raises(ValueError, match="needs authored or supplied"):
        BUILDER.build(next(job for job in spike if job["subtype"] == "rewrite"))


def test_indefinite_article_filter():
    render = lambda noun: ENVIRONMENT.from_string("{{ x | indefinite }}").render(x=noun)
    assert render("email") == "an email" and render("memo") == "a memo" and render("Indonesian") == "an Indonesian"


def output_job(subtype, item, group="local_vocabulary", subgroup="vocabulary", function=None):
    job = next(job for job in build_jobs(COVERAGE, "pilot", 42) if job["subtype"] == subtype)
    return job | {"id": f"hook-{subtype}", "features": [{"group": group, "subgroup": subgroup, "item": item, "function": function}]}


def test_english_drafts_carry_the_idea_an_output_feature_expresses():
    # Without this hook the teacher must invent content to fit the word in.
    _, author_user, _ = BUILDER.build_author(output_job("rewrite", "atas"))
    assert "posh, high-class or snobbish" in author_user
    assert '"atas"' in author_user and "Do not use" in author_user
    _, author_user, _ = BUILDER.build_author(output_job("rewrite", "leh", "discourse_particles", "common_particle", "mild objection"))
    assert "mild objection" in author_user
    _, author_user, _ = BUILDER.build_author(output_job("en_paragraph_to_singlish", "last time meaning previously", "aspect_time", "time_aspect"))
    assert "previously" in author_user


def test_features_that_fit_any_text_add_no_hook():
    for item, group, subgroup in (
        ("dropped copula", "grammar_syntax", "sentence_structure"),
        ("Singlish grammar or vocabulary with no particles", "grammar_syntax", "particle_free"),
        ("lah", "discourse_particles", "common_particle"),
    ):
        _, author_user, _ = BUILDER.build_author(output_job("rewrite", item, group, subgroup))
        assert "Somewhere in the text" not in author_user


def test_output_features_never_ask_for_new_content():
    system, _, _ = BUILDER.build_stub(output_job("rewrite", "atas"))
    assert "already says" in system and "never add" in system


def test_translate_system_templates_never_ask_for_notes():
    # The answer-format spec forbids notes in translations; a template asking for them
    # contradicts it (spike-04 job 11 was rejected for exactly this).
    for key in expected_pools():
        pool = yaml.safe_load((ROOT / f"{key}.yaml").read_text())
        if pool["kind"] != "translate":
            continue
        for index, template in enumerate(pool["system"]):
            assert not re.search(r"(?i)\bnot(?:e|es|ing)\b", template), f"{key} system {index}"
