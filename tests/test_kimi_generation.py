from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
import sqlite3
from threading import Barrier
from types import SimpleNamespace

import pytest
import requests
import yaml

from singlish.data.generate import candidate_from, load_json, run_generation, validate_planned_coverage
from singlish.data.grid import (
    GLOSSED_GROUPS, GLOSSES, INTERNAL_AUDIENCES, LANGUAGES, LOCALES, MAIN_SINGLISH, REGISTER_GUIDE,
    PILOT_PREFIX_COUNTS, build_jobs, context_for, singlish_output, feature_inventory,
)
from singlish.data.kimi import KimiClient, retry_after
from singlish.utils.run import PROJECT_ROOT


COVERAGE = yaml.safe_load((PROJECT_ROOT / "configs/data/sft_coverage.yaml").read_text())
BASE_MESSAGES = [
    {"role": "user", "content": "Could you thank my colleague?"},
    {"role": "assistant", "content": "Thank you for your help."},
]


def response_body(messages, *, fenced=False, reason="stop"):
    content = json.dumps({"messages": messages})
    if fenced:
        content = '```json\n' + content + '\n```'
    return json.dumps({
        "choices": [{"finish_reason": reason, "message": {"content": content, "reasoning_content": ""}}],
        "usage": {"total_tokens": 80},
    })


def test_contexts_and_quota_rounding():
    spike = build_jobs(COVERAGE, "spike", 42)
    assert Counter(job["mix"] for job in spike) == {"singlish": 6, "formal_en": 3, "neighbour": 15}
    assert next(job for job in spike if job["task"] == "conversation")["turns"] == 2
    for job in spike:
        context = context_for(job)
        if job["mix"] == "neighbour":
            assert LANGUAGES[job["language"]] in context
        elif job["task"] == "formal":
            assert job["audience"] in context
        else:
            assert job["domain"] in context
            if job.get("speaker_relationship"):
                assert job["speaker_relationship"] in context
    assert any("particle" in context_for(job) and "contextual cue" in context_for(job) for job in spike)

    pilot = build_jobs(COVERAGE, "pilot", 42)
    assert pilot == build_jobs(COVERAGE, "pilot", 42)
    assert len(pilot) == 2217
    assert Counter(job["task"] for job in pilot[:400]) == PILOT_PREFIX_COUNTS
    main = build_jobs(COVERAGE, "main", 42)
    assert len(main) == 13300
    validate_planned_coverage(pilot, COVERAGE)
    validate_planned_coverage(main, COVERAGE)
    assert Counter(job["task"] for job in main if job["mix"] == "singlish") == MAIN_SINGLISH


def test_every_lexical_and_pragmatic_feature_has_a_gloss():
    for feature in feature_inventory(COVERAGE):
        if feature["group"] in GLOSSED_GROUPS:
            assert feature["item"] in GLOSSES


def test_briefs_pin_feature_meaning_register_and_locale():
    jobs = build_jobs(COVERAGE, "pilot", 42)
    for job in jobs:
        context = context_for(job)
        if job["mix"] == "singlish":
            assert "Locale: Singapore." in context
            features = job["features"]
            if features[0].get("subgroup") == "particle_free":
                assert "create particle-free Singlish" in context
            else:
                assert f"Primary feature (generation objective): use {features[0]['item']!r}" in context
            for feature in features[1:]:
                assert f"Optional feature: {feature['item']!r}" in context
            for feature in features:
                if not feature["function"] and feature["item"] in GLOSSES:
                    assert GLOSSES[feature["item"]] in context
            if singlish_output(job["task"], job["subtype"]):
                assert REGISTER_GUIDE[job["register"]] in context
        elif job["mix"] == "neighbour":
            assert f"Locale: {LOCALES[job['language']]}." in context
    assert LOCALES["Mandarin"] == LOCALES["Tamil"] == "Singapore"


def test_memos_only_go_to_internal_audiences():
    formal = [job for job in build_jobs(COVERAGE, "main", 42) if job["mix"] == "formal_en"]
    memos = [job for job in formal if job["document"] == "memo"]
    assert memos and all(job["audience"] in INTERNAL_AUDIENCES for job in memos)


def test_bare_fenced_and_truncated_completions():
    job = {"id": "test-1", "turns": 1, "subtype": "rewrite"}
    for fenced in (False, True):
        record, reason = candidate_from(response_body(BASE_MESSAGES, fenced=fenced), job, "kimi-k3", "test")
        assert reason is None and record["messages"][-1]["reasoning_content"] == ""
    assert candidate_from(response_body(BASE_MESSAGES, reason="length"), job, "kimi-k3", "test")[0] is None
    assert candidate_from("broken JSON", job, "kimi-k3", "test")[0] is None
    assert candidate_from(response_body(BASE_MESSAGES), job | {"turns": 2}, "kimi-k3", "test")[0] is None


LEAK_JOB = {
    "id": "leak-1", "mix": "singlish", "turns": 1, "subtype": "en_paragraph_to_singlish",
    "features": [
        {"group": "less_common_particle", "item": "hah", "function": "marking surprise or asking for confirmation"},
        {"group": "mandarin", "item": "suan le", "function": None},
    ],
}


def test_quoted_feature_is_deferred_to_contextual_judgement():
    # Sonnet, compare run row 5: justifies omitting a feature the user never mentioned.
    messages = [
        {"role": "user", "content": "Can you rewrite this paragraph in light Singlish? It's from a supervisor to staff."},
        {"role": "assistant", "content": (
            "Thanks for being so careful with the packing, hah? "
            "I also left out \"suan le\" because the supervisor isn't dropping the matter."
        )},
    ]
    record, reason = candidate_from(response_body(messages), LEAK_JOB, "sonnet", "test")
    assert record is not None and reason is None


def test_rejects_user_message_copying_the_register_definition():
    # Both models, compare run rows 1 and 5.
    for leaked in (
        "Feature assignments are private.",
        "The register definition is for you, not the user.",
    ):
        messages = [
            {"role": "user", "content": f"Rewrite this for my brother in Singlish. {leaked} Message: see you at six."},
            {"role": "assistant", "content": "See you at six, okay?"},
        ]
        record, reason = candidate_from(response_body(messages), LEAK_JOB, "kimi-k3", "test")
        assert record is None and "register definition" in reason


def test_unquoted_feature_use_and_user_quoted_features_still_pass():
    job = LEAK_JOB | {"features": [{"group": "mandarin", "item": "mafan", "function": None}]}
    for messages in (
        [{"role": "user", "content": "Rewrite this in medium Singlish for my brother."},
         {"role": "assistant", "content": "Don't anyhow ask them along, later mafan."}],
        [{"role": "user", "content": "What does \"mafan\" mean here?"},
         {"role": "assistant", "content": "Here \"mafan\" means troublesome."}],
    ):
        record, reason = candidate_from(response_body(messages), job, "kimi-k3", "test")
        assert reason is None, reason


def test_briefs_keep_register_definition_and_features_private():
    for job in build_jobs(COVERAGE, "spike", 42):
        context = context_for(job)
        assert "Put the requested register in the user's instructions." not in context
        if job.get("features"):
            assert "Feature assignments are private." in context


def test_shared_limiter_honors_retry_after_and_worker_spacing(monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "kimi-k3")
    calls = []

    def post(session, endpoint, *, json, timeout, allow_redirects):
        assert session.headers["x-api-key"] == "test-key"
        assert endpoint.endswith("/v1/chat/completions")
        assert not allow_redirects and json["reasoning_effort"] == "low"
        calls.append(endpoint)
        code = 429 if len(calls) == 1 else 200
        return SimpleNamespace(status_code=code, text="{}", headers={"Retry-After": "30"} if code == 429 else {})

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr("singlish.data.kimi.monotonic", lambda: now[0])
    monkeypatch.setattr("singlish.data.kimi.uniform", lambda *_: 1)
    now = [100]
    client = KimiClient({"max_tokens": 4000, "requests_per_minute": 30})
    waits = []

    def advance(seconds):
        now[0] += seconds
        waits.append(seconds)
        return False

    monkeypatch.setattr(client.stop, "wait", advance)
    assert client.complete("system", "user") == "{}"
    assert now[0] == 130 and client.rate_limits == 1 and client.retries == 1
    assert client.complete("system", "user") == "{}"
    assert now[0] == 132 and len(calls) == 3 and waits
    assert retry_after(format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30))) >= 28
    client.close()


def test_checkpoint_resume_and_manifest_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "kimi-k3")
    workers = Barrier(2, timeout=5)

    raw = json.loads(response_body(BASE_MESSAGES * 2))
    raw["choices"][0]["message"]["reasoning_content"] = "Teacher planned the example."

    sent_system_prompts = []

    def parallel_post(*_, **kwargs):
        messages = kwargs["json"]["messages"]
        sent_system_prompts.append(messages[0]["content"])
        workers.wait()
        result = raw if messages[0]["content"] == "test" else {
            "choices": [{"finish_reason": "stop", "message": {
                "content": "Thank you for your help.", "reasoning_content": "Task-specific answer reasoning."
            }}], "usage": {"total_tokens": 20},
        }
        return SimpleNamespace(status_code=200, text=json.dumps(result), headers={})

    monkeypatch.setattr(requests.Session, "post", parallel_post)
    config = {
        "output_root": str(tmp_path), "seed": 42, "workers": 2, "max_tokens": 4000,
        "requests_per_minute": 60000, "prompts": {"teacher": "test.jinja"},
    }
    jobs = [job | {"turns": 2} for job in build_jobs(COVERAGE, "spike", 42)[:2]]
    args = SimpleNamespace(run_id="test-resume")
    run_dir = tmp_path / args.run_id / "kimi"
    for expected in (6, 0):
        client = KimiClient(config)
        try:
            assert run_generation(args, config, COVERAGE, "spike", jobs, client, "test", "style") == 0
        finally:
            client.close()
        report = load_json(run_dir / "report.json")
        assert report["attempts_this_invocation"] == expected
        assert report["generator_reasoning_effort"] == "low"
        for line in (run_dir / "candidates.jsonl").read_text().splitlines():
            candidate = json.loads(line)
            assert "reasoning_content" not in candidate
            assert "generator_reasoning_content" not in candidate
            assert candidate["reasoning_effort"] == "low"
            assert candidate["system_prompt"] == "test"
            assistant_turns = [message for message in candidate["messages"] if message["role"] == "assistant"]
            assert [message["reasoning_content"] for message in assistant_turns] == [
                "Task-specific answer reasoning.", "Task-specific answer reasoning."
            ]
    assert sent_system_prompts.count("test") == 2 and len(sent_system_prompts) == 6
    rows = (run_dir / "candidates.jsonl").read_text().splitlines()
    assert len(rows) == 2 and len({json.loads(row)["id"] for row in rows}) == 2
    with sqlite3.connect(run_dir / "checkpoint.sqlite3") as conn:
        assert conn.execute("SELECT count(*) FROM outcomes").fetchone()[0] == 2
    client = KimiClient(config)
    try:
        with pytest.raises(ValueError, match="manifest differs"):
            run_generation(args, config, COVERAGE, "spike", jobs, client, "updated test", "style")
    finally:
        client.close()


def test_provisional_coverage_does_not_block_generation():
    validate_planned_coverage(build_jobs(COVERAGE, "spike", 42), COVERAGE)
    job = build_jobs(COVERAGE, "spike", 42)[0]
    job["features"] = []
    with pytest.raises(ValueError, match="one primary"):
        validate_planned_coverage([job], COVERAGE)


@pytest.mark.parametrize("mode", ["spike", "pilot", "main"])
def test_partial_checkpoint_survives_a_gateway_failure(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "kimi-k3")
    response = SimpleNamespace(status_code=200, text=response_body(BASE_MESSAGES), headers={})
    answer = SimpleNamespace(status_code=200, text=json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"content": "Thank you.", "reasoning_content": "Answer the actual request."}}]
    }), headers={})
    replies = iter([response, answer, SimpleNamespace(status_code=401, json=lambda: {}), response, answer])
    monkeypatch.setattr(requests.Session, "post", lambda *_, **kw: next(replies))
    config = {
        "output_root": str(tmp_path), "seed": 42, "workers": 1, "max_tokens": 4000,
        "requests_per_minute": 60000, "prompts": {"teacher": "test.jinja"},
    }
    jobs = build_jobs(COVERAGE, "spike", 42)[:2]
    args = SimpleNamespace(run_id="test-partial")
    run_dir = tmp_path / args.run_id / "kimi"
    first = KimiClient(config)
    try:
        with pytest.raises(ValueError, match="HTTP 401"):
            run_generation(args, config, COVERAGE, mode, jobs, first, "test", "style")
    finally:
        first.close()
    saved = (run_dir / "candidates.jsonl").read_text()
    assert len(saved.splitlines()) == 1

    second = KimiClient(config)
    try:
        assert run_generation(args, config, COVERAGE, mode, jobs, second, "test", "style") == 0
        assert second.attempts == 2
    finally:
        second.close()
    assert (run_dir / "candidates.jsonl").read_text().startswith(saved)


@pytest.mark.parametrize("flag", ["--draft-exemplars", "--exemplars", "--review-file"])
def test_removed_flags_fail_before_client_creation(flag, monkeypatch):
    from singlish.data import generate

    def unexpected_client(*args):
        pytest.fail("Removed flags must fail before creating an API client")

    monkeypatch.setattr(generate, "KimiClient", unexpected_client)
    with pytest.raises(SystemExit) as exc:
        generate.main(["--config", "configs/data/gen_sft.yaml", flag])
    assert exc.value.code == 2


def test_draft_mode_is_no_longer_supported():
    with pytest.raises(ValueError, match="Unknown generation mode"):
        build_jobs(COVERAGE, "draft", 42)


@pytest.mark.parametrize("mode", ["pilot", "main"])
def test_profiles_validate_without_exemplars(mode, monkeypatch, capsys):
    from singlish.data import generate

    def unexpected_client(*args):
        pytest.fail("Check mode must not create an API client")

    monkeypatch.setattr(generate, "KimiClient", unexpected_client)
    assert generate.main(["--config", "configs/data/gen_sft.yaml", "--profile", mode, "--check"]) == 0
    assert f"{2217 if mode == 'pilot' else 13300} jobs" in capsys.readouterr().out


@pytest.mark.parametrize("mode, expected", [("pilot", 2217), ("main", 13300)])
def test_full_generation_without_review_gate(tmp_path, monkeypatch, mode, expected):
    from threading import Event
    from singlish.data import generate

    client = SimpleNamespace(
        model="test", endpoint="https://example.invalid", reasoning_effort="low",
        attempts=0, retries=0, rate_limits=0, stop=Event(),
    )
    config = {
        "output_root": str(tmp_path), "seed": 42, "workers": 3,
        "max_tokens": 4000, "prompts": {"teacher": "test.jinja"},
    }
    jobs = build_jobs(COVERAGE, mode, 42)
    args = SimpleNamespace(run_id=mode)
    seen = []

    def completed_job(job, client, prompts, prompt_version, checkpoint=None):
        seen.append(job["id"])
        return "ok", response_body(BASE_MESSAGES), {**job, "messages": BASE_MESSAGES}, None

    monkeypatch.setattr(generate, "run_job", completed_job)
    assert run_generation(args, config, COVERAGE, mode, jobs, client, "test", "style") == 0
    run_dir = tmp_path / mode / "kimi"
    assert len(seen) == len(set(seen)) == expected
    assert len((run_dir / "candidates.jsonl").read_text().splitlines()) == expected
    assert {path.name for path in run_dir.iterdir()} == {
        ".lock", "manifest.json", "checkpoint.sqlite3", "candidates.jsonl", "report.json",
    }
    manifest = load_json(run_dir / "manifest.json")
    assert "exemplars_sha256" not in manifest

    # A repeated invocation resumes without regenerating completed jobs.
    seen.clear()
    assert run_generation(args, config, COVERAGE, mode, jobs, client, "test", "style") == 0
    assert not seen

    # Historical exemplar-bearing manifests remain incompatible.
    manifest["exemplars_sha256"] = "historical"
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest differs"):
        run_generation(args, config, COVERAGE, mode, jobs, client, "test", "style")
    assert not seen
