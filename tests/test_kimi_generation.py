from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from hashlib import sha256
import json
import sqlite3
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
import requests
import yaml

from singlish.data.generate import SourceRegistry, load_json, run_generation, run_job, validate_planned_coverage
from singlish.data.grid import (
    GLOSSED_GROUPS, GLOSSES, INTERNAL_AUDIENCES, LANGUAGES, LOCALES, MAIN_SINGLISH, REGISTER_GUIDE,
    REGISTER_GUIDE_PHRASES, PILOT_PREFIX_COUNTS, build_jobs, singlish_output, feature_inventory,
)
from singlish.data.kimi import ChatClient, gateway_limiter, retry_after
from singlish.data.answer_format import ANSWER_FORMAT_VERSION, OUTPUT_BLOCK, strip_output_block
from singlish.data.generate import answer_json, clarify_only, task_answer
from singlish.data.prompt_builder import PromptBuilder, primary_feature, required_token
from singlish.data.shards import candidate_files
from singlish.utils.run import PROJECT_ROOT
from distill_fakes import MODELS, FakeClient, answer_body, answer_text, author_body, fake_author, gateway_reply


COVERAGE = yaml.safe_load((PROJECT_ROOT / "configs/data/sft_coverage.yaml").read_text())
STYLE = (PROJECT_ROOT / "prompts/style_guide.md").read_text()
BUILDER = PromptBuilder(PROJECT_ROOT / "prompts/distill", STYLE, 42)
BASE_MESSAGES = [
    {"role": "user", "content": "Could you thank my colleague?"},
    {"role": "assistant", "content": "Thank you for your help.", "reasoning_content": "Thank them briefly."},
]


def answer(text="Thank you for your help.", **kwargs):
    """A client whose every reply is the same fixed completion body."""
    return FakeClient(lambda system, user: answer_body(text, **kwargs))


def first(subtype, mode="pilot", where=lambda job: True):
    return next(job for job in build_jobs(COVERAGE, mode, 42) if job["subtype"] == subtype and where(job)) | {"id": subtype}


def test_contexts_and_quota_rounding():
    spike = build_jobs(COVERAGE, "spike", 42)
    assert Counter(job["mix"] for job in spike) == {"singlish": 6, "formal_en": 3, "neighbour": 15}
    assert all(job["turns"] == 1 for job in spike)
    for job in spike:
        system, user, _ = BUILDER.build_stub(job)
        author_system, author_user, _ = BUILDER.build_author(job) or ("", "", None)
        if job["subtype"] == "target_to_en":
            assert LANGUAGES[job["language"]] not in system
        elif job["mix"] == "neighbour":
            assert LANGUAGES[job["language"]] in system
        elif job["task"] == "formal":
            assert job["audience"] in user + author_user
        else:
            # Input pools describe the scenario to the author; the user then just brings the text.
            assert job["setting"] in (author_user if BUILDER.needs_author(job) else user)

    pilot = build_jobs(COVERAGE, "pilot", 42)
    assert pilot == build_jobs(COVERAGE, "pilot", 42)
    assert len(pilot) == 2217
    assert all(job["turns"] == 1 for job in pilot)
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


def test_prompts_pin_feature_meaning_register_and_locale():
    for job in build_jobs(COVERAGE, "pilot", 42):
        meta = BUILDER.pool(job)
        system, user, _ = BUILDER.build_stub(job)
        if job["mix"] == "singlish":
            assert "Locale: Singapore." in system
            feature = primary_feature(job)
            # Output features are a system-prompt goal; input features are the author's job.
            text = system if meta["feature_in"] == "output" else BUILDER.build_author(job)[1]
            if feature.get("subgroup") == "particle_free":
                assert "particle-free" in text or "no discourse particles" in text
            else:
                token = required_token(feature)
                assert (f'"{token}"' if token else feature["item"]) in text
                meaning = feature["function"] or GLOSSES.get(feature["item"])
                if meaning:
                    assert meaning in text
            if meta["singlish"]:
                assert REGISTER_GUIDE[job["register"]] in system
        elif job["mix"] == "neighbour":
            assert f"Locale: {LOCALES[job['language']]}." in system
    assert LOCALES["Mandarin"] == LOCALES["Tamil"] == "Singapore"


def test_user_messages_keep_register_definitions_and_quiet_features_private():
    for job in build_jobs(COVERAGE, "pilot", 42):
        _, user, _ = BUILDER.build_stub(job)
        assert not any(phrase in user.lower() for phrase in REGISTER_GUIDE_PHRASES)
        if job["register"] in REGISTER_GUIDE:
            assert REGISTER_GUIDE[job["register"]] not in user
        if job["mix"] == "singlish" and job["subtype"] not in {"particle_function", "expression_in_context", "implied_meaning"}:
            assert "Linguistic focus" not in user


def test_memos_only_go_to_internal_audiences():
    formal = [job for job in build_jobs(COVERAGE, "main", 42) if job["mix"] == "formal_en"]
    memos = [job for job in formal if job["document"] == "memo"]
    assert memos and all(job["audience"] in INTERNAL_AUDIENCES for job in memos)


def test_two_call_flow_trains_only_on_the_distillation_call():
    job = first("rewrite", "spike")
    author_prompt = BUILDER.build_author(job)
    client, author = FakeClient(), fake_author()
    status, _, candidate, reason = run_job(job, client, BUILDER, "test", author=author)
    assert (status, reason) == ("ok", None)
    assert author.sent == [author_prompt[:2]]
    source = candidate["source_generation"]
    prompts = BUILDER.build(job, source["text"])
    # Kimi gets the answer-format spec in its system prompt; the user message goes as-is.
    sent_system = prompts[0] + "\n\n" + BUILDER.answer_format(job)
    assert client.sent == [(sent_system, prompts[1])]
    assert source["text"] in prompts[1] and source["model"] == "author-test" and source["reasoning_effort"] == "low"
    assert source["attempts"] == 1 and source["template"] == author_prompt[2]["user"]
    assert [m["role"] for m in candidate["messages"]] == ["system", "user", "assistant"]
    # The saved user turn carries OUTPUT_BLOCK so the fine-tuned model sees why it formats.
    assert [m["content"] for m in candidate["messages"][:2]] == [sent_system, prompts[1] + "\n\n" + OUTPUT_BLOCK]
    assert candidate["answer_format"] == ANSWER_FORMAT_VERSION
    # The author prompt is scaffolding and never reaches the trained messages.
    trained = json.dumps(candidate["messages"])
    assert author_prompt[1] not in trained and json.dumps(author_prompt[0])[1:-1] not in trained
    assert candidate["messages"][2]["reasoning_content"] == "Answer the actual request."
    assert candidate["prompt_templates"] == prompts[2] == BUILDER.templates(job)
    assert candidate["generation_stage"] == "distilled" and candidate["input_source"] == "teacher_authored"


def test_one_call_pool_makes_exactly_one_call():
    job = first("side_by_side")
    assert not BUILDER.needs_author(job)
    client, author = FakeClient(), fake_author()
    status, _, candidate, _ = run_job(job, client, BUILDER, "t", author=author)
    system, user, _ = BUILDER.build(job)
    assert status == "ok" and author.sent == [] and client.sent == [(system + "\n\n" + BUILDER.answer_format(job), user)]
    assert candidate["source_generation"] is None and candidate["input_source"] == "synthetic"


def test_approved_source_skips_the_author_call():
    job = first("literal", "spike") | {"source_text": "Tomorrow then say lah.", "input_source": "human_authored"}
    client, author = FakeClient(), fake_author()
    assert run_job(job, client, BUILDER, "t", author=author)[0] == "ok"
    assert author.sent == [] and "Tomorrow then say lah." in client.sent[0][1]


def test_author_gate_retries_with_a_new_template_then_gives_up():
    job = first("rewrite", "spike")
    replies = iter(["Here is the English text you asked for.", None])

    def flaky(system, user):
        bad = next(replies, None)
        return author_body(system, user) if bad is None else json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": bad}}]})

    author = FakeClient(flaky, reasoning_effort="low")
    status, _, candidate, _ = run_job(job, FakeClient(), BUILDER, "t", author=author)
    assert status == "ok" and candidate["source_generation"]["attempts"] == 2
    assert author.sent[0] == BUILDER.build_author(job, 0)[:2] and author.sent[1] == BUILDER.build_author(job, 1)[:2]

    never = FakeClient(lambda system, user: json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "Sure! " + user}}]}), reasoning_effort="low")
    client = FakeClient()
    status, _, candidate, reason = run_job(job, client, BUILDER, "t", author=never)
    assert status == "rejected" and candidate is None and reason.startswith("Author gate")
    assert len(never.sent) == 3 and client.sent == []


def test_author_gate_enforces_input_features_and_run_wide_uniqueness():
    job = first("particle_function", where=lambda j: required_token(primary_feature(j)) is not None)
    token = required_token(primary_feature(job))
    missing = FakeClient(lambda system, user: json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "Tomorrow after work we meet at the usual place near the station and settle the rest."}}]}), reasoning_effort="low")
    status, _, _, reason = run_job(job, FakeClient(), BUILDER, "t", author=missing)
    assert status == "rejected" and f'does not contain "{token}"' in reason

    registry = SourceRegistry()
    fixed = lambda system, user: json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": f"Tomorrow after work we meet at the usual place near the station {token}, then settle the rest."}}]})
    assert run_job(job, FakeClient(), BUILDER, "t", author=FakeClient(fixed, reasoning_effort="low"), registry=registry)[0] == "ok"
    other = job | {"id": "another job"}
    status, _, _, reason = run_job(other, FakeClient(), BUILDER, "t", author=FakeClient(fixed, reasoning_effort="low"), registry=registry)
    assert status == "rejected" and "duplicates" in reason


def test_output_features_and_clarify_only_replies_are_rejected():
    job = first("rewrite", where=lambda j: required_token(primary_feature(j)) is not None)
    token = required_token(primary_feature(job))
    status, _, candidate, reason = run_job(job, answer("We meet at the station after work."), BUILDER, "t", author=fake_author())
    assert status == "rejected" and f'"{token}"' in reason
    status, _, candidate, _ = run_job(job, FakeClient(), BUILDER, "t", author=fake_author())
    assert status == "ok" and candidate["feature_realised"] == "pass"
    # Rewrites mirror the user's text, so a closing tag question is legitimate output.
    tagged = FakeClient(lambda system, user: answer_body(answer_text(system, "Eh, if you reach first help me chope a seat") + " can?"))
    status, _, candidate, reason = run_job(job, tagged, BUILDER, "t", author=fake_author())
    assert status == "ok", reason
    # Replying pools still reject a reply that only asks a question back.
    reply_job = first("singlish_reply")
    status, _, _, reason = run_job(reply_job, answer("Which day do you mean?"), BUILDER, "t", author=fake_author())
    assert status == "rejected" and "asks a question back" in reason


def test_clarify_only_reads_full_width_question_marks():
    assert not clarify_only("May I ask what today's homework is?", "请问今天的功课是什么？")
    assert clarify_only("你是说哪一天？", "我们明天见面。")
    assert not clarify_only("We meet at the station after work.", "我们明天见面。")


def test_compose_pools_may_write_a_question():
    job = first("side_by_side", where=lambda j: required_token(primary_feature(j)) is not None)
    token = required_token(primary_feature(job))
    text = f"Formal English: Could you clarify where at the station we should meet?\nSinglish: Eh {token}, where we meet ah?"
    question = FakeClient(lambda system, user: answer_body(text))
    status, _, _, reason = run_job(job, question, BUILDER, "t")
    assert not (reason or "").startswith("Reply only asks"), reason


def test_truncated_or_unreasoned_answers_are_rejected():
    job = first("rewrite", "spike")
    for body in (answer_body(reason="length"), answer_body(reasoning=""), "broken JSON"):
        status, _, candidate, _ = run_job(job, FakeClient(lambda s, u, body=body: body), BUILDER, "test", author=fake_author())
        assert status == "rejected" and candidate is None


def test_side_by_side_requires_both_sections():
    job = first("side_by_side")
    assert run_job(job, answer("Just one version."), BUILDER, "t")[0] == "rejected"
    assert run_job(job, FakeClient(), BUILDER, "t")[0] == "ok"


def test_shared_limiter_honors_retry_after_and_worker_spacing(monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "distill-test")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    calls = []

    def post(session, endpoint, *, json, timeout, allow_redirects):
        assert session.headers["x-api-key"] == "test-key"
        assert endpoint.endswith("/v1/chat/completions")
        assert not allow_redirects and json["reasoning_effort"] == "medium"
        calls.append(endpoint)
        code = 429 if len(calls) == 1 else 200
        return SimpleNamespace(status_code=code, text="{}", headers={"Retry-After": "30"} if code == 429 else {})

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr("singlish.data.kimi.monotonic", lambda: now[0])
    monkeypatch.setattr("singlish.data.kimi.uniform", lambda *_: 1)
    now = [100]
    client = ChatClient({"max_tokens": 4000, "requests_per_minute": 30})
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


def test_gateway_limiter_is_shared_across_roles(monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "distill-test")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    starts = []

    def post(session, endpoint, *, json, timeout, allow_redirects):
        starts.append((json["model"], now[0]))
        code = 429 if len(starts) == 1 else 200
        return SimpleNamespace(status_code=code, text="{}", headers={"Retry-After": "30"} if code == 429 else {})

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr("singlish.data.kimi.monotonic", lambda: now[0])
    monkeypatch.setattr("singlish.data.kimi.uniform", lambda *_: 1)
    now = [100]
    config = {"max_tokens": 4000, "requests_per_minute": 60, "models": MODELS}
    limiter = gateway_limiter(config)

    def advance(seconds):
        now[0] += seconds
        return False

    monkeypatch.setattr(limiter.stop, "wait", advance)
    author = ChatClient(config, "author", limiter=limiter)
    distill = ChatClient(config, "distill", limiter=limiter)
    assert author.stop is distill.stop is limiter.stop
    # The author's 429 pauses the gateway, so the next distill call also waits for Retry-After.
    assert author.complete("system", "user") == "{}"
    assert distill.complete("system", "user") == "{}"
    assert distill.complete("system", "user") == "{}"
    assert [model for model, _ in starts] == ["author-test", "author-test", "distill-test", "distill-test"]
    times = [at for _, at in starts]
    assert times[1] - times[0] == 30
    # One budget of 60 requests per minute: starts across roles are one second apart.
    assert times[2] - times[1] == 1 and times[3] - times[2] == 1
    author.close()
    distill.close()


def test_shared_limiter_rejects_per_role_rate_overrides(monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    config = {"max_tokens": 4000, "requests_per_minute": 60,
              "models": MODELS | {"author": MODELS["author"] | {"requests_per_minute": 30}}}
    with pytest.raises(ValueError, match="shared gateway limit"):
        ChatClient(config, "author", limiter=gateway_limiter(config))


def test_roles_pick_their_own_model_and_effort(monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "distill-override")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    config = {"max_tokens": 4000, "requests_per_minute": 30, "models": MODELS | {"author": MODELS["author"] | {"max_tokens": 900}}}
    distill, author = ChatClient(config, "distill"), ChatClient(config, "author")
    try:
        # The model override env var is for the distiller only; it never moves the author.
        assert (distill.model, distill.reasoning_effort, distill.max_tokens) == ("distill-override", "medium", 4000)
        assert (author.model, author.reasoning_effort, author.max_tokens) == ("author-test", "low", 900)
    finally:
        distill.close()
        author.close()
    with pytest.raises(ValueError):
        ChatClient(config, "judge")


def test_model_ids_come_only_from_the_environment(monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    for name in ("AI_PLATFORM_MODEL", "KIMI_MODEL", "AUTHOR_MODEL"):
        monkeypatch.delenv(name, raising=False)
    config = {"max_tokens": 4000, "requests_per_minute": 30, "models": MODELS}
    with pytest.raises(ValueError, match="AUTHOR_MODEL"):
        ChatClient(config, "author")
    with pytest.raises(ValueError, match="KIMI_MODEL"):
        ChatClient(config, "distill")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    with pytest.raises(ValueError, match="in .env"):
        ChatClient({**config, "models": MODELS | {"author": {"model": "pinned", "reasoning_effort": "low"}}}, "author")


def test_committed_config_names_no_model():
    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_sft.yaml").read_text())
    assert all("model" not in spec for spec in config["models"].values())


def test_checkpoint_resume_and_manifest_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_PLATFORM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AI_PLATFORM_API_KEY", "test-key")
    monkeypatch.setenv("AI_PLATFORM_MODEL", "distill-test")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    workers = Barrier(2, timeout=5)

    sent = []

    def parallel_post(*_, **kwargs):
        sent.append(kwargs["json"])
        workers.wait()
        return SimpleNamespace(status_code=200, text=gateway_reply(kwargs["json"]), headers={})

    monkeypatch.setattr(requests.Session, "post", parallel_post)
    config = {
        "output_root": str(tmp_path), "seed": 42, "workers": 2, "max_tokens": 4000,
        "requests_per_minute": 60000, "models": MODELS,
    }
    jobs = build_jobs(COVERAGE, "spike", 42)[:2]
    args = SimpleNamespace(run_id="test-resume")
    run_dir = tmp_path / args.run_id / "kimi"
    for expected in (4, 0):
        client = ChatClient(config, "distill")
        author = ChatClient(config, "author", stop=client.stop)
        try:
            assert run_generation(args, config, COVERAGE, "spike", jobs, client, BUILDER, author) == 0
        finally:
            client.close()
            author.close()
        report = load_json(run_dir / "report.json")
        assert report["attempts_this_invocation"] == expected
        assert report["generator_reasoning_effort"] == "medium"
        for line in candidates_text(run_dir).splitlines():
            candidate = json.loads(line)
            assert "reasoning_content" not in candidate
            assert "generator_reasoning_content" not in candidate
            assert candidate["reasoning_effort"] == "medium"
            assert [m["role"] for m in candidate["messages"]] == ["system", "user", "assistant"]
            assert candidate["messages"][2]["reasoning_content"] == "Task-specific answer reasoning."
            assert candidate["source_generation"]["text"] in candidate["messages"][1]["content"]
        assert report["planned_calls"] == {"author": 2, "distillation": 2}
        assert report["completed_provider_calls"] == {"author": 2, "distillation": 2}
    assert len(sent) == 4 and all([m["role"] for m in payload["messages"]] == ["system", "user"] for payload in sent)
    assert Counter((payload["model"], payload["reasoning_effort"]) for payload in sent) == {
        ("author-test", "low"): 2, ("distill-test", "medium"): 2,
    }
    rows = candidates_text(run_dir).splitlines()
    assert len(rows) == 2 and len({json.loads(row)["id"] for row in rows}) == 2
    with sqlite3.connect(run_dir / "checkpoint.sqlite3") as conn:
        assert conn.execute("SELECT count(*) FROM outcomes").fetchone()[0] == 2
    client = ChatClient(config, "distill")
    author = ChatClient(config, "author", stop=client.stop)
    try:
        with pytest.raises(ValueError, match="manifest differs"):
            run_generation(args, config, COVERAGE, "spike", jobs, client, PromptBuilder(PROJECT_ROOT / "prompts/distill", "updated style", 42), author)
    finally:
        client.close()
        author.close()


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
    monkeypatch.setenv("AI_PLATFORM_MODEL", "distill-test")
    monkeypatch.setenv("AUTHOR_MODEL", "author-test")
    calls = []

    def post(*_, **kwargs):
        calls.append(kwargs["json"]["reasoning_effort"])
        if len(calls) == 3:
            return SimpleNamespace(status_code=401, json=lambda: {})
        return SimpleNamespace(status_code=200, text=gateway_reply(kwargs["json"]), headers={})

    monkeypatch.setattr(requests.Session, "post", post)
    config = {
        "output_root": str(tmp_path), "seed": 42, "workers": 1, "max_tokens": 4000,
        "requests_per_minute": 60000, "models": MODELS,
    }
    jobs = build_jobs(COVERAGE, "spike", 42)[:2]
    args = SimpleNamespace(run_id="test-partial")
    run_dir = tmp_path / args.run_id / "kimi"
    first = ChatClient(config, "distill")
    first_author = ChatClient(config, "author", stop=first.stop)
    try:
        with pytest.raises(ValueError, match="HTTP 401"):
            run_generation(args, config, COVERAGE, mode, jobs, first, BUILDER, first_author)
    finally:
        first.close()
        first_author.close()
    saved = candidates_text(run_dir)
    assert len(saved.splitlines()) == 1

    second = ChatClient(config, "distill")
    second_author = ChatClient(config, "author", stop=second.stop)
    try:
        assert run_generation(args, config, COVERAGE, mode, jobs, second, BUILDER, second_author) == 0
        # Only the interrupted job is redone: its author call, then its answer.
        assert (second_author.attempts, second.attempts) == (1, 1)
    finally:
        second.close()
        second_author.close()
    assert candidates_text(run_dir).startswith(saved)


@pytest.mark.parametrize("flag", ["--draft-exemplars", "--exemplars", "--review-file"])
def test_removed_flags_fail_before_client_creation(flag, monkeypatch):
    from singlish.data import generate

    def unexpected_client(*args):
        pytest.fail("Removed flags must fail before creating an API client")

    monkeypatch.setattr(generate, "ChatClient", unexpected_client)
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

    monkeypatch.setattr(generate, "ChatClient", unexpected_client)
    assert generate.main(["--config", "configs/data/gen_sft.yaml", "--profile", mode, "--check"]) == 0
    out = capsys.readouterr().out
    assert f"{2217 if mode == 'pilot' else 13300} jobs" in out and "author calls" in out


def candidates_text(run_dir):
    return "".join(path.read_text() for path in candidate_files(run_dir))


@pytest.mark.parametrize("mode, expected", [("pilot", 2217), ("main", 13300)])
def test_full_generation_without_review_gate(tmp_path, monkeypatch, mode, expected):
    from singlish.data import generate

    client = SimpleNamespace(
        model="test", endpoint="https://example.invalid", reasoning_effort="medium",
        attempts=0, retries=0, rate_limits=0, stop=Event(),
    )
    author = SimpleNamespace(model="author-test", reasoning_effort="low", attempts=0, retries=0, rate_limits=0, stop=client.stop)
    config = {
        "output_root": str(tmp_path), "seed": 42, "workers": 3,
        "max_tokens": 4000,
    }
    jobs = build_jobs(COVERAGE, mode, 42)
    args = SimpleNamespace(run_id=mode)
    seen = []

    def completed_job(job, client, builder, prompt_version, checkpoint=None, author=None, registry=None):
        seen.append(job["id"])
        return "ok", answer_body(), {**job, "messages": BASE_MESSAGES}, None

    monkeypatch.setattr(generate, "run_job", completed_job)
    assert run_generation(args, config, COVERAGE, mode, jobs, client, BUILDER, author) == 0
    run_dir = tmp_path / mode / "kimi"
    assert len(seen) == len(set(seen)) == expected
    assert len(candidates_text(run_dir).splitlines()) == expected
    assert {path.name for path in run_dir.iterdir()} == {
        ".lock", "manifest.json", "checkpoint.sqlite3", "candidates", "report.json", "progress.json",
    }
    # At most 1000 records per shard: ceil(expected / 1000) shards in total.
    shards = candidate_files(run_dir)
    assert len(shards) == -(-expected // 1000)
    assert [len(path.read_text().splitlines()) for path in shards[:-1]] == [1000] * (len(shards) - 1)
    assert load_json(run_dir / "report.json")["shards"] == {"shard_size": 1000, "count": len(shards), "records": expected}
    manifest = load_json(run_dir / "manifest.json")
    assert "exemplars_sha256" not in manifest

    # A repeated invocation resumes without regenerating completed jobs.
    seen.clear()
    assert run_generation(args, config, COVERAGE, mode, jobs, client, BUILDER, author) == 0
    assert not seen

    # Historical exemplar-bearing manifests remain incompatible.
    manifest["exemplars_sha256"] = "historical"
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest differs"):
        run_generation(args, config, COVERAGE, mode, jobs, client, BUILDER, author)
    assert not seen


def test_author_gate_rejects_english_drafts_that_already_use_the_word():
    from singlish.data.generate import gate_source
    job = first("rewrite") | {"length": "short", "features": [
        {"group": "local_vocabulary", "subgroup": "vocabulary", "item": "atas", "function": None}]}
    meta = BUILDER.pool(job)
    assert gate_source(job, meta, "That new cafe is so atas, everything costs a bomb.") == (
        'authored text already uses the target feature "atas"')
    assert gate_source(job, meta, "That new cafe is so fancy, everything costs a lot.") is None
    # Tokens that are also ordinary English stay allowed in English drafts.
    job["features"] = [{"group": "aspect_time", "subgroup": "time_aspect", "item": "never meaning did not", "function": None}]
    assert gate_source(job, meta, "I never said you could borrow my bike.") is None


def test_neighbour_scenarios_are_varied_per_language():
    pilot = build_jobs(COVERAGE, "pilot", 42)
    neighbour = [job for job in pilot if job["mix"] == "neighbour"]
    assert len({job["setting"] for job in neighbour}) >= 30
    for language in LANGUAGES:
        jobs = [job for job in neighbour if job["language"] == language]
        assert len({job["setting"] for job in jobs}) >= 10
        assert all(job["domain"] in COVERAGE["neighbour_settings"] for job in jobs)
    # Settings name what the writer is doing, so no speech act is layered on top.
    assert all(job.get("speech_act") is None for job in neighbour)
    assert any(job.get("tone") for job in neighbour)
    # The same position in two languages should not repeat one scenario.
    spike = [job for job in build_jobs(COVERAGE, "spike", 42) if job["mix"] == "neighbour"]
    by_setting = Counter(job["setting"] for job in spike)
    assert max(by_setting.values()) <= 2


def test_neighbour_changes_leave_other_jobs_untouched():
    jobs = [job for job in build_jobs(COVERAGE, "pilot", 42) if job["mix"] != "neighbour"]
    # Pinned before neighbour scenarios got their own random stream; Singlish and formal plans must not move.
    digest = sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
    assert digest == "cbd6e46e893cacc672fb2f8c7e98a3689380b36eef0033d99c8690ccc2af8bfb"


def raw_body(content, reasoning="Plan the reply, then format it as the requested JSON object."):
    return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content, "reasoning_content": reasoning}}]})


def test_answers_are_extracted_from_the_json_object():
    assert answer_json('{"answer": "Can lah, see you."}', "translate") == "Can lah, see you."
    assert answer_json('```json\n{"answer": "Line one.\\nLine two."}\n```', "translate") == "Line one.\nLine two."
    # Mentions of the format in reasoning are expected: the saved user turn asks for it.
    answer = task_answer(raw_body('{"answer": "Ok."}'), "translate")
    assert answer == {"role": "assistant", "content": "Ok.", "reasoning_content": "Plan the reply, then format it as the requested JSON object."}


@pytest.mark.parametrize("content, message", [
    ("Can lah, see you.", "not the required JSON object"),
    ('{"answer": "Ok."} Hope this helps!', "not the required JSON object"),
    ('["Ok."]', "not the required JSON object"),
    ('{"answer": "Ok.", "note": "I kept it light."}', 'only a non-empty "answer"'),
    ('{"answer": "   "}', 'only a non-empty "answer"'),
    ('{"answer": 3}', 'only a non-empty "answer"'),
    ('{"answer": "{\\"answer\\": \\"Ok.\\"}"}', "mentions the output format"),
])
def test_answers_outside_the_format_are_rejected(content, message):
    with pytest.raises(ValueError, match=message):
        answer_json(content, "explain")


@pytest.mark.parametrize("answer", [
    "Here's the translation: Boleh tolong beli telur?",
    "Eh, just reminding you ah.\n\nQuick note on what I did:\n- kept it casual",
    "Boleh tolong beli telur?\n\nA couple of notes:\n- awak is casual",
    "Boleh tolong beli telur?\n\n**Alternatives:** Tolong beli telur.",
    "Boleh tolong beli telur?\nLet me know if you want it more formal.",
])
def test_translation_answers_must_be_the_text_alone(answer):
    content = json.dumps({"answer": answer})
    with pytest.raises(ValueError, match="Translation answer contains commentary"):
        answer_json(content, "translate")
    # Explanations are the answer in explain pools.
    assert answer_json(content, "explain") == answer


def test_translations_may_start_like_ordinary_speech():
    for text in ("Sure lah, I come later.", "Okay, see you at 7 then.", "Noted, thanks ah."):
        assert answer_json(json.dumps({"answer": text}), "translate") == text


def test_format_rejections_are_recorded_like_other_rejections():
    job = first("rewrite", "spike")
    status, raw, candidate, reason = run_job(job, FakeClient(lambda s, u: raw_body("Plain text, no JSON.")), BUILDER, "t", author=fake_author())
    assert (status, candidate) == ("rejected", None) and "JSON" in reason


def test_answer_format_spec_matches_the_pool():
    rewrite, explain, pair = first("rewrite"), first("particle_function"), first("side_by_side")
    for job in (rewrite, explain, pair):
        spec = BUILDER.answer_format(job)
        assert OUTPUT_BLOCK in spec and "strictly" in spec
    assert "only the translated or rewritten text" in BUILDER.answer_format(rewrite)
    # Spike-05 job 10 invented a closing sentence; translations must add nothing.
    assert "add nothing that isn't in it" in BUILDER.answer_format(rewrite)
    assert "add nothing that isn't in it" not in BUILDER.answer_format(explain)
    assert "only the translated or rewritten text" not in BUILDER.answer_format(explain)
    assert '"Formal English:"' in BUILDER.answer_format(pair) and '"Formal English:"' not in BUILDER.answer_format(rewrite)


def test_translate_pools_are_not_told_to_add_assumptions():
    # Side-by-side answers must be exactly the two sections; spike-06 added an "Assumption:" line.
    for subtype in ("rewrite", "en_to_target", "side_by_side"):
        system, _, _ = BUILDER.build_stub(first(subtype))
        assert "state one short assumption" not in system and "choose the most natural reading" in system
    system, _, _ = BUILDER.build_stub(first("chat_qa"))
    assert "state one short assumption" in system


def test_physical_task_rule_only_reaches_pools_that_converse():
    # A translation request is not the user asking for an errand; the rule only distracted the reasoning.
    for subtype in ("rewrite", "en_to_target", "target_to_en", "literal"):
        system, _, _ = BUILDER.build_stub(first(subtype))
        assert "physical" not in system
    for subtype in ("chat", "english_reply", "side_by_side"):
        system, _, _ = BUILDER.build_stub(first(subtype))
        assert "never agree to do physical tasks" in system


def test_target_to_en_omits_the_source_language_style_guide():
    # The guide describes how to write the source language; in an into-English prompt Kimi
    # read it as an output rule and kept "lah" in the English translation.
    for language in LANGUAGES:
        job = first("target_to_en", where=lambda job: job["language"] == language)
        system, _, _ = BUILDER.build_stub(job)
        assert LANGUAGES[language] not in system
        author_system, _, _ = BUILDER.build_author(job)
        assert LANGUAGES[language] in author_system
    for subtype in ("en_to_target", "chat", "comprehension"):
        job = first(subtype)
        assert LANGUAGES[job["language"]] in BUILDER.build_stub(job)[0]


def test_output_block_is_safe_to_append_and_strip():
    assert not any(phrase in OUTPUT_BLOCK.lower() for phrase in REGISTER_GUIDE_PHRASES)
    assert strip_output_block("Translate this pls.\n\n" + OUTPUT_BLOCK) == "Translate this pls."
    assert strip_output_block("No block here.") == "No block here."


def test_answer_format_changes_invalidate_cached_answers(tmp_path):
    from singlish.data.generate import StageCheckpoint
    job = first("rewrite", "spike")
    path = tmp_path / "checkpoint.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE stages (job_id TEXT, stage TEXT, input_sha TEXT NOT NULL, raw TEXT, parsed TEXT, PRIMARY KEY(job_id, stage))")
    checkpoint = StageCheckpoint(path)
    assert run_job(job, FakeClient(), BUILDER, "t", checkpoint=checkpoint, author=fake_author())[0] == "ok"
    original = BUILDER.answer_format
    try:
        BUILDER.answer_format = lambda job: original(job) + " Changed."
        status, _, _, reason = run_job(job, FakeClient(), BUILDER, "t", checkpoint=checkpoint, author=fake_author())
        assert status == "rejected" and "Checkpoint stage input changed" in reason
    finally:
        BUILDER.answer_format = original
