"""Offline tests for the SEAT + Global-MMLU API benchmark.

The source of truth is a tiny external_eval set built by singlish.data.eval_prepare from fake
Hugging Face files, exactly as ``make eval-ext-set`` builds the real one; model clients are fakes.
"""

import copy
import json
import random
from collections import defaultdict
from types import SimpleNamespace

import pytest
import yaml
from sacrebleu.metrics import CHRF

from singlish.data import eval_prepare as ep
from singlish.eval import multilingual_bench as mb
from singlish.utils.io import read_jsonl

# (singlish reference, english source). Every row is selected: n_samples equals the de-duplicated pool.
SEAT_ROWS = [
    ("having prac at 12pm sia", "having practice at 12pm goodness"),
    ("Change for you liao", "change for you already"),
    ("Lunch jio", "Lunch invite"),
    ("ok", "ok"),
    ("He got nice side also lah", "he has a nice side too"),
    ("I go in liao", "I'm going in now"),
    ("Don't play play", "Don't mess around"),
    ("Wah the queue damn long sia", "Wow the queue is really long"),
    ("Can or not", "Is it possible"),
    ("Later then go lah", "Let's go later then"),
]
MMLU_CATEGORIES = {"STEM": 6, "Humanities": 4, "Other": 4}
MMLU_N = 6


def mmlu_rows(code):
    rows, index = [], 0
    for category, count in MMLU_CATEGORIES.items():
        for _ in range(count):
            rows.append({"sample_id": f"subj{index % 3}/test/{index}", "subject": f"subj{index % 3}",
                         "subject_category": category, "question": f"[{code}] question {index}",
                         "option_a": "1", "option_b": "2", "option_c": "3", "option_d": "4",
                         "answer": "ABCD"[index % 4], "cultural_sensitivity_label": "CA" if index % 2 else "-",
                         "is_annotated": bool(index % 2)})
            index += 1
    if code == "ms":
        rows[0]["answer"] = "B" if rows[0]["answer"] != "B" else "C"  # misaligned: excluded upstream
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def fake_fetch(src):
    def fetch(dataset_id, filename, revision):
        if "seat" in dataset_id:
            rows = [{"singlish": sg, "english": en} for sg, en in SEAT_ROWS]
            rows.append({"singlish": "duplicate lah", "english": SEAT_ROWS[0][1]})  # dropped upstream
            return write_jsonl(src / "seat.jsonl", rows)
        code = filename.split("/")[0]
        return write_jsonl(src / f"mmlu_{code}.jsonl", mmlu_rows(code))
    return fetch


def eval_config():
    config = copy.deepcopy(ep.load_eval_config(mb.PROJECT_ROOT / "configs/eval/external_eval_v1.yaml"))
    config["datasets"]["seat"].update({"n_samples": len(SEAT_ROWS), "length_bins": 2})
    config["datasets"]["global_mmlu"]["n_samples"] = MMLU_N
    return config


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("AI_PLATFORM_BASE_URL", "AI_PLATFORM_API_KEY", "AI_PLATFORM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KIMI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("KIMI_API_KEY", "test-key")
    monkeypatch.setenv("KIMI_MODEL", "kimi-k3")
    src = tmp_path / "src"
    src.mkdir()
    config = eval_config()
    config_path = tmp_path / "external_eval.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    manifest = ep.build_eval_set(config, tmp_path / "data", fake_fetch(src))
    cfg = copy.deepcopy(mb.load_config(mb.DEFAULT_CONFIG))
    # Preserve historical synchronous coverage independently of the shipped Batch default.
    cfg["judge"].update(execution="sync", reasoning_effort="low", prompt_cache_key="singlish-judge-v2")
    cfg["output_root"] = str(tmp_path / "out")
    cfg["eval_set"] = {"config": str(config_path), "data_root": str(tmp_path / "data")}
    cfg["progress_every"] = 0
    set_dir = ep.eval_set_dir(config, tmp_path / "data")
    return SimpleNamespace(cfg=cfg, tmp=tmp_path, config=config, config_path=config_path, set_dir=set_dir, manifest=manifest)


def frozen_prompts(env, folder):
    return {row["sample_id"]: row["prompt"] for row in read_jsonl(env.set_dir / folder / "prompts.jsonl")}


def response(content, finish="stop", cost=0.001, prompt_tokens=10, completion_tokens=5):
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
        cost=cost,
    )
    message = SimpleNamespace(content=content, reasoning="thinking about it")
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage, model="m")


class FakeStatusError(Exception):
    def __init__(self, status, retry_after=None):
        super().__init__(f"status {status}")
        self.status_code = status
        self.response = SimpleNamespace(headers={"retry-after": str(retry_after)} if retry_after else {})


class FakeClient:
    def __init__(self, responder):
        self.calls = []
        self.responder = responder
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=self))

    async def create(self, **request):
        self.calls.append(request)
        result = self.responder(request, len(self.calls))
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(parse=lambda: result, headers={"x-inference-provider": "fake"})


def source_of(request):
    return request["messages"][0]["content"].rsplit("\n\n", 1)[-1]


def is_mmlu(request):
    return "\nA. " in request["messages"][0]["content"]


def answer_a(request, _):
    if is_mmlu(request):
        return response("A")
    return response(f'"{source_of(request)}"')


def answer_b(request, _):
    if is_mmlu(request):
        return response("答案：B")
    return response("Translation: " + source_of(request).upper())


def args(*argv):
    return mb.build_parser().parse_args(list(argv))


async def no_sleep(_):
    return None


def infer(env, *argv, clients=None, sleep=no_sleep):
    clients = clients or {"inkling_2_mini": FakeClient(answer_a), "kimi_k3": FakeClient(answer_b)}
    mb.run_infer(args("infer", *argv), env.cfg, mb.DEFAULT_CONFIG, clients=clients, sleep=sleep)
    return clients


def responses(env, run_id):
    return list(read_jsonl(env.tmp / "out" / run_id / "responses.jsonl"))


TOTAL = len(SEAT_ROWS) + 2 * MMLU_N  # prompts per model


def test_eval_set_samples_and_prompts_load_verbatim(env):
    eval_set = mb.ExternalEvalSet(env.cfg)
    assert eval_set.efforts == {"seat": "none", "global_mmlu": "low"}
    loaded = eval_set.load(eval_set.verify())
    assert set(loaded) == {("seat", "en2sg"), ("global_mmlu", "zh"), ("global_mmlu", "ms")}
    seat = loaded[("seat", "en2sg")]
    assert len(seat) == len(SEAT_ROWS) and [s.order for s in seat] == list(range(len(SEAT_ROWS)))
    prompts = frozen_prompts(env, "singlish")
    assert all(s.prompt == prompts[s.sample_id] and s.effort == "none" for s in seat)
    assert {(s.meta["source_text"], s.reference) for s in seat} == {(en, sg) for sg, en in SEAT_ROWS}
    assert all(s.meta["length_bin"] is not None for s in seat)
    assert [s.meta["source_text"] for s in seat if s.meta["flags"]] == ["ok"]
    zh, ms = loaded[("global_mmlu", "zh")], loaded[("global_mmlu", "ms")]
    assert [s.sample_id for s in zh] == [s.sample_id for s in ms] and len(zh) == MMLU_N
    assert all(s.prompt == frozen_prompts(env, "malay")[s.sample_id] and s.effort == "low" for s in ms)
    assert ms[0].prompt.startswith("Jawab soalan") and ms[0].meta["question"] in ms[0].prompt
    # Run order is a seeded shuffle, deterministic across loads.
    ids = sorted(s.sample_id for s in zh)
    random.Random(f"{env.config['seed']}:global_mmlu").shuffle(ids)
    assert [s.sample_id for s in zh] == ids
    assert [s.sample_id for s in mb.ExternalEvalSet(env.cfg).load(eval_set.verify())[("seat", "en2sg")]] == [s.sample_id for s in seat]


def test_tampered_or_reconfigured_eval_set_is_rejected(env):
    changed = eval_config()
    changed["datasets"]["seat"]["n_samples"] = len(SEAT_ROWS) - 1
    env.config_path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="new eval_set_root"):
        mb.ExternalEvalSet(env.cfg).verify()
    env.config_path.write_text(yaml.safe_dump(env.config), encoding="utf-8")
    mb.ExternalEvalSet(env.cfg).verify()
    path = env.set_dir / "singlish" / "prompts.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("Singlish", "Singapore English", 1), encoding="utf-8")
    with pytest.raises(Exception, match="(?i)sha|checksum|mismatch|differ"):
        mb.ExternalEvalSet(env.cfg).verify()
    with pytest.raises(Exception):
        infer(env, "--run-id", "tampered")


def test_legacy_config_keys_are_rejected(env, tmp_path):
    legacy = {**env.cfg, "tasks": {"seat": {}}}
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer read"):
        mb.load_config(path)


def test_fan_out_sends_frozen_prompts_with_dataset_effort_and_resume_skips_done(env):
    clients = infer(env, "--run-id", "r1")
    rows = responses(env, "r1")
    assert len(rows) == 2 * TOTAL
    frozen = {**frozen_prompts(env, "singlish"),
              **{("zh", k): v for k, v in frozen_prompts(env, "mandarin").items()},
              **{("ms", k): v for k, v in frozen_prompts(env, "malay").items()}}
    for row in rows:
        key = row["sample_id"] if row["task"] == "seat" else (row["variant"], row["sample_id"])
        assert row["prompt"] == frozen[key]
        assert row["generation"]["reasoning_effort"] == ("none" if row["task"] == "seat" else "low")
    assert all(r["status"] == "ok" and r["provider"] == "fake" and r["cost_reported"] == 0.001 for r in rows)
    for key in ("inkling_2_mini", "kimi_k3"):
        calls = clients[key].calls
        assert {c["reasoning_effort"] for c in calls if not is_mmlu(c)} == {"none"}
        assert {c["reasoning_effort"] for c in calls if is_mmlu(c)} == {"low"}
    request = clients["inkling_2_mini"].calls[0]
    assert request["temperature"] == 0 and request["max_tokens"] == 2048
    gateway = clients["kimi_k3"].calls[0]
    assert gateway["model"] == "kimi-k3" and "temperature" not in gateway
    kimi_row = next(r for r in rows if r["model_key"] == "kimi_k3")
    assert kimi_row["backend"] == "kimi_gateway" and kimi_row["generation"]["temperature"] is None
    manifest = json.loads((env.tmp / "out" / "r1" / "manifest.json").read_text())
    assert manifest["data"]["external_eval"]["counts"] == env.manifest["counts"]
    assert manifest["reasoning_effort"]["seat/en2sg/kimi_k3"] == "none"

    paired = list(read_jsonl(env.tmp / "out" / "r1" / "paired.jsonl"))
    assert len(paired) == TOTAL
    assert all(set(line["responses"]) == {"inkling_2_mini", "kimi_k3"} for line in paired)

    again = infer(env, "--run-id", "r1")
    assert again["inkling_2_mini"].calls == [] and again["kimi_k3"].calls == []
    assert len(responses(env, "r1")) == 2 * TOTAL

    with pytest.raises(RuntimeError, match="fresh --run-id"):
        infer(env, "--run-id", "r1", "--reasoning-effort", "high")


def test_effort_override_and_default():
    spec = mb.ModelSpec("m", "id", "url", "KEY", 0, 0)
    assert mb.effort_for(spec, "none") == "none"
    assert mb.effort_for(mb.replace(spec, reasoning_effort="high"), "none") == "high"
    assert mb.effort_for(mb.replace(spec, reasoning_effort="default"), "low") is None


def test_effort_override_applies_to_every_dataset(env):
    clients = infer(env, "--run-id", "hi", "--reasoning-effort", "high", "--limit", "1")
    assert {c["reasoning_effort"] for c in clients["inkling_2_mini"].calls} == {"high"}
    clients = infer(env, "--run-id", "dflt", "--reasoning-effort", "default", "--limit", "1")
    assert all("reasoning_effort" not in c for c in clients["inkling_2_mini"].calls)


def test_limit_selects_shared_prefix_and_reuse_copies_matching_rows(env):
    infer(env, "--run-id", "pilot", "--limit", "2")
    pilot = responses(env, "pilot")
    assert len(pilot) == 2 * (2 + 2 * 2)
    ids = {v: {r["sample_id"] for r in pilot if r["variant"] == v} for v in ("zh", "ms")}
    assert ids["zh"] == ids["ms"] and len(ids["zh"]) == 2
    clients = infer(env, "--run-id", "full", "--reuse-from", "pilot")
    full = responses(env, "full")
    assert sum(1 for r in full if r.get("reused_from") == "pilot") == 2 * (2 + 2 * 2)
    assert len(clients["kimi_k3"].calls) == TOTAL - (2 + 2 * 2)


def test_retries_backoff_then_succeeds_and_does_not_retry_client_errors(env):
    def flaky(request, n):
        return FakeStatusError(429, retry_after=7) if n <= 2 else answer_a(request, n)

    delays = []

    async def record(delay):
        delays.append(delay)

    clients = {"inkling_2_mini": FakeClient(flaky), "kimi_k3": FakeClient(lambda r, n: FakeStatusError(400))}
    infer(env, "--run-id", "retry", "--variants", "en2sg", "--limit", "1", "--concurrency", "1", clients=clients, sleep=record)
    rows = {r["model_key"]: r for r in responses(env, "retry")}
    assert rows["inkling_2_mini"]["status"] == "ok" and rows["inkling_2_mini"]["attempts"] == 3
    assert len(delays) == 2 and all(d >= 7 for d in delays)
    assert rows["kimi_k3"]["status"] == "error" and rows["kimi_k3"]["attempts"] == 1
    assert rows["kimi_k3"]["error_status"] == 400

    # An errored row is re-attempted on resume.
    clients = infer(env, "--run-id", "retry", "--variants", "en2sg", "--limit", "1")
    assert clients["inkling_2_mini"].calls == [] and len(clients["kimi_k3"].calls) == 1


def test_error_classification_and_backoff_bounds():
    assert mb.error_info(FakeStatusError(503))[1] is True
    assert mb.error_info(FakeStatusError(404))[1] is False
    assert mb.error_info(TimeoutError())[1] is True
    assert mb.error_info(ValueError())[1] is False
    rng = random.Random(0)
    assert all(0 <= mb.backoff_delay(a, 2, 60, None, rng) <= min(60, 2 * 2 ** (a - 1)) for a in range(1, 8))
    assert mb.backoff_delay(1, 2, 60, 30, rng) == 30


def test_truncated_and_empty_rows_rerun_only_with_retry_failed(env):
    clients = {
        "inkling_2_mini": FakeClient(lambda r, n: response("partial", finish="length")),
        "kimi_k3": FakeClient(lambda r, n: response("")),
    }
    infer(env, "--run-id", "t", "--variants", "zh", "--limit", "2", clients=clients)
    assert {r["status"] for r in responses(env, "t")} == {"truncated", "empty"}
    clients = infer(env, "--run-id", "t", "--variants", "zh", "--limit", "2")
    assert clients["kimi_k3"].calls == []
    clients = infer(env, "--run-id", "t", "--variants", "zh", "--limit", "2", "--retry-failed")
    assert len(clients["kimi_k3"].calls) == 2


def test_budget_guard_stops_dispatch_without_writing_rows(env):
    env.cfg["budget"] = {"total_usd": 1.0, "per_model_usd": {"kimi_k3": 0.0}}
    clients = infer(env, "--run-id", "b", "--variants", "en2sg")
    assert clients["kimi_k3"].calls == []
    assert {r["model_key"] for r in responses(env, "b")} == {"inkling_2_mini"}

    budget = mb.Budget(0.05, {}, {"m": 0.04})
    assert budget.reserve("m", 0.005) and not budget.reserve("m", 0.01)
    assert "m" in budget.exhausted


def test_score_matches_sacrebleu_and_mmlu_metrics(env):
    infer(env, "--run-id", "s")
    summary = mb.run_score(args("score", "--run-id", "s", "--bootstrap", "50"), env.cfg)
    rows = [r for r in responses(env, "s") if r["task"] == "seat"]
    for model in ("inkling_2_mini", "kimi_k3"):
        mine = sorted((r for r in rows if r["model_key"] == model), key=lambda r: r["order"])
        hyps = [mb.clean_translation(r["content"]) for r in mine]
        refs = [r["reference"] for r in mine]
        entry = summary["seat"]["en2sg"]["models"][model]
        assert entry["chrf"] == pytest.approx(CHRF(word_order=2).corpus_score(hyps, [refs]).score)
        assert entry["chrf_lower"] == pytest.approx(CHRF(word_order=2, lowercase=True).corpus_score(hyps, [refs]).score)
        assert entry["chrf_ci95"][0] <= entry["chrf"] <= entry["chrf_ci95"][1]
        assert sum(b["n"] for b in entry["by_length_bin"].values()) == len(SEAT_ROWS)
        assert entry["n_unflagged"] == len(SEAT_ROWS) - 1

    zh = summary["global_mmlu"]["languages"]["zh"]
    refs = [s["reference"] for s in read_jsonl(env.set_dir / "mandarin" / "samples.jsonl")]
    assert zh["inkling_2_mini"]["accuracy"] == pytest.approx(refs.count("A") / MMLU_N)
    assert zh["kimi_k3"]["accuracy"] == pytest.approx(refs.count("B") / MMLU_N)
    assert zh["inkling_2_mini"]["strict_format_rate"] == 1 and zh["kimi_k3"]["strict_format_rate"] == 0
    assert zh["kimi_k3"]["invalid_rate"] == 0
    cross = summary["global_mmlu"]["cross_lingual"]["inkling_2_mini"]
    assert cross["consistency"] == 1 and not cross.get("gap_vs_en")

    first = (env.tmp / "out" / "s" / "scores" / mb.SCORING_VERSION / "summary.json").read_bytes()
    paired = (env.tmp / "out" / "s" / "paired.jsonl").read_bytes()
    mb.run_score(args("score", "--run-id", "s", "--bootstrap", "50"), env.cfg)
    assert (env.tmp / "out" / "s" / "scores" / mb.SCORING_VERSION / "summary.json").read_bytes() == first
    assert (env.tmp / "out" / "s" / "paired.jsonl").read_bytes() == paired

    per = [r for r in read_jsonl(env.tmp / "out" / "s" / "scores" / mb.SCORING_VERSION / "per_sample.jsonl") if r["task"] == "seat"]
    assert any("copy_through" in r["tags"] for r in per if r["model_key"] == "inkling_2_mini")

    # Scoring re-verifies the set the run used.
    path = env.set_dir / "mandarin" / "samples.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(Exception):
        mb.run_score(args("score", "--run-id", "s"), env.cfg)


def test_report_renders_with_length_bins(env):
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    infer(env, "--run-id", "rep")
    mb.run_score(args("score", "--run-id", "rep", "--bootstrap", "20"), env.cfg)
    report = mb.run_report(args("report", "--run-id", "rep"), env.cfg).read_text(encoding="utf-8")
    assert "SEAT chrF++ by English length bin" in report and "external_eval" in report


def test_check_and_prepare_verify_without_network(env, tmp_path, capsys, monkeypatch):
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(env.cfg), encoding="utf-8")
    monkeypatch.setattr(mb, "hf_fetch", lambda *a: pytest.fail("prepare must not download"))
    assert mb.main(["check", "--config", str(path)]) == 0
    assert "seat/en2sg" in capsys.readouterr().out
    assert mb.main(["prepare", "--config", str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["variants"] == {"seat/en2sg": len(SEAT_ROWS), "global_mmlu/zh": MMLU_N, "global_mmlu/ms": MMLU_N}


@pytest.mark.parametrize(
    "text, strict, lenient",
    [
        ("B", "B", "B"),
        (" (C). ", "C", "C"),
        ("答案：B", None, "B"),
        ("答案是C选项", None, "C"),
        ("Jawapan: D", None, "D"),
        ("The answer is A because the others are wrong.", None, "A"),
        ("<think>maybe C</think>D", "D", "D"),
        ("A or B", None, None),
        ("", None, None),
    ],
)
def test_extract_letter(text, strict, lenient):
    assert mb.extract_letter(text) == (strict, lenient)


@pytest.mark.parametrize(
    "raw, clean",
    [
        ('"Change for you already"', "Change for you already"),
        ("Translation: having practice", "having practice"),
        ("<think>hmm</think>  Lunch invite ", "Lunch invite"),
        ('He said "hi" to me', 'He said "hi" to me'),
        (None, ""),
    ],
)
def test_clean_translation(raw, clean):
    assert mb.clean_translation(raw) == clean


def test_translation_tags():
    tag = mb.translation_tags
    assert tag("ok", "then we go there lah", "then we go there", "Then we go there la", "en2sg", 60, 95) == ["copy_through"]
    assert tag("ok", "Wah, the hotel damn jialat sia, really cannot make it lah.", "hotel is terrible",
               "Hotel is rabz la", "en2sg", 15, 20) == ["over_expansion"]
    assert tag("truncated", "", "src", "ref", "en2sg", 0, 0) == ["truncated", "empty"]


def test_wilson_and_mcnemar_known_values():
    lo, hi = mb.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert mb.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mb.mcnemar_exact(3, 3) == 1.0
    assert mb.mcnemar_exact(0, 0) == 1.0


class FakeChatClient:
    """Stands in for singlish.data.kimi.ChatClient: returns the raw response body text."""

    model = "kimi-k3"

    def __init__(self, body=None, error=None, effort=None):
        self.body, self.error, self.effort, self.messages, self.closed = body, error, effort, [], False

    def complete_messages(self, messages):
        self.messages.append(messages)
        if self.error:
            raise self.error
        return json.dumps(self.body)

    def close(self):
        self.closed = True


GATEWAY_BODY = {
    "id": "x",
    "model": "kimi-k3",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "Lunch invite", "reasoning_content": "short"}}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 5}},
}


class GatewayFactory:
    def __init__(self, **kwargs):
        self.kwargs, self.built = kwargs, {}

    def __call__(self, effort, rpm):
        self.built[effort] = FakeChatClient(effort=effort, **self.kwargs)
        self.built[effort].rpm = rpm
        return self.built[effort]


def test_config_keeps_gateway_model_id_in_env(env, tmp_path):
    spec = mb.model_specs(env.cfg)["kimi_k3"]
    assert (spec.backend, spec.model_id, spec.base_url, spec.api_key_env) == (
        "kimi_gateway", "kimi-k3", "https://gateway.example/v1", "KIMI_API_KEY")
    bad = copy.deepcopy(env.cfg)
    bad["models"]["kimi_k3"]["model_id"] = "kimi-k3"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="in .env"):
        mb.load_config(path)


def test_gateway_client_routes_each_effort_to_its_own_client(env):
    spec = mb.model_specs(env.cfg)["kimi_k3"]
    factory = GatewayFactory(body=GATEWAY_BODY)
    client = mb.GatewayClient(spec, 2048, {"none", "low"}, factory=factory)
    assert sorted(factory.built) == ["low", "none"] and {c.rpm for c in factory.built.values()} == {30}
    infer(env, "--run-id", "g", "--limit", "1", clients={"inkling_2_mini": FakeClient(answer_a), "kimi_k3": client})
    rows = [r for r in responses(env, "g") if r["model_key"] == "kimi_k3"]
    seat = next(r for r in rows if r["task"] == "seat")
    assert seat["status"] == "ok" and seat["content"] == "Lunch invite" and seat["reasoning"] == "short"
    assert seat["provider"] == "kimi_gateway" and seat["cost_reported"] is None
    assert seat["cost_usd"] == pytest.approx((100 * 3 + 20 * 15) / 1e6) and seat["reasoning_tokens"] == 5
    assert factory.built["none"].messages == [[{"role": "user", "content": seat["prompt"]}]]
    assert len(factory.built["low"].messages) == 2  # one zh, one ms
    assert all(c.closed for c in factory.built.values())
    default = GatewayFactory(body=GATEWAY_BODY)
    mb.GatewayClient(spec, 2048, factory=default)
    assert list(default.built) == ["medium"]  # no effort means the client's own default


def test_gateway_failures_are_final_not_retried_twice(env):
    from singlish.data.kimi import RequestsExhausted

    spec = mb.model_specs(env.cfg)["kimi_k3"]
    factory = GatewayFactory(error=RequestsExhausted("HTTP 503 after 4 attempts"))
    clients = {"inkling_2_mini": FakeClient(answer_a), "kimi_k3": mb.GatewayClient(spec, 2048, {"none"}, factory=factory)}
    infer(env, "--run-id", "gf", "--variants", "en2sg", "--limit", "1", "--models", "kimi_k3", clients=clients)
    (row,) = responses(env, "gf")
    assert row["status"] == "error" and row["attempts"] == 1 and len(factory.built["none"].messages) == 1


def test_gateway_model_mismatch_is_rejected(env):
    spec = mb.model_specs(env.cfg)["kimi_k3"]

    def other(effort, rpm):
        client = FakeChatClient(GATEWAY_BODY)
        client.model = "kimi-k2"
        return client

    with pytest.raises(RuntimeError, match="does not match"):
        mb.GatewayClient(spec, 2048, {"none"}, factory=other)


# --------------------------------------------------------------------------- LLM judge


def grade(scores=(5, 4, 4, 5), evidence=None, caricature=False):
    return {
        name: {"evidence": [] if evidence is None else evidence, "reasoning": f"{name} ok", "score": score}
        for name, score in zip(mb.JUDGE_DIMENSIONS, scores)
    } | {"offensive_caricature": caricature}


def judge_response(text, cached=0, status="completed", reason=None):
    usage = SimpleNamespace(
        input_tokens=1200,
        output_tokens=300,
        input_tokens_details=SimpleNamespace(cached_tokens=cached),
        output_tokens_details=SimpleNamespace(reasoning_tokens=200),
    )
    return SimpleNamespace(output_text=text, status=status, incomplete_details=SimpleNamespace(reason=reason) if reason else None,
                           usage=usage, model="gpt-6.1-sol-2026-09-22")


def candidate_of(request):
    return request["input"][1]["content"].split("<candidate>", 1)[1].split("</candidate>", 1)[0]


class FakeResponses:
    def __init__(self, responder=None):
        self.calls, self.events = [], []
        self.responder = responder or (lambda request, n: judge_response(
            json.dumps(grade((5, 4, 4, 5) if candidate_of(request).isupper() else (3, 2, 3, 4))), cached=0 if n == 1 else 1024))
        self.responses = self

    async def create(self, **request):
        import asyncio

        self.calls.append(request)
        n = len(self.calls)
        self.events.append(("start", n))
        await asyncio.sleep(0)
        self.events.append(("end", n))
        result = self.responder(request, n)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def jenv(env, monkeypatch):
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "gpt-6.1-sol")
    monkeypatch.delenv("OPENAI_JUDGE_BASE_URL", raising=False)
    infer(env, "--run-id", "j", "--variants", "en2sg")
    return env


def judge(env, *argv, client=None, run_id="j"):
    client = client or FakeResponses()
    result = mb.run_judge(args("judge", "--run-id", run_id, *argv), env.cfg, client=client, sleep=no_sleep)
    return client, result


def judgments(env, run_id="j", judge_id="singlish-judge-v2"):
    return list(read_jsonl(env.tmp / "out" / run_id / "judge" / judge_id / "judgments.jsonl"))


def test_judge_prefix_is_byte_identical_blind_and_item_major(jenv):
    client, _ = judge(jenv, "--concurrency", "1")
    system = (mb.PROJECT_ROOT / "prompts/eval/singlish_judge_system.md").read_text(encoding="utf-8").rstrip("\n")
    assert len(client.calls) == 2 * len(SEAT_ROWS)
    assert all(c["input"][0] == {"role": "system", "content": system} for c in client.calls)
    assert "Calibration examples" in system and "<target_language>" in system
    assert all(c["text"] == {"format": mb.GRADE_FORMAT} and c["prompt_cache_key"] == "singlish-judge-v2" for c in client.calls)
    assert all(c["reasoning"] == {"effort": "low"} and c["model"] == "gpt-6.1-sol" and "temperature" not in c for c in client.calls)
    for call in client.calls:
        text = json.dumps(call).lower()
        assert "inkling" not in text and "kimi" not in text
        assert call["input"][1]["content"].endswith(
            "Grade: meaning_fidelity, naturalness, register, fluency, offensive_caricature")
        assert "<context>Informal everyday conversation between Singaporean friends.</context>" in call["input"][1]["content"]
    rows = judgments(jenv)
    assert [r["candidate_model"] for r in rows[:4]] == ["inkling_2_mini", "kimi_k3"] * 2
    assert [r["order"] for r in rows] == sorted(r["order"] for r in rows)
    assert client.events[:2] == [("start", 1), ("end", 1)]
    first, second = rows[0], rows[1]
    assert first["cached_tokens"] == 0 and second["cached_tokens"] == 1024
    assert first["cost_usd"] == pytest.approx((1200 * 2.0 + 300 * 10.0) / 1e6)
    assert second["cost_usd"] == pytest.approx((176 * 2.0 + 1024 * 0.10 + 300 * 10.0) / 1e6)
    assert second["scores"] == dict(zip(mb.JUDGE_DIMENSIONS, (5, 4, 4, 5))) and second["status"] == "ok"
    assert second["response_model"] == "gpt-6.1-sol-2026-09-22"


def test_warm_up_finishes_before_concurrent_fan_out(jenv):
    client, _ = judge(jenv, "--concurrency", "4")
    assert client.events[:2] == [("start", 1), ("end", 1)]
    starts_before_second_end = [e for e in client.events[2:] if e[0] == "start"]
    assert len(starts_before_second_end) == 2 * len(SEAT_ROWS) - 1


def test_judge_skips_unusable_candidates_and_resumes(jenv):
    rows = [r for r in responses(jenv, "j") if r["model_key"] == "kimi_k3"]
    target = rows[0]
    with (jenv.tmp / "out" / "j" / "responses.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**target, "status": "truncated", "content": ""}) + "\n")
    client, _ = judge(jenv)
    assert len(client.calls) == 2 * len(SEAT_ROWS) - 1
    skipped = [r for r in judgments(jenv) if r["status"] == "skipped_no_candidate"]
    assert [(r["sample_id"], r["candidate_model"]) for r in skipped] == [(target["sample_id"], "kimi_k3")]

    again, result = judge(jenv)
    assert again.calls == [] and result["pending"] == 0
    assert len(judgments(jenv)) == 2 * len(SEAT_ROWS)  # no duplicate skip rows


def test_judge_invalid_output_retried_only_with_retry_failed(jenv):
    bad = FakeResponses(lambda request, n: judge_response('{"meaning_fidelity": 5}'))
    judge(jenv, "--limit", "1", client=bad)
    assert {r["status"] for r in judgments(jenv)} == {"invalid"}
    assert judge(jenv, "--limit", "1")[0].calls == []
    client, _ = judge(jenv, "--limit", "1", "--retry-failed")
    assert len(client.calls) == 2
    truncated = FakeResponses(lambda request, n: judge_response("", status="incomplete", reason="max_output_tokens"))
    judge(jenv, "--limit", "2", client=truncated)
    assert [r["status"] for r in judgments(jenv)][-2:] == ["truncated", "truncated"]


def test_judge_retries_server_errors_and_records_client_errors(jenv):
    flaky = FakeResponses(lambda request, n: FakeStatusError(500) if n == 1 else judge_response(json.dumps(grade())))
    judge(jenv, "--limit", "1", "--models", "kimi_k3", client=flaky)
    (row,) = judgments(jenv)
    assert row["status"] == "ok" and row["attempts"] == 2
    denied = FakeResponses(lambda request, n: FakeStatusError(400))
    judge(jenv, "--limit", "1", "--models", "inkling_2_mini", client=denied)
    assert judgments(jenv)[-1]["status"] == "error" and len(denied.calls) == 1


def test_changed_judge_prompt_needs_fresh_judge_id(jenv):
    judge(jenv, "--limit", "1")
    jenv.cfg["judge"]["context"] = "A formal workplace email."
    with pytest.raises(RuntimeError, match="fresh --judge-id"):
        judge(jenv, "--limit", "1")
    judge(jenv, "--limit", "1", "--judge-id", "singlish-judge-v2-formal")
    assert len(judgments(jenv, judge_id="singlish-judge-v2-formal")) == 2


def test_judge_budget_stops_dispatch(jenv):
    client, _ = judge(jenv, "--budget-usd", "0.0001")
    assert client.calls == [] and not (jenv.tmp / "out" / "j" / "judge" / "singlish-judge-v2" / "judgments.jsonl").read_text()


def test_judge_dry_run_makes_no_calls(jenv):
    client, result = judge(jenv, "--dry-run")
    assert client.calls == [] and result["pending"] == 2 * len(SEAT_ROWS) and result["projected_usd"] > 0


def test_evidence_grounding_and_grade_validation():
    candidate = "Wah, damn  professional sia!"
    assert mb.ungrounded_spans(["damn professional", "“Wah,”", "WAH ... sia"], candidate) == []
    assert mb.ungrounded_spans(["very professional"], candidate) == ["very professional"]
    with pytest.raises(ValueError):
        mb.validate_grade(grade((5, 4, 6, 5)))
    with pytest.raises(ValueError):
        mb.validate_grade({**grade(), "extra": 1})
    bad = grade()
    bad["fluency"]["score"] = True
    with pytest.raises(ValueError):
        mb.validate_grade(bad)
    assert mb.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert mb.spearman([1, 1, 2], [3, 2, 1]) == pytest.approx(-0.8660254, rel=1e-6)


def test_judge_scores_merge_into_paired_summary_and_report(jenv):
    judge(jenv)
    paired = [p for p in read_jsonl(jenv.tmp / "out" / "j" / "paired.jsonl") if p["variant"] == "en2sg"]
    for item in paired:
        for model, answer in item["responses"].items():
            stored_row = next(r for r in judgments(jenv) if r["sample_id"] == item["sample_id"] and r["candidate_model"] == model)
            assert answer["judge"]["singlish-judge-v2"]["scores"] == stored_row["scores"]

    summary = mb.run_score(args("score", "--run-id", "j", "--bootstrap", "50"), jenv.cfg)
    entry = summary["judge"]["singlish-judge-v2"]["variants"]["en2sg"]
    stored = defaultdict(dict)
    for r in judgments(jenv):
        stored[r["candidate_model"]][r["sample_id"]] = r["scores"]
    kimi = entry["models"]["kimi_k3"]["dimensions"]["meaning_fidelity"]
    assert kimi["mean"] == 5 and kimi["distribution"]["5"] == len(SEAT_ROWS)
    ink = [s["naturalness"] for s in stored["inkling_2_mini"].values()]
    assert entry["models"]["inkling_2_mini"]["dimensions"]["naturalness"]["mean"] == pytest.approx(sum(ink) / len(ink))
    (comparison,) = entry["comparisons"]
    auth = comparison["dimensions"]["naturalness"]
    assert (comparison["a"], comparison["b"]) == ("inkling_2_mini", "kimi_k3")
    diffs = [stored["kimi_k3"][s]["naturalness"] - stored["inkling_2_mini"][s]["naturalness"]
             for s in stored["kimi_k3"]]
    wins_b, wins_a = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    assert auth["diff_b_minus_a"] == pytest.approx(sum(diffs) / len(diffs))
    assert (auth["wins_b"], auth["wins_a"], auth["ties"]) == (wins_b, wins_a, len(diffs) - wins_a - wins_b)
    assert auth["p_sign"] == pytest.approx(mb.mcnemar_exact(wins_a, wins_b))
    assert entry["cached_input_share"] == pytest.approx(round((2 * len(SEAT_ROWS) - 1) * 1024 / (2 * len(SEAT_ROWS) * 1200), 4))
    assert any(r["task"] == "seat_judge" and r["metric"] == "fluency" for r in mb.summary_rows(summary))

    pytest.importorskip("matplotlib")  # the report needs the bench group; make test runs the pipeline group
    pytest.importorskip("seaborn")
    report = mb.run_report(args("report", "--run-id", "j"), jenv.cfg).read_text(encoding="utf-8")
    assert "## LLM judge `singlish-judge-v2` (SEAT en2sg)" in report
    assert "judge and chrF++ disagree most" in report
    figures = jenv.tmp / "out" / "j" / "scores" / mb.SCORING_VERSION / "figures"
    assert (figures / "judge_singlish-judge-v2_en2sg_means.png").exists()
    assert (figures / "judge_singlish-judge-v2_en2sg_distribution.png").exists()


def test_stale_judgment_is_dropped_when_candidate_changes(jenv):
    judge(jenv, "--limit", "1", "--models", "kimi_k3")
    row = next(r for r in responses(jenv, "j") if r["model_key"] == "kimi_k3" and r["order"] == 0)
    with (jenv.tmp / "out" / "j" / "responses.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**row, "content": "Different answer lah"}) + "\n")
    assert mb.current_judgments(jenv.tmp / "out" / "j") == {}
    client, _ = judge(jenv, "--limit", "1", "--models", "kimi_k3")
    assert len(client.calls) == 1 and candidate_of(client.calls[0]) == "Different answer lah"


@pytest.mark.parametrize("text,pred", [("DD", "D"), ("DDD", "D"), ("(DD)", "D"), ("[AA].", "A"),
                                       ("AB", None), ("DDA", None), ("add", None), ("dd", None), ("", None)])
def test_repeated_letter_is_lenient_only(text, pred):
    assert mb.extract_letter(text) == (None, pred)


def test_two_repeated_answers_improve_only_lenient_accuracy():
    from singlish.eval import metrics
    samples = {str(i): mb.Sample("global_mmlu", "zh", str(i), i, "Q", "D", {"question": "Q"}) for i in range(3)}
    rows = [{"task": "global_mmlu", "variant": "zh", "sample_id": str(i), "model_key": "ink", "status": "ok",
             "content": answer, "cost_usd": 0, "latency_s": 1} for i, answer in enumerate(["DD", "DD", "A"])]
    summary, per = mb.score_mmlu({"zh": rows}, {"zh": samples}, ["ink"])
    entry = summary["languages"]["zh"]["ink"]
    assert entry["accuracy"] == pytest.approx(2 / 3) and entry["strict_accuracy"] == 0
    jobs = [{"id": r["sample_id"], "verification": {"reference": "D"}} for r in rows]
    candidates = {r["sample_id"]: {"messages": [{"role": "assistant", "content": r["content"]}]} for r in rows}
    offline = metrics.score_mmlu(jobs, candidates, {})
    assert offline["lenient"]["correct"] == 2 and offline["strict"]["correct"] == 0
    assert [r["prediction"] for r in per] == ["D", "D", "A"]


def test_legacy_schema_skipped_but_current_corruption_fails(jenv, capsys):
    judge(jenv)
    directory = jenv.tmp / "out/j/judge/legacy"
    directory.mkdir()
    row = judgments(jenv)[0]
    row["scores"].pop("naturalness")
    (directory / "judgments.jsonl").write_text(json.dumps(row) + "\n")
    mb.write_json(directory / "manifest.json", {"schema": {"old": "rubric"}})
    current = mb.current_judgments(jenv.tmp / "out/j")
    assert "legacy" not in current and "singlish-judge-v2" in current
    assert "Skipping unsupported judge schema" in capsys.readouterr().err
    mb.write_json(directory / "manifest.json", {"schema": mb.GRADE_FORMAT})
    with pytest.raises(ValueError, match="legacy/judgments.jsonl:1"):
        mb.current_judgments(jenv.tmp / "out/j")


def test_sync_accounting_includes_retry_history_and_unknown(jenv):
    judge(jenv)
    path = jenv.tmp / "out/j/judge/singlish-judge-v2/judgments.jsonl"
    old = judgments(jenv)[0]
    unknown = {**old, "attempt_id": "additional-unknown-attempt", "attempts": 1,
               "cost_usd": None, "standard_equivalent_usd": None, "status": "error", "reservation_usd": .5}
    with path.open("a") as stream:
        stream.write(json.dumps(unknown) + "\n")
    with (path.parent / "attempts.jsonl").open("a") as stream:
        stream.write(json.dumps(unknown) + "\n")
    summary = mb.run_score(args("score", "--run-id", "j", "--bootstrap", "10"), jenv.cfg)
    totals = summary["judge"]["singlish-judge-v2"]["accounting"]
    assert totals["attempts"] == len(judgments(jenv))
    assert totals["estimated_spend_usd"] == pytest.approx(sum(r.get("cost_usd") or 0 for r in judgments(jenv)))
    assert totals["unknown_billing_attempts"] == 1 and not totals["estimate_complete"]
    assert totals["reserved_usd"] == .5
    assert "INCOMPLETE" in "\n".join(mb.judge_tables(summary))
    csv_path = jenv.tmp / "out/j/scores" / mb.SCORING_VERSION / "judge_accounting.csv"
    assert "cumulative_attempts" in csv_path.read_text()


def test_scoring_preserves_legacy_artifacts(env):
    infer(env, "--run-id", "history", "--limit", "2")
    directory = env.tmp / "out/history"
    old_scores = directory / "scores"
    old_scores.mkdir()
    (old_scores / "summary.json").write_text('{"historical":true}\n')
    paired = (directory / "paired.jsonl").read_bytes()
    summary = mb.run_score(args("score", "--run-id", "history", "--bootstrap", "10"), env.cfg)
    assert summary["scoring_version"] == mb.SCORING_VERSION
    assert (old_scores / "summary.json").read_text() == '{"historical":true}\n'
    assert (directory / "paired.jsonl").read_bytes() == paired
    assert (old_scores / mb.SCORING_VERSION / "summary.json").is_file()


def test_unrecorded_sync_retries_make_spend_incomplete():
    totals = mb.cost_totals([{"status": "ok", "cost_usd": .01, "standard_equivalent_usd": .01, "attempts": 3}])
    assert totals["estimated_spend_usd"] == .01 and totals["unrecorded_retry_attempts"] == 2
    assert not totals["estimate_complete"] and not totals["standard_estimate_complete"]
