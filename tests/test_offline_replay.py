"""CPU tests for offline scheduling, export isolation and durable recovery."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sqlite3

import pytest
import yaml

from singlish.data.grid import allocate
from singlish.data.replay import build_replay_jobs, digest, planned_counts
from singlish.data.replay_prepare import (DEFAULT_VLLM, HELDOUT_CONFIG, load_config, load_heldout_config, prepare, shard_for,
    split_keys, verify_preparation)
from singlish.serve.offline_replay import Checkpoint, ContextLimit, merge, run_scheduler
from singlish.utils.run import PROJECT_ROOT


def config():
    return load_config()


def job(index=0, **changes):
    return {"id": f"job-{index}", "source_id": f"source-{index}", "source_group_id": f"group-{index}",
        "source_dataset": "test", "mix": "replay", "task": "chat", "subtype": "general", "prompt": f"Question {index}",
        "reasoning_effort": "none", "verification": {}, **changes}


def envelope(text="Fresh response.", reason="stop", calls=None):
    return {"choices": [{"finish_reason": reason, "message": {"role": "assistant", "content": text,
            **({"tool_calls": calls} if calls else {})}}], "usage": {"prompt_tokens": 4, "completion_tokens": 3}}


class Backend:
    def __init__(self, outputs=None, reject=False):
        self.active, self.admitted, self.events = {}, [], []
        self.outputs, self.reject = outputs or {}, reject

    def add(self, key, messages, kwargs, sampling):
        if self.reject:
            raise ContextLimit("context_limit")
        self.active[key] = len(self.events)
        self.admitted.append((key, deepcopy(messages), kwargs, sampling))
        self.events.append(("add", key))

    def step(self):
        # Long job remains active while short jobs finish and replenish slots.
        eligible = next((k for k in self.active if not k.startswith("job-0:")), next(iter(self.active)))
        self.active.pop(eligible)
        self.events.append(("finish", eligible))
        return [(eligible, self.outputs.get(eligible, envelope()))]


def test_config_and_source_allocations():
    c = config()
    assert c["execution"] == {"num_workers": 2, "gpu_type": "H100", "cpu": 16, "memory_mib": 65536}
    assert c["engine"]["disable_log_stats"] is False
    assert c["engine"]["speculative_config"]["num_speculative_tokens"] == 3
    assert c["sampling"]["max_tokens"] == 2048
    old = yaml.safe_load((PROJECT_ROOT / "configs/data/external_v1.yaml").read_text())
    train = yaml.safe_load((PROJECT_ROOT / "configs/data/external_v3.yaml").read_text())
    held = load_heldout_config(PROJECT_ROOT / HELDOUT_CONFIG)
    replay = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay_v3.yaml").read_text())
    assert sum(sum(s["quotas"].values()) for s in train["sources"].values()) == 3960
    assert sum(sum(s["quotas"].values()) for s in held["sources"].values()) == 652
    assert sum(planned_counts(replay, "main").values()) == 2660
    for name in ("tulu3_mixture", "tulu3_if", "numinamath"):
        assert train["sources"][name]["quotas"] == allocate(sum(old["sources"][name]["quotas"].values()) - 200, old["sources"][name]["quotas"])
    assert train["sources"]["wildguardmix"]["quotas"] == {"english": 195}
    assert "safety_rewrites" not in replay
    assert not {"max_tokens", "temperature"} & replay.keys()
    # Singlish suites are screened on dev and test; regression benchmarks are test-only.
    splits = set(train["benchmark_splits"])
    for name in ("sg_gen", "sg_comp", "minimal_pairs", "mcq", "register_leakage"):
        assert {f"singlish/{name}/dev", f"singlish/{name}/test"} <= splits
    assert {s for s in splits if s.startswith("regression/")} == {f"regression/{name}/test" for name in
        ("ifeval", "gsm8k", "math_500", "bfcl", "flores_200", "xstest", "rabakbench")}
    # The held-out overlay inherits every source definition except quotas.
    assert held["benchmark_splits"] == train["benchmark_splits"] and held["seed"] == 43
    for name, spec in held["sources"].items():
        assert {k: v for k, v in spec.items() if k != "quotas"} == {k: v for k, v in train["sources"][name].items() if k != "quotas"}
    assert "wikipedia_en" not in held["sources"]


@pytest.mark.parametrize("change,match", [({"quotas": {"unknown": {"x": 1}}}, "unknown sources"),
    ({"quotas": {"xlam": {"other": 1}}}, "strata"), ({"sources": {}}, "exactly")])
def test_heldout_overlay_rejects_drift(tmp_path, change, match):
    overlay = yaml.safe_load((PROJECT_ROOT / HELDOUT_CONFIG).read_text())
    overlay.update(change)
    overlay["base"] = str(PROJECT_ROOT / "configs/data/external_v3.yaml")
    path = tmp_path / "heldout.yaml"; path.write_text(yaml.safe_dump(overlay))
    with pytest.raises(ValueError, match=match):
        load_heldout_config(path)


def test_removed_safety_rewrite_key_and_unknown_backend_are_rejected():
    from singlish.data.replay import validate_config
    replay = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay_v3.yaml").read_text())
    validate_config(replay)
    with pytest.raises(ValueError, match="safety_rewrites was removed"):
        validate_config({**replay, "safety_rewrites": False})
    with pytest.raises(ValueError, match="backend"):
        validate_config({**replay, "backend": "offlien"})


@pytest.mark.parametrize("section,key,value", [("engine", "tensor_parallel_size", 2), ("sampling", "max_tokens", 8192),
    ("execution", "num_workers", 0), ("engine", "speculative_config", {"method": "dspark", "num_speculative_tokens": 0}),
    ("model", "source", "unknown"), ("execution", "cpu", 0), ("execution", "memory_mib", None),
    ("runtime", "container_startup_timeout_seconds", 0), ("engine", "disable_log_stats", "no")])
def test_bad_configuration_fails_before_allocation(tmp_path, section, key, value):
    c = config(); c[section][key] = value
    p = tmp_path / "bad.yaml"; p.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError): load_config(p)


def test_speculation_can_be_disabled_and_edits_change_identity(tmp_path):
    c = config(); before = digest(c); c["engine"]["speculative_config"] = None
    p = tmp_path / "config.yaml"; p.write_text(yaml.safe_dump(c))
    assert load_config(p)["engine"]["speculative_config"] is None
    assert digest(load_config(p)) != before


def test_scheduler_replenishes_without_waiting_for_long_request(tmp_path):
    c = config(); c["engine"]["max_num_seqs"] = 2
    cp = Checkpoint(tmp_path, {"run": "test"}, c["runtime"])
    backend = Backend()
    run_scheduler([job(i) for i in range(4)], c, cp, backend)
    assert backend.events.index(("add", "job-2:answer:0:0")) < backend.events.index(("finish", "job-0:answer:0:0"))
    assert cp.db.execute("SELECT count(*) FROM outcomes WHERE status='ok'").fetchone()[0] == 4
    cp.close()


def test_multiturn_resume_reuses_durable_stage(tmp_path):
    c = config()
    source = job(user_turns=["First question", "Follow-up"])
    cp = Checkpoint(tmp_path, {"run": "test"}, c["runtime"])
    backend = Backend()
    with pytest.raises(InterruptedError):
        run_scheduler([source], c, cp, backend, stop=lambda: cp.completed >= 1)
    cp.close()
    cp = Checkpoint(tmp_path, {"run": "test"}, c["runtime"])
    resumed = Backend()
    run_scheduler([source], c, cp, resumed)
    assert len(resumed.admitted) == 1
    assert resumed.admitted[0][0].endswith("answer:1:0")
    assert resumed.admitted[0][1][1]["content"] == "Fresh response."
    cp.close()
    with pytest.raises(ValueError, match="identity differs"):
        Checkpoint(tmp_path, {"run": "changed"}, c["runtime"])


def test_original_safety_prompts_context_and_truncation(tmp_path):
    c = config()
    source = job(mix="safety", task="refusal", subtype="harmful_english", prompt="Original English request")
    cp = Checkpoint(tmp_path / "original", {}, c["runtime"])
    backend = Backend()
    run_scheduler([source], c, cp, backend)
    assert backend.admitted[0][1] == [{"role": "user", "content": "Original English request"}]
    record = json.loads(cp.db.execute("SELECT candidate FROM outcomes").fetchone()[0])
    assert "input_transformation" not in record
    cp.close()
    for name, backend in [("context_limit", Backend(reject=True)), ("truncated", Backend({"job-0:answer:0:0": envelope(reason="length")}))]:
        cp = Checkpoint(tmp_path / name, {}, c["runtime"])
        run_scheduler([job()], c, cp, backend)
        assert cp.db.execute("SELECT status,kind FROM outcomes").fetchone() == ("rejected", name)
        cp.close()


def test_tool_fixture_requires_matching_arguments_and_continues(tmp_path):
    c = config()
    fixture = {"user_turn_index": 0, "name": "forecast", "arguments": {"city": "Singapore"}, "result": {"temperature": 30}}
    source = job(task="tool", subtype="multi_step", tools=[{"name": "forecast", "parameters": {"type": "object"}}], verification={"tool_fixtures": [fixture]})
    call = {"id": "call-1", "type": "function", "function": {"name": "forecast", "arguments": '{"city":"Singapore"}'}}
    backend = Backend({"job-0:answer:0:0": envelope(text="", calls=[call])})
    cp = Checkpoint(tmp_path, {}, c["runtime"])
    run_scheduler([source], c, cp, backend)
    assert backend.admitted[1][1][-1]["role"] == "tool"
    assert backend.admitted[1][1][-1]["tool_call_id"] == "call-1"
    # Each stored request keeps the exact per-request sampling seed it was sent with.
    stored = dict(cp.db.execute("SELECT id,seed FROM calls"))
    assert stored == {key: sampling["seed"] for key, _, _, sampling in backend.admitted}
    cp.close()
    wrong = Backend({"job-0:answer:0:0": envelope(text="", calls=[{**call, "function": {"name": "forecast", "arguments": '{"city":"Paris"}'}}])})
    cp = Checkpoint(tmp_path / "mismatch", {}, c["runtime"])
    run_scheduler([source], c, cp, wrong)
    assert cp.db.execute("SELECT status,kind FROM outcomes").fetchone() == ("rejected", "tool_mismatch")
    cp.close()


def test_whole_groups_have_stable_worker_assignment():
    for i in range(100):
        a = job(i); b = {**a, "id": "different"}
        assert shard_for(a, 2) == shard_for(b, 2)
    assert {shard_for(job(i), 2) for i in range(100)} == {0, 1}


def fake_preparation(monkeypatch):
    import singlish.data.replay_prepare as prep
    from data import pull_external as pull
    monkeypatch.setattr(prep, "resolve_model", lambda c, cache: deepcopy(c))
    monkeypatch.setattr("singlish.data.decontaminate.load_benchmarks", lambda *a: ([], "frozen-benchmarks"))
    monkeypatch.setattr("singlish.data.decontaminate.E5Encoder", lambda *a: None)
    monkeypatch.setattr("singlish.data.decontaminate.BenchmarkScreen", lambda *a: None)
    def collect(name, spec, seed, smoke, seen, screen=None, adjudicator=None, *, excluded_ids=()):
        rows = []
        for stratum, count in spec["quotas"].items():
            for i in range(count):
                key = f"{seed}-{name}-{stratum}-{i}"
                rows.append({"id": key, "source_group_id": key, "stratum": stratum, "prompt": f"Question {key}"})
        return rows, spec["quotas"], {}, {row["prompt"] for row in rows}
    monkeypatch.setattr(pull, "collect", collect)


def test_cpu_prepare_counts_resume_and_fingerprint(tmp_path, monkeypatch):
    fake_preparation(monkeypatch)
    c = config()
    directory = Path(prepare(tmp_path, "prep-1", c, profile="main"))
    manifest = verify_preparation(directory, tmp_path)
    assert (manifest["training_count"], manifest["heldout_count"], manifest["planned"]) == (3960, 652, 2660)
    assert prepare(tmp_path, "prep-1", c, profile="main") == str(directory)
    c["sampling"]["temperature"] = 0.5
    with pytest.raises(ValueError, match="differs"):
        prepare(tmp_path, "prep-1", c, profile="main")
    (directory / "prepared_inputs.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="jobs changed"):
        verify_preparation(directory, tmp_path)


def test_missing_benchmarks_block_before_pulling(tmp_path, monkeypatch):
    from data import pull_external as pull
    monkeypatch.setattr(pull, "run_sources", lambda *a, **kw: pytest.fail("must not pull without benchmarks"))
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare(tmp_path, "missing-benchmarks", config())


def test_merge_requires_exhaustive_valid_shards(tmp_path):
    c = config()
    jobs = [job(i, shard=i) for i in range(2)]
    (tmp_path / "prepared_inputs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (tmp_path / "resolved_vllm_config.yaml").write_text(yaml.safe_dump(c))
    (tmp_path / "manifest.json").write_text(json.dumps({"identity": {"run": "test"}}))
    for i in range(2):
        cp = Checkpoint(tmp_path / "shards" / str(i), {"run": "test", "shard": i}, c["runtime"])
        if i == 0:
            run_scheduler([jobs[i]], c, cp, Backend())
        cp.close()
    with pytest.raises(ValueError, match="Missing 1"):
        merge(tmp_path)
    cp = Checkpoint(tmp_path / "shards/1", {"run": "test", "shard": 1}, c["runtime"])
    run_scheduler([jobs[1]], c, cp, Backend())
    cp.close()
    with sqlite3.connect(tmp_path / "shards/1/checkpoint.sqlite3") as db:
        db.execute("UPDATE outcomes SET id='job-0'")
    with pytest.raises(ValueError, match="Duplicate"):
        merge(tmp_path)
    assert not (tmp_path / "candidates.jsonl").exists()
    with sqlite3.connect(tmp_path / "shards/1/checkpoint.sqlite3") as db:
        db.execute("UPDATE outcomes SET id='job-1'")
    merge(tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == {"ok": 2}
    assert report["pending"] == 0
    with pytest.raises(ValueError, match="already published"):
        merge(tmp_path)


def merge_fixture(tmp_path, outcomes):
    c = config()
    jobs = [job(i, shard=0, source_dataset=f"source-{i % 2}") for i in range(len(outcomes))]
    (tmp_path / "prepared_inputs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (tmp_path / "resolved_vllm_config.yaml").write_text(yaml.safe_dump({**c, "execution": {**c["execution"], "num_workers": 1}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"identity": {"run": "test"}}))
    cp = Checkpoint(tmp_path / "shards/0", {"run": "test", "shard": 0}, c["runtime"])
    outputs = {f"job-{i}:answer:0:0": envelope(reason=reason) for i, reason in enumerate(outcomes)}
    run_scheduler(jobs, c, cp, Backend(outputs))
    cp.close()
    return jobs


def test_merge_publishes_candidates_last_with_kinds_and_resume_aware_throughput(tmp_path, monkeypatch):
    import singlish.data.generate as generate
    from singlish.serve.offline_replay import append_attempt
    merge_fixture(tmp_path, ["stop", "length", "stop", "length"])
    for attempt, seconds in (("a", 10.0), ("b", 30.0)):
        append_attempt(tmp_path / "attempts.json", {"attempt": attempt, "seconds": seconds})
        append_attempt(tmp_path / "shards/0/timing.json", {"attempt": attempt, "seconds": seconds - 1})
    append_attempt(tmp_path / "shards/0/spec_decode.json", {"attempt": "a", "available": True, "drafts": 10, "draft_tokens": 30, "accepted_tokens": 15})
    append_attempt(tmp_path / "shards/0/spec_decode.json", {"attempt": "b", "available": False, "reason": "unsupported"})
    order, real = [], generate.atomic_write
    monkeypatch.setattr(generate, "atomic_write", lambda path, chunks: (order.append(Path(path).name), real(path, chunks)))
    merge(tmp_path)
    assert order == ["rejected.jsonl", "report.json", "candidates.jsonl"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["by_kind"] == {"truncated": 2}
    assert report["per_source_by_kind"] == {"source-0": {"ok": 2}, "source-1": {"truncated": 2}}
    assert (report["attempts"], report["seconds_total"], report["last_attempt_seconds"]) == (2, 40.0, 30.0)
    assert report["jobs_per_second"] == 4 / 40
    assert report["output_tokens_per_second"] == report["usage"]["completion_tokens"] / 40
    assert report["per_worker"]["0"]["seconds_total"] == 38.0
    assert report["spec_decode"]["acceptance_rate"] == 0.5 and report["spec_decode"]["attempts_unavailable"] == 1
    assert [json.loads(line)["kind"] for line in (tmp_path / "rejected.jsonl").read_text().splitlines()] == ["truncated", "truncated"]


def test_native_adapter_normalizes_tools_checks_budget_and_preserves_raw_output():
    from types import SimpleNamespace
    from singlish.serve.offline_replay import VLLMBackend
    c = config()
    backend = VLLMBackend.__new__(VLLMBackend)
    backend.config = c
    rendered, submitted = [], []
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            rendered.append((messages, kwargs))
            return [1, 2, 3]
    class Parser:
        def __init__(self, tokenizer): pass
        def adjust_request(self, request): return request
        def set_prompt_token_ids(self, ids): assert ids == [1, 2, 3]
        def parse(self, text, request, **kwargs):
            assert kwargs["model_output_token_ids"] == [4, 5]
            assert text == "native-output"
            return "task reasoning", "answer", [{"id": None, "function": {"name": "forecast", "arguments": '{"city":"Singapore"}'}}]
    backend.tokenizer, backend.Parser = Tokenizer(), Parser
    backend.Request = lambda **kwargs: SimpleNamespace(**kwargs)
    backend.SamplingParams = lambda **kwargs: kwargs
    backend.final_only = "FINAL_ONLY"
    output = SimpleNamespace(request_id="request", finished=True, outputs=[SimpleNamespace(text="native-output", token_ids=[4, 5], finish_reason="stop")])
    backend.engine = SimpleNamespace(add_request=lambda *args: submitted.append(args), step=lambda: [output])
    backend.requests = {}
    messages = [{"role": "user", "content": "Forecast?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "previous", "function": {"name": "forecast", "arguments": '{"city":"Singapore"}'}}]},
        {"role": "tool", "tool_call_id": "previous", "content": "30"}]
    backend.add("request", messages, {"tools": [{"name": "forecast", "parameters": {}}], "reasoning_effort": "low"}, {**c["sampling"], "seed": 123})
    assert rendered[0][0][1]["tool_calls"][0]["function"]["arguments"] == {"city": "Singapore"}
    assert isinstance(messages[1]["tool_calls"][0]["function"]["arguments"], str)
    assert rendered[0][1]["reasoning_effort"] == "low"
    assert submitted[0][2]["skip_special_tokens"] is False
    assert submitted[0][2]["output_kind"] == "FINAL_ONLY"
    key, result = backend.step()[0]
    assert result["raw_generation"]["token_ids"] == [4, 5]
    assert result["choices"][0]["message"]["reasoning_content"] == "task reasoning"
    assert result["choices"][0]["message"]["tool_calls"][0]["id"]
    def broken(self, *args, **kwargs):
        raise AttributeError("parser internals changed")
    Parser.parse = broken
    backend.add("request-2", messages, {"tools": [], "reasoning_effort": "none"}, {**c["sampling"], "seed": 1})
    output.request_id = "request-2"
    _, result = backend.step()[0]
    assert result["parse_error"] == "native_parser: AttributeError: parser internals changed"
    assert result["raw_generation"]["text"] == "native-output"
    c["engine"]["max_model_len"] = 2050
    with pytest.raises(ContextLimit):
        backend.add("too-long", messages, {"tools": [], "reasoning_effort": "none"}, c["sampling"])
    assert len(submitted) == 2


def test_checkpoint_publishes_after_request_interval(tmp_path):
    c = config(); c["runtime"]["checkpoint_every_requests"] = 1
    commits = []
    cp = Checkpoint(tmp_path, {}, c["runtime"], commit=lambda: commits.append(True), jobs=[job()])
    cp.save_call("request", "fingerprint", 7, envelope())
    cp.publish()
    assert commits == [True]
    assert (tmp_path / "checkpoint.sqlite3").exists()
    assert json.loads((tmp_path / "progress.json").read_text())["pending"] == 1
    cp.close()


def test_collect_excludes_training_group_even_with_different_prompt(monkeypatch):
    from data import pull_external as pull
    monkeypatch.setattr(pull, "hub_rows", lambda spec: (row for row in [("file:0", {"id": "same", "prompt": "Different prompt"}),
                                                               ("file:1", {"id": "fresh", "prompt": "Fresh prompt"})]))
    monkeypatch.setattr(pull, "shuffled_rows", lambda rows, seed: rows)
    monkeypatch.setitem(pull.TRANSFORMS, "test", lambda row, spec: ({"prompt": row["prompt"]}, ("one",)))
    spec = {"revision": "rev", "repo": "test", "license": "test", "quotas": {"one": 1}}
    rows, _, rejected, _ = pull.collect("test", spec, 43, False, set(), excluded_ids={"test:rev:same"})
    assert rows[0]["upstream_ref"] == "fresh"
    assert rejected["excluded_training_identity"] == 1


class Store(dict):
    """modal.Dict-shaped store for lease tests."""

    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


def test_lease_blocks_live_holder_expires_stale_holder_and_detects_takeover():
    from singlish.serve.replay_run import Lease, LeaseLost, release_lease
    now = [0.0]
    options = dict(heartbeat_seconds=100, expiry_seconds=1000, clock=lambda: now[0], sleep=lambda s: None)
    store = Store()
    first = Lease(store, "generation:run", **options).acquire()
    now[0] = 500.0
    with pytest.raises(RuntimeError, match="occupied"):
        Lease(store, "generation:run", **options).acquire()
    first.heartbeat()
    assert store["generation:run"]["heartbeat_at"] == 500.0 and store["generation:run"]["acquired_at"] == 0.0
    now[0] = 1600.0  # first holder stopped heartbeating: stale
    second = Lease(store, "generation:run", **options).acquire()
    first.heartbeat()
    with pytest.raises(LeaseLost):
        first.check()
    first.release()
    assert store["generation:run"]["owner"] == second.owner
    with pytest.raises(ValueError, match="--force"):
        release_lease(store, "generation:run")
    assert release_lease(store, "generation:run", force=True)["owner"] == second.owner
    second.release()
    assert "generation:run" not in store


def test_wait_for_start_requires_matching_attempt(tmp_path):
    from singlish.serve.offline_replay import wait_for_start
    path = tmp_path / "start.json"
    path.write_text(json.dumps({"attempt": "old"}))
    now = [0.0]
    def clock():
        now[0] += 1
        return now[0]
    with pytest.raises(TimeoutError):
        wait_for_start(path, "new", 3, poll=0, clock=clock)
    path.write_text(json.dumps({"attempt": "new"}))
    wait_for_start(path, "new", 3, poll=0, clock=clock)


class FakeWorker:
    """Passes smoke after `delay` polls (or exits with `code` there), then runs once start.json names its attempt."""

    def __init__(self, run_dir, shard, attempt, delay, events, code=0):
        self.directory, self.start = run_dir / "shards" / str(shard), run_dir / "shards" / "start.json"
        self.shard, self.attempt, self.delay, self.events, self.code = shard, attempt, delay, events, code
        self.returncode = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        self.delay -= 1
        if self.delay == 0:
            if self.code:
                self.returncode = self.code  # smoke failure
                return self.returncode
            (self.directory / "ready.json").write_text(json.dumps({"attempt": self.attempt}))
            self.events.append(("ready", self.shard))
        if self.start.exists() and json.loads(self.start.read_text())["attempt"] == self.attempt:
            self.events.append(("run", self.shard))
            self.returncode = 0
        return self.returncode


def supervised_run(tmp_path, delays, codes=(0, 0), lease=None):
    from singlish.serve.replay_run import supervise
    tmp_path.mkdir(parents=True, exist_ok=True)
    c = config()
    jobs = [job(i, shard=i) for i in range(2)]
    (tmp_path / "prepared_inputs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (tmp_path / "resolved_vllm_config.yaml").write_text(yaml.safe_dump(c))
    (tmp_path / "manifest.json").write_text(json.dumps({"identity": {"run": "test"}}))
    for i in range(2):
        cp = Checkpoint(tmp_path / "shards" / str(i), {"run": "test", "shard": i}, c["runtime"])
        run_scheduler([jobs[i]], c, cp, Backend())
        cp.close()
    (tmp_path / "shards/start.json").write_text(json.dumps({"attempt": "stale"}))
    events, stopped = [], []
    launch = lambda run_dir, shard, attempt: (FakeWorker(run_dir, shard, attempt, delays[shard], events, codes[shard]), open(tmp_path / f"log{shard}", "w"))
    report = supervise(tmp_path, c, attempt="attempt-1", lease=lease, launch=launch, stop=stopped.append, sleep=lambda s: None)
    return report, events, stopped


def test_supervisor_releases_workload_only_after_every_smoke_test(tmp_path):
    report, events, stopped = supervised_run(tmp_path, delays=(1, 4))
    assert events.index(("ready", 1)) < events.index(("run", 0))
    assert report["status"] == {"ok": 2} and report["attempts"] == 1
    assert (tmp_path / "candidates.jsonl").exists() and len(stopped) == 1


def test_supervisor_fails_on_worker_failure_and_lost_lease(tmp_path):
    with pytest.raises(RuntimeError, match="worker 1 failed"):
        supervised_run(tmp_path / "failed", delays=(1, 5), codes=(0, 3))
    assert not (tmp_path / "failed/candidates.jsonl").exists()
    assert json.loads((tmp_path / "failed/attempts.json").read_text())["attempts"][0]["attempt"] == "attempt-1"
    from singlish.serve.replay_run import LeaseLost
    class Lost:
        def check(self):
            raise LeaseLost("taken over")
    with pytest.raises(LeaseLost):
        supervised_run(tmp_path / "lost", delays=(1, 1), lease=Lost())


def test_benchmark_upload_is_atomic_and_writes_checksums_last(tmp_path, monkeypatch):
    import singlish.serve.replay_run as run
    monkeypatch.setattr("singlish.data.decontaminate.load_benchmarks", lambda root, splits: ([], "benchmark-hash"))
    order, real = [], run.atomic_write_bytes
    monkeypatch.setattr(run, "atomic_write_bytes", lambda path, payload: (order.append(Path(path).name), real(path, payload)))
    files = {"CHECKSUMS": b"sums", "singlish/sg_gen/dev/data.jsonl": b"{}\n"}
    assert run.write_benchmarks(files, tmp_path, []) == "benchmark-hash"
    assert order == ["data.jsonl", "CHECKSUMS"]
    assert run.write_benchmarks(files, tmp_path, []) == "benchmark-hash" and len(order) == 2
    with pytest.raises(ValueError, match="differs"):
        run.write_benchmarks({**files, "CHECKSUMS": b"changed"}, tmp_path, [])
    with pytest.raises(ValueError, match="Unsafe"):
        run.write_benchmarks({"../escape.jsonl": b""}, tmp_path, [])
    monkeypatch.setattr(run.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        real(tmp_path / "partial/data.jsonl", b"payload")
    assert list((tmp_path / "partial").iterdir()) == []


def test_preflight_status_reports_sealed_runs(tmp_path):
    from singlish.serve.replay_run import run_status
    (tmp_path / "manifest.json").write_text(json.dumps({"identity": {"run": "test"}}))
    assert run_status(tmp_path) == "incomplete"
    (tmp_path / "candidates.jsonl").write_text("")
    (tmp_path / "report.json").write_text(json.dumps({"identity": {"run": "test"}}))
    assert run_status(tmp_path) == "complete"
    (tmp_path / "report.json").write_text(json.dumps({"identity": {"run": "other"}}))
    with pytest.raises(ValueError, match="does not match"):
        run_status(tmp_path)
