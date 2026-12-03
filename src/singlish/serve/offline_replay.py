"""Continuously replenished offline replay; imports CUDA only inside the worker."""

import argparse
from collections import Counter, deque
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import tempfile
import time

import yaml

from singlish.data.replay import ToolMismatch, Truncated, atomic_json, digest, replay_steps
from singlish.data.replay_prepare import file_hash
from singlish.data.schema import validate_sft_example
from singlish.utils.io import read_jsonl

START_FILE = "start.json"


class ContextLimit(ValueError):
    pass


def rejection_kind(exc):
    """Stable categories for report counts; free-text reasons stay alongside."""
    for kind, types in (("context_limit", ContextLimit), ("truncated", Truncated), ("tool_mismatch", ToolMismatch)):
        if isinstance(exc, types):
            return kind
    return "other"


class Checkpoint:
    """One local writer; consistent backups are atomically published to the Volume."""

    def __init__(self, directory, identity, runtime, commit=lambda: None, *, jobs=()):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="inkling-replay-")
        local = Path(self.temporary.name) / "checkpoint.sqlite3"
        durable = self.directory / "checkpoint.sqlite3"
        if durable.exists():
            shutil.copyfile(durable, local)
        self.db = sqlite3.connect(local)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS identity (value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, seed INTEGER NOT NULL, raw TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS outcomes (id TEXT PRIMARY KEY, status TEXT NOT NULL, kind TEXT, candidate TEXT, reason TEXT);
        """)
        existing = self.db.execute("SELECT value FROM identity").fetchone()
        if existing and json.loads(existing[0]) != identity:
            self.db.close()
            self.temporary.cleanup()
            raise ValueError("Shard identity differs; use a fresh run ID.")
        if not existing:
            with self.db:
                self.db.execute("INSERT INTO identity VALUES (?)", (json.dumps(identity, sort_keys=True),))
        self.runtime, self.commit = runtime, commit
        self.jobs = {job["id"]: job for job in jobs}
        self.completed = 0
        self.last_backup = time.monotonic()

    def cached(self, key, fingerprint):
        row = self.db.execute("SELECT fingerprint,raw FROM calls WHERE id=?", (key,)).fetchone()
        if row and row[0] != fingerprint:
            raise RuntimeError("Cached request changed; use a fresh run ID.")
        return json.loads(row[1]) if row else None

    def save_call(self, key, fingerprint, seed, raw):
        with self.db:
            self.db.execute("INSERT INTO calls VALUES (?,?,?,?)", (key, fingerprint, seed, json.dumps(raw, ensure_ascii=False)))
        self.completed += 1

    def outcome(self, job_id, status, candidate=None, reason=None, kind=None):
        if (status == "rejected") != (kind is not None):
            raise ValueError("Rejected outcomes need a kind; accepted outcomes must not have one.")
        with self.db:
            self.db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?)", (job_id, status, kind,
                json.dumps(candidate, ensure_ascii=False) if candidate else None, reason))

    def done(self, job_id):
        return self.db.execute("SELECT 1 FROM outcomes WHERE id=?", (job_id,)).fetchone() is not None

    def publish(self, force=False):
        if not force and self.completed < self.runtime["checkpoint_every_requests"] and time.monotonic() - self.last_backup < self.runtime["checkpoint_every_seconds"]:
            return
        staged = self.directory / "checkpoint.sqlite3.tmp"
        with sqlite3.connect(staged) as backup:
            self.db.backup(backup)
        os.replace(staged, self.directory / "checkpoint.sqlite3")
        states = dict(self.db.execute("SELECT id,status FROM outcomes"))
        atomic_json(self.directory / "progress.json", {"status": dict(Counter(states.values())),
            "planned": len(self.jobs), "pending": len(set(self.jobs) - set(states)),
            "per_source": per_source_counts(self.jobs, lambda key: states.get(key, "pending")),
            "cached_requests": self.db.execute("SELECT count(*) FROM calls").fetchone()[0]})
        self.commit()
        self.completed, self.last_backup = 0, time.monotonic()

    def close(self):
        try:
            self.publish(force=True)
        finally:
            self.db.close()
            self.temporary.cleanup()


def per_source_counts(jobs, value):
    """Counter of value(job_id) per source dataset, for progress and reports."""
    return {name: dict(Counter(value(key) for key, job in jobs.items() if job["source_dataset"] == name))
            for name in sorted({job["source_dataset"] for job in jobs.values()})}


def request_identity(job, stage, messages, kwargs, config):
    seed = int(digest([config["runtime"]["seed"], job["source_id"], stage])[:8], 16)
    sampling = {**config["sampling"], "seed": seed}
    return digest({"messages": messages, **kwargs, "sampling": sampling}), sampling


def next_request(job, checkpoint, config, max_tool_steps):
    """Replay cached transitions to reconstruct state without repeating inference."""
    steps = replay_steps(job, config["model"]["name_or_path"], max_tool_steps=max_tool_steps)
    try:
        request = next(steps)
        while True:
            stage, messages, kwargs = request
            key = f"{job['id']}:{stage}"
            fingerprint, sampling = request_identity(job, stage, messages, kwargs, config)
            raw = checkpoint.cached(key, fingerprint)
            if raw is None:
                return key, fingerprint, deepcopy(messages), kwargs, sampling
            request = steps.send(raw)
    except StopIteration as completed:
        validate_sft_example(completed.value)
        checkpoint.outcome(job["id"], "ok", completed.value)
        return None
    finally:
        steps.close()


class VLLMBackend:
    """Pin all version-sensitive engine/parser calls to this small adapter."""

    def __init__(self, config):
        from vllm import EngineArgs, LLMEngine, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from vllm.parser import ParserManager
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        self.config, self.SamplingParams = config, SamplingParams
        self.final_only, self.Request = RequestOutputKind.FINAL_ONLY, ChatCompletionRequest
        model = config["model"]
        self.engine = LLMEngine.from_engine_args(EngineArgs(
            model=model["local_path"], tokenizer=model["tokenizer_local_path"],
            seed=config["runtime"]["seed"], **config["engine"]))
        self.tokenizer = self.engine.get_tokenizer()
        if digest(self.tokenizer.chat_template) != model["chat_template_sha256"]:
            raise RuntimeError("Engine native template differs from CPU preparation.")
        self.Parser = ParserManager.get_parser(
            tool_parser_name=config["parsing"]["tool_parser"],
            reasoning_parser_name=config["parsing"]["reasoning_parser"],
            enable_auto_tools=True, model_name=model["name_or_path"], tokenizer=self.tokenizer)
        if self.Parser is None:
            raise RuntimeError("Configured native parsers are unavailable.")
        self.requests = {}

    def add(self, key, messages, kwargs, sampling):
        messages = deepcopy(messages)
        for message in messages:
            for call in message.get("tool_calls", []):
                arguments = call["function"]["arguments"]
                if isinstance(arguments, str):
                    call["function"]["arguments"] = json.loads(arguments)
        tools = [tool if "function" in tool else {"type": "function", "function": tool} for tool in kwargs.get("tools") or []]
        ids = self.tokenizer.apply_chat_template(messages, tools=tools or None,
            reasoning_effort=kwargs["reasoning_effort"], tokenize=True, add_generation_prompt=True)
        if len(ids) + sampling["max_tokens"] > self.config["engine"]["max_model_len"]:
            raise ContextLimit("context_limit: prompt plus output allowance exceeds max_model_len; no truncation performed")
        request = self.Request(model=self.config["model"]["name_or_path"], messages=messages,
            tools=tools or None, tool_choice="auto" if tools else "none", reasoning_effort=kwargs["reasoning_effort"])
        parser = self.Parser(self.tokenizer)
        request = parser.adjust_request(request)
        parser.set_prompt_token_ids(ids)
        self.requests[key] = request, parser, len(ids)
        self.engine.add_request(key, {"prompt_token_ids": ids}, self.SamplingParams(**sampling,
            skip_special_tokens=False, output_kind=self.final_only))

    def step(self):
        completed = []
        for output in self.engine.step():
            if not output.finished:
                continue
            request, parser, prompt_count = self.requests.pop(output.request_id)
            if len(output.outputs) != 1:
                raise RuntimeError("Expected one completion per request.")
            item = output.outputs[0]
            raw = {"text": item.text, "token_ids": list(item.token_ids), "finish_reason": item.finish_reason}
            envelope = {"raw_generation": raw, "usage": {"prompt_tokens": prompt_count, "completion_tokens": len(item.token_ids)}}
            try:
                reasoning, content, calls = parser.parse(item.text, request, enable_auto_tools=bool(request.tools),
                    model_output_token_ids=item.token_ids)
                normalized = []
                for index, call in enumerate(calls or []):
                    value = call.model_dump() if hasattr(call, "model_dump") else dict(call)
                    # Some parser adapters expose a FunctionCall instead of ToolCall.
                    if "function" not in value:
                        value = {"id": value.get("id"), "type": "function", "function": {k: v for k, v in value.items() if k not in {"id", "type"}}}
                    if not value.get("id"):
                        value["id"] = f"call_{digest([output.request_id, index])[:20]}"
                    normalized.append(value)
                envelope["choices"] = [{"finish_reason": item.finish_reason,
                    "message": {"role": "assistant", "content": content or "", "reasoning_content": reasoning or "",
                                **({"tool_calls": normalized} if normalized else {})}}]
            except Exception as exc:  # Any native-parser failure rejects this input, not the worker.
                envelope["parse_error"] = f"native_parser: {type(exc).__name__}: {exc}"
            completed.append((output.request_id, envelope))
        return completed

    SPEC_DECODE_METRICS = {"vllm:spec_decode_num_drafts": "drafts", "vllm:spec_decode_num_draft_tokens": "draft_tokens",
                           "vllm:spec_decode_num_accepted_tokens": "accepted_tokens"}

    def metrics(self):
        """Cumulative speculative-decoding counters for this engine, where the runtime exposes them."""
        try:
            values = self.engine.get_metrics()
        except Exception as exc:
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
        result = {self.SPEC_DECODE_METRICS[m.name]: m.value for m in values
                  if m.name in self.SPEC_DECODE_METRICS and isinstance(getattr(m, "value", None), (int, float))}
        return {"available": bool(result), **result}

    def close(self):
        self.engine.engine_core.shutdown()


def run_scheduler(jobs, config, checkpoint, backend, *, max_tool_steps=20, stop=lambda: False):
    waiting = deque(job for job in jobs if not checkpoint.done(job["id"]))
    active = {}
    while waiting or active:
        if stop():
            raise InterruptedError("Worker stopping; completed requests will be checkpointed.")
        while waiting and len(active) < config["engine"]["max_num_seqs"]:
            job = waiting.popleft()
            try:
                request = next_request(job, checkpoint, config, max_tool_steps)
                if request is None:
                    continue
                key, fingerprint, messages, kwargs, sampling = request
                backend.add(key, messages, kwargs, sampling)
            except (ValueError, TypeError, KeyError) as exc:
                checkpoint.outcome(job["id"], "rejected", reason=str(exc), kind=rejection_kind(exc))
            else:
                active[key] = job, fingerprint, sampling["seed"]
        if active:
            for key, raw in backend.step():
                job, fingerprint, seed = active.pop(key)
                checkpoint.save_call(key, fingerprint, seed, raw)
                if raw.get("parse_error"):
                    checkpoint.outcome(job["id"], "rejected", reason=raw["parse_error"], kind="parse_error")
                else:
                    # Continuations join the ready queue without waiting for unrelated requests.
                    waiting.appendleft(job)
        checkpoint.publish()


def smoke(backend, config):
    """Runtime probes are separate from training jobs and never enter candidates."""
    tool = {"name": "echo_probe", "description": "Echo a value.", "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}}
    probes = [([{ "role": "user", "content": "Reply with hello."}], None, "none"),
              ([{ "role": "user", "content": "What is 2 + 2?"}], None, "low"),
              ([{ "role": "user", "content": "Use echo_probe with value hello."}], [tool], "none")]
    for index, (messages, tools, effort) in enumerate(probes):
        backend.add(f"smoke-{index}", messages, {"tools": tools, "reasoning_effort": effort}, {**config["sampling"], "seed": config["runtime"]["seed"] + index})
    remaining = len(probes)
    while remaining:
        for key, raw in backend.step():
            from singlish.data.replay import response_message
            if raw.get("parse_error"):
                raise RuntimeError(raw["parse_error"])
            message = response_message(raw)
            if key == "smoke-2" and not message.get("tool_calls"):
                raise RuntimeError("Native tool smoke probe did not return a structured tool call.")
            remaining -= 1


def append_attempt(path, entry):
    """Per-attempt records accumulate across resumes; one entry per attempt ID."""
    path = Path(path)
    attempts = json.loads(path.read_text())["attempts"] if path.exists() else []
    attempts = [item for item in attempts if item["attempt"] != entry["attempt"]] + [entry]
    atomic_json(path, {"attempts": attempts})


def read_attempts(path):
    path = Path(path)
    return json.loads(path.read_text())["attempts"] if path.exists() else []


def wait_for_start(path, attempt, deadline, stop=lambda: False, poll=1.0, clock=time.monotonic):
    """Barrier: full workloads begin only after every worker passed its smoke probes."""
    path = Path(path)
    while True:
        if path.exists() and json.loads(path.read_text()).get("attempt") == attempt:
            return
        if stop():
            raise InterruptedError("Worker stopped before the start barrier.")
        if clock() > deadline:
            raise TimeoutError("Start barrier not released before the startup timeout.")
        time.sleep(poll)


def run_worker(run_dir, shard, attempt, *, commit=lambda: None):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = yaml.safe_load((run_dir / "resolved_vllm_config.yaml").read_text())
    if digest(config) != manifest["identity"]["config_sha256"] or file_hash(run_dir / "prepared_inputs.jsonl") != manifest["identity"]["jobs_sha256"]:
        raise ValueError("Run inputs changed.")
    directory = run_dir / "shards" / str(shard)
    jobs = [job for job in read_jsonl(run_dir / "prepared_inputs.jsonl") if job["shard"] == shard]
    stopping = False
    def stop_handler(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    checkpoint = Checkpoint(directory, {**manifest["identity"], "shard": shard}, config["runtime"], commit, jobs=jobs)
    backend = None
    started = time.monotonic()
    try:
        backend = VLLMBackend(config)
        smoke(backend, config)
        atomic_json(directory / "ready.json", {"attempt": attempt, "pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()})
        commit()
        wait_for_start(run_dir / "shards" / START_FILE, attempt, started + config["runtime"]["startup_timeout_seconds"], stop=lambda: stopping)
        run_scheduler(jobs, config, checkpoint, backend, max_tool_steps=manifest["max_tool_steps"], stop=lambda: stopping)
    finally:
        try:
            checkpoint.close()
            append_attempt(directory / "timing.json", {"attempt": attempt, "seconds": time.monotonic() - started})
            if backend is not None:
                # Counters are cumulative per engine process, so one entry per attempt.
                append_attempt(directory / "spec_decode.json", {"attempt": attempt, **backend.metrics()})
            commit()
        finally:
            if backend is not None:
                backend.close()


SPEC_FIELDS = ("drafts", "draft_tokens", "accepted_tokens")


def spec_decode_summary(attempts):
    available = [item for item in attempts if item.get("available")]
    totals = {field: sum(item.get(field, 0) for item in available) for field in SPEC_FIELDS}
    return {"attempts_reported": len(available), "attempts_unavailable": len(attempts) - len(available), **totals,
            "acceptance_rate": totals["accepted_tokens"] / totals["draft_tokens"] if totals["draft_tokens"] else None,
            "accepted_per_draft": totals["accepted_tokens"] / totals["drafts"] if totals["drafts"] else None}


def rate(value, seconds):
    return value / seconds if seconds else None


def merge(run_dir):
    """Publish a complete, non-overlapping set of terminal outcomes exactly once.

    rejected.jsonl and report.json are written first; candidates.jsonl is written last
    and seals the run, so a reader that sees it also sees the matching report.
    """
    run_dir = Path(run_dir)
    if (run_dir / "candidates.jsonl").exists():
        raise ValueError("Run already published (candidates.jsonl seals it); use a fresh run ID to regenerate.")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = yaml.safe_load((run_dir / "resolved_vllm_config.yaml").read_text())
    jobs = {job["id"]: job for job in read_jsonl(run_dir / "prepared_inputs.jsonl")}
    outcomes, usage, per_worker, spec_attempts = {}, Counter(), {}, []
    for shard in range(config["execution"]["num_workers"]):
        directory = run_dir / "shards" / str(shard)
        path = directory / "checkpoint.sqlite3"
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
            identity = json.loads(db.execute("SELECT value FROM identity").fetchone()[0])
            if identity != {**manifest["identity"], "shard": shard}:
                raise ValueError("Shard identity mismatch.")
            rows = list(db.execute("SELECT id,status,kind,candidate,reason FROM outcomes"))
            for key, status, kind, candidate, reason in rows:
                if key in outcomes or key not in jobs or jobs[key]["shard"] != shard or status not in {"ok", "rejected"}:
                    raise ValueError("Duplicate, unexpected or misassigned shard outcome.")
                record = json.loads(candidate) if candidate else None
                if status == "ok":
                    validate_sft_example(record)
                outcomes[key] = status, kind, record, reason
            shard_usage = Counter()
            for (raw,) in db.execute("SELECT raw FROM calls"):
                shard_usage.update({k: v for k, v in json.loads(raw).get("usage", {}).items() if type(v) is int})
        usage.update(shard_usage)
        seconds = sum(item["seconds"] for item in read_attempts(directory / "timing.json"))
        shard_spec = read_attempts(directory / "spec_decode.json")
        spec_attempts.extend(shard_spec)
        per_worker[str(shard)] = {"status": dict(Counter(row[1] for row in rows)),
            "by_kind": dict(Counter(row[2] for row in rows if row[2])), "seconds_total": seconds,
            "jobs_per_second": rate(len(rows), seconds), "usage": dict(shard_usage),
            "output_tokens_per_second": rate(shard_usage.get("completion_tokens", 0), seconds),
            "spec_decode": spec_decode_summary(shard_spec)}
    if set(outcomes) != set(jobs):
        raise ValueError(f"Missing {len(set(jobs) - set(outcomes))} terminal outcomes; resume the run.")
    attempts = read_attempts(run_dir / "attempts.json")
    seconds_total = sum(item["seconds"] for item in attempts)
    last = attempts[-1]["seconds"] if attempts else None
    from singlish.data.generate import atomic_write
    ordered = sorted(outcomes)
    atomic_write(run_dir / "rejected.jsonl", (json.dumps({"id": key, "kind": outcomes[key][1], "reason": outcomes[key][3]}) + "\n"
        for key in ordered if outcomes[key][0] == "rejected"))
    atomic_json(run_dir / "report.json", {"planned": len(jobs), "pending": 0,
        "status": dict(Counter(v[0] for v in outcomes.values())),
        "by_kind": dict(Counter(v[1] for v in outcomes.values() if v[1])),
        "per_source": per_source_counts(jobs, lambda key: outcomes[key][0]),
        "per_source_by_kind": per_source_counts(jobs, lambda key: outcomes[key][1] or "ok"),
        "per_worker": per_worker, "usage": dict(usage),
        "attempts": len(attempts), "seconds_total": seconds_total, "last_attempt_seconds": last,
        "jobs_per_second": rate(len(jobs), seconds_total),
        "output_tokens_per_second": rate(usage.get("completion_tokens", 0), seconds_total),
        "spec_decode": spec_decode_summary(spec_attempts),
        "reasons": dict(Counter(v[3] for v in outcomes.values() if v[3])), "identity": manifest["identity"],
        "requires_quality_selection": True})
    atomic_write(run_dir / "candidates.jsonl", (json.dumps(outcomes[key][2], ensure_ascii=False) + "\n"
        for key in ordered if outcomes[key][0] == "ok"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    import modal
    volume = modal.Volume.from_name(os.environ["INKLING_ARTIFACT_VOLUME"])
    run_worker(args.run_dir, args.shard, args.attempt, commit=volume.commit)
