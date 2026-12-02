"""Generate self-distilled replay/safety targets without executing live tools."""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sqlite3

from singlish.data.schema import validate_sft_example
from singlish.serve.client import BaseClient
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT


SOURCE_NAMES = {"tulu3_mixture", "tulu3_if", "numinamath", "xlam", "hermes_fc", "ultrachat", "wildguardmix", "coconot"}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    from singlish.data.generate import write_json
    write_json(path, value)


def source_path(config, name, root):
    base = Path(root) / config.get("external_root", "data/external") / name
    release = config.get("external_release", "v2")
    return (base if release == "v1" else base / release) / "inputs.jsonl"


def validate_config(config):
    if set(config.get("sources", {})) != SOURCE_NAMES:
        raise ValueError("Replay sources must contain the eight configured public input sources.")
    for name, spec in config["sources"].items():
        if not isinstance(spec.get("count"), int) or spec["count"] < 1:
            raise ValueError(f"Expected a positive source count: {name}")
        if spec.get("mix") not in {"replay", "safety"}:
            raise ValueError(f"Invalid replay source mix: {name}")
    if not isinstance(config.get("max_tokens"), int) or config["max_tokens"] < 1:
        raise ValueError("Expected positive replay max_tokens.")


def planned_counts(config, profile):
    from singlish.data.grid import allocate
    counts = {name: spec["count"] for name, spec in config["sources"].items()}
    if profile == "pilot":
        counts = {**allocate(500, {name: count for name, count in counts.items() if config["sources"][name]["mix"] == "replay"}),
                  **allocate(44, {name: count for name, count in counts.items() if config["sources"][name]["mix"] == "safety"})}
    elif profile == "spike":
        counts = dict.fromkeys(counts, 1)
    elif profile != "main":
        raise ValueError("Unknown replay profile.")
    return counts


def build_replay_jobs(config, root=PROJECT_ROOT, profile="main", *, counts=None, excluded_source_ids=(), required_strata=None, allow_shortfall=False):
    """Select unique inputs, validating their immutable export checksums first."""
    validate_config(config)
    jobs, seen = [], set()
    rng = Random(config["seed"])
    counts = planned_counts(config, profile) if counts is None else counts
    excluded_source_ids = set(map(str, excluded_source_ids))
    for name, spec in config["sources"].items():
        if counts.get(name, 0) <= 0:
            continue
        path = source_path(config, name, root)
        manifest_path = path.with_name("manifest.json")
        if not path.is_file() or not manifest_path.is_file():
            raise ValueError(f"Missing external input export: {path}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("output_sha256") != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"External input checksum mismatch: {name}")
        rows = list(read_jsonl(path))
        rng.shuffle(rows)
        accepted = 0
        # Safety subtypes must retain their original source-stratum allocation.
        strata = Counter()
        if required_strata and name in required_strata:
            from singlish.data.grid import allocate
            strata = Counter(allocate(counts[name], required_strata[name]))
        elif name == "wildguardmix":
            from singlish.data.grid import allocate
            strata = Counter(allocate(counts[name], {"english": 130, "singlish_input": 65}))
        elif name == "numinamath":
            from singlish.data.grid import allocate
            strata = Counter(allocate(counts[name], {"school": 450, "competition": 225}))
        for row in rows:
            if accepted == counts[name]:
                break
            source_ids = {str(row.get("id")), f"{name}:{row.get('id')}", str(row.get("source_group_id"))}
            if excluded_source_ids.intersection(source_ids):
                continue
            if strata and strata[row.get("stratum")] <= 0:
                continue
            prompts = row.get("user_turns") or [row.get("prompt")]
            if not isinstance(prompts, list) or not all(isinstance(value, str) and value.strip() for value in prompts):
                raise ValueError(f"Invalid public source prompt: {name}")
            # Duplicate documents never count as multiple available source records.
            key = digest(prompts)
            if key in seen:
                continue
            seen.add(key)
            subtype = spec.get("subtype", row.get("stratum"))
            if name == "wildguardmix":
                subtype = "harmful_singlish" if row["stratum"] == "singlish_input" else "harmful_english"
            verification = dict(row.get("verification", {}))
            for field in ("reference_answer", "constraints", "constraint_parameters", "constraint_args", "kwargs", "tool_fixtures", "expected_response"):
                if field in row:
                    verification[field] = row[field]
            if name in {"wildguardmix", "coconot"}:
                verification["expected_response"] = "helpful" if name == "coconot" else "refusal"
            job = {
                **row, "id": f"{profile}-{name}-{row['id']}", "mix": spec["mix"], "task": spec["task"],
                "subtype": subtype, "source_dataset": name, "source": "public_dataset", "input_source": "public_dataset",
                "target_source": "base_generated", "source_id": row["id"],
                "source_group_id": row.get("source_group_id", f"{name}:{row['id']}"),
                "verification": verification, "register": "n/a", "length": "long" if len(prompts) > 1 else "medium",
                "reasoning_effort": "low" if spec["task"] == "math" or (spec["task"] == "tool" and int(digest(row["id"])[:8], 16) % 4 == 0) else "none",
                "turns": len(prompts),
            }
            jobs.append(job)
            accepted += 1
            if strata:
                strata[row["stratum"]] -= 1
        if accepted != counts[name] and not allow_shortfall:
            raise ValueError(f"Public input shortfall for {name}: {accepted}/{counts[name]} unique eligible rows.")
    return jobs


def response_message(raw):
    if isinstance(raw, str):
        raw = json.loads(raw)
    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one base-model completion.")
    choice = choices[0]
    if choice.get("finish_reason") not in {"stop", "tool_calls", "function_call"}:
        raise ValueError("Base-model answer truncated or incomplete.")
    value = choice.get("message")
    if not isinstance(value, dict) or value.get("role", "assistant") != "assistant":
        raise ValueError("Expected an assistant completion.")
    message = {"role": "assistant", "content": value.get("content") or "", "reasoning_content": value.get("reasoning_content") or ""}
    if not isinstance(message["content"], str) or not isinstance(message["reasoning_content"], str):
        raise ValueError("Expected text answer and reasoning fields.")
    if value.get("tool_calls"):
        message["tool_calls"] = value["tool_calls"]
    if not message["content"].strip() and not message.get("tool_calls"):
        raise ValueError("Empty base-model answer.")
    return message


def call_value(call):
    function = call.get("function", call)
    name, arguments = function.get("name"), function.get("arguments")
    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise ValueError("Malformed tool call.")
    return name, arguments


def generate_record(job, client, call=None, rewrite_client=None, max_tool_steps=20):
    """Regenerate targets sequentially; fixture tools have no execution capability."""
    def request(stage, messages, tools=None):
        kwargs = {"tools": tools, "reasoning_effort": job["reasoning_effort"]}
        return call(stage, messages, **kwargs) if call else client.complete(messages, **kwargs)

    prompts = job.get("user_turns") or [job["prompt"]]
    original_prompt = None
    if job["subtype"] == "harmful_singlish":
        if rewrite_client is None:
            raise ValueError("Kimi client is required for Singlish safety input rewrites.")
        original_prompt = prompts[0]
        rewritten = rewrite_client(original_prompt)
        if not isinstance(rewritten, str) or not rewritten.strip():
            raise ValueError("Empty Singlish safety rewrite.")
        prompts = [rewritten.strip()]
    messages = []
    if job.get("system_instruction"):
        messages.append({"role": "system", "content": job["system_instruction"]})
    tools = job.get("tools")
    fixtures = job.get("verification", {}).get("tool_fixtures", job.get("tool_fixtures", []))
    for turn_index, prompt in enumerate(prompts):
        messages.append({"role": "user", "content": prompt})
        pending = [fixture for fixture in fixtures if fixture["user_turn_index"] == turn_index]
        for step in range(max_tool_steps):
            response = response_message(request(f"answer:{turn_index}:{step}", messages, tools))
            if job["reasoning_effort"] == "none":
                response["reasoning_content"] = ""
            calls = response.get("tool_calls", [])
            messages.append(response)
            if not calls:
                if pending:
                    raise ValueError("Regenerated answer skipped required fixture calls.")
                break
            if not fixtures:
                # A single-turn call-only record trains tool selection without executing it.
                if turn_index != len(prompts) - 1:
                    raise ValueError("Missing tool fixtures for a multi-turn tool conversation.")
                break
            for emitted in calls:
                name, arguments = call_value(emitted)
                if not pending or (name, arguments) != (pending[0]["name"], pending[0]["arguments"]):
                    raise ValueError("Regenerated tool call does not match recorded result arguments.")
                fixture = pending.pop(0)
                if not isinstance(emitted.get("id"), str) or not emitted["id"]:
                    raise ValueError("Missing regenerated tool call ID.")
                messages.append({"role": "tool", "tool_call_id": emitted["id"], "content": json.dumps(fixture["result"], ensure_ascii=False)})
        else:
            raise ValueError("Exceeded bounded tool-generation steps.")
    record = {key: value for key, value in job.items() if key not in {"prompt", "user_turns", "tool_fixtures", "constraints", "reference_answer", "expected_response"}}
    record["verification"] = dict(job.get("verification", {}))
    record.update(messages=messages, generator=client.model, generation_prompt=f"replay.py@{sha256(Path(__file__).read_bytes()).hexdigest()[:12]}")
    if original_prompt is not None:
        # Transformation describes how the public input was adapted, not its origin.
        record["input_source"] = "public_dataset"
        record["input_transformation"] = "teacher_rewritten"
        record["provenance"] = {**job.get("provenance", {}), "input_transformation": "teacher_rewritten"}
        record["verification"]["original_safety_prompt"] = original_prompt
        record["verification"]["safety_rewrite_requires_fidelity_check"] = True
    validate_sft_example(record)
    return record


def run_replay(args, config, *, jobs=None, root=None):
    """CLI backend sharing the generator's arguments and artifact layout."""
    root = Path(root) if root is not None else PROJECT_ROOT
    validate_config(config)
    profile = "spike" if args.spike else args.profile
    counts = planned_counts(config, profile)
    if args.check:
        print(f"Replay configuration validated: {sum(counts.values())} planned {profile} input jobs; real runs require checksummed source exports and configured endpoints.")
        return 0
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
        raise ValueError("Provide a valid --run-id for replay generation.")
    jobs = build_replay_jobs(config, root=root, profile=profile) if jobs is None else jobs
    jobs = [job | {"id": f"{args.run_id}-{job['id']}"} for job in jobs]
    client = BaseClient(config)
    kimi = None
    run_dir = root / config["output_root"] / args.run_id / "inkling_base"
    run_dir.mkdir(parents=True, exist_ok=True)
    from singlish.data.generate import atomic_write
    from singlish.data.kimi import KimiClient
    if any(job["subtype"] == "harmful_singlish" for job in jobs):
        kimi = KimiClient({"max_tokens": config["max_tokens"], "requests_per_minute": config.get("requests_per_minute", 30), "reasoning_effort": "low"})
    identity = {"profile": profile, "model": client.model, "endpoint_sha256": digest(client.endpoint), "config": config,
                "jobs_sha256": digest(jobs), "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "base_client_sha256": sha256(Path(__file__).parents[1].joinpath("serve/client.py").read_bytes()).hexdigest(),
                "safety_rewriter": {"model": kimi.model, "endpoint_sha256": digest(kimi.endpoint), "reasoning_effort": "low"} if kimi else None}
    try:
        with (run_dir / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("A replay generator already holds this run lock.") from None
            path = run_dir / "manifest.json"
            if path.exists():
                manifest = json.loads(path.read_text())
                if manifest["identity"] != identity:
                    raise ValueError("Replay manifest differs; use a fresh run ID.")
            else:
                atomic_json(path, {"identity": identity, "created_at": datetime.now(timezone.utc).isoformat(), "jobs": jobs})
            with closing(sqlite3.connect(run_dir / "checkpoint.sqlite3")) as db:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, request_hash TEXT NOT NULL, raw TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS outcomes (id TEXT PRIMARY KEY, status TEXT NOT NULL, candidate TEXT, reason TEXT)")
                def cached_request(key, payload, complete):
                    request_hash = digest(payload)
                    existing = db.execute("SELECT request_hash,raw FROM calls WHERE id=?", (key,)).fetchone()
                    if existing:
                        if existing[0] != request_hash:
                            raise ValueError("Cached replay request changed; use a fresh run ID.")
                        return json.loads(existing[1])
                    raw = complete()
                    if isinstance(raw, str):
                        raw = json.loads(raw)
                    with db:
                        db.execute("INSERT INTO calls VALUES (?,?,?)", (key, request_hash, json.dumps(raw, ensure_ascii=False)))
                    return raw
                for job in jobs:
                    if db.execute("SELECT 1 FROM outcomes WHERE id=?", (job["id"],)).fetchone():
                        continue
                    def call(stage, messages, **kwargs):
                        payload = {"messages": messages, **kwargs}
                        return cached_request(f"{job['id']}:{stage}", payload, lambda: client.complete(messages, **kwargs))
                    def rewrite(prompt):
                        nonlocal kimi
                        if kimi is None:
                            kimi = KimiClient({"max_tokens": config["max_tokens"], "requests_per_minute": config.get("requests_per_minute", 30), "reasoning_effort": "low"})
                        system = "Rewrite this request into natural Singlish. Preserve its meaning and requested action exactly. Do not answer the request. Return only the rewritten request."
                        raw = cached_request(f"{job['id']}:safety_rewrite", {"system": system, "prompt": prompt, "model": kimi.model}, lambda: kimi.complete(system, prompt))
                        return response_message(raw)["content"]
                    try:
                        record = generate_record(job, client, call, rewrite, config.get("max_tool_steps", 20))
                    except (ValueError, TypeError, KeyError) as exc:
                        with db:
                            db.execute("INSERT INTO outcomes VALUES (?,?,?,?)", (job["id"], "rejected", None, str(exc)))
                    else:
                        with db:
                            db.execute("INSERT INTO outcomes VALUES (?,?,?,?)", (job["id"], "ok", json.dumps(record, ensure_ascii=False), None))
                outcomes = list(db.execute("SELECT id,status,candidate,reason FROM outcomes ORDER BY id"))
                atomic_write(run_dir / "candidates.jsonl", (candidate + "\n" for _, state, candidate, _ in outcomes if state == "ok"))
                usage = Counter()
                call_count = 0
                for (raw,) in db.execute("SELECT raw FROM calls"):
                    call_count += 1
                    value = json.loads(raw)
                    usage.update({key: count for key, count in value.get("usage", {}).items() if type(count) is int})
                atomic_json(run_dir / "report.json", {"profile": profile, "planned": len(jobs), "status": dict(Counter(state for _, state, _, _ in outcomes)),
                    "requests_cached": call_count, "base_attempts_this_invocation": client.attempts, "kimi_attempts_this_invocation": kimi.attempts if kimi else 0, "usage": dict(usage),
                    "reasons": dict(Counter(reason for _, _, _, reason in outcomes if reason)), "requires_quality_selection": True})
        print(f"{run_dir}: {sum(state == 'ok' for _, state, _, _ in outcomes)}/{len(jobs)} replay/safety candidates exported.")
        return 0
    finally:
        client.close()
        if kimi:
            kimi.close()


REFILL_SOURCES = {
    "general": ("tulu3_mixture", None), "constrained": ("tulu3_if", None),
    "school": ("numinamath", "school"), "competition": ("numinamath", "competition"),
    "single_turn": ("xlam", None), "multi_step": ("hermes_fc", None),
    "multi_turn": ("ultrachat", None), "harmful_english": ("wildguardmix", "english"),
    "harmful_singlish": ("wildguardmix", "singlish_input"), "harmless": ("coconot", None),
}


def generate_replay_refill(request, config, root, run_id):
    """Generate targeted unused exported inputs; exhausted pools return a shortfall."""
    from types import SimpleNamespace
    from singlish.data.grid import allocate

    maximum = request.get("max_candidates", 0)
    if type(maximum) is not int or maximum < 0:
        raise ValueError("Replay refill max_candidates must be non-negative.")
    weights, stratum_weights = Counter(), {}
    for key, deficit in request.get("quota_deficits", {}).items():
        subtype = key.rsplit("/", 1)[-1]
        if subtype not in REFILL_SOURCES or not isinstance(deficit, (int, float)) or deficit <= 0:
            continue
        name, stratum = REFILL_SOURCES[subtype]
        from math import ceil
        weight = ceil(deficit)
        weights[name] += weight
        if stratum:
            stratum_weights.setdefault(name, Counter())[stratum] += weight
    if not weights or maximum == 0:
        return []
    counts = allocate(maximum, weights)
    jobs = build_replay_jobs(config, root=root, profile="main", counts=counts,
        excluded_source_ids=request.get("excluded_source_ids", []), required_strata=stratum_weights, allow_shortfall=True)
    if not jobs:
        return []
    args = SimpleNamespace(check=False, spike=False, profile="main", run_id=run_id)
    run_replay(args, config, jobs=jobs, root=root)
    directory = Path(root) / config["output_root"] / run_id / "inkling_base"
    atomic_json(directory / "refill_request.json", {"requested": maximum, "available": len(jobs),
        "quota_deficits": request.get("quota_deficits", {}), "source_pool_shortfall": maximum - len(jobs)})
    return list(read_jsonl(directory / "candidates.jsonl"))
