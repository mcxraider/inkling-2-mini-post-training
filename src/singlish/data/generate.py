"""Run the Kimi SFT teacher and export resumable candidate artifacts."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile

from jinja2 import Environment, StrictUndefined, TemplateError
import yaml

from singlish.data.authentic import apply_source_jobs
from singlish.data.grid import REGISTER_GUIDE_PHRASES, build_jobs, context_for, feature_inventory
from singlish.data.kimi import FatalRequest, KimiClient, RequestsExhausted
from singlish.data.schema import validate_chat_example
from singlish.utils.run import PROJECT_ROOT, load_experiment


ENVIRONMENT = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
FENCE = re.compile(r"\A```(?:json)?[^\S\n]*\n(.*?)\n```\Z", re.DOTALL | re.IGNORECASE)


def render_prompt(template: Path, **context: str) -> str:
    return ENVIRONMENT.from_string(template.read_text(encoding="utf-8")).render(context)


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_write(path, chunks):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(chunks)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2), "\n"))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def usage_cost_summary(records, pricing=None):
    """Sum recorded provider usage; prices are explicit assumptions, never defaults."""
    if pricing is not None and not isinstance(pricing, dict):
        raise ValueError("Pricing must be a mapping.")
    pricing = pricing or {}
    rates = {key: pricing.get(key) for key in ("input_per_million", "output_per_million")}
    for key, rate in rates.items():
        if rate is not None and (type(rate) not in (int, float) or not isfinite(rate) or rate < 0):
            raise ValueError(f"Invalid configured token price: {key}.")
    currency = pricing.get("currency", "USD")
    if not isinstance(currency, str) or not currency.strip():
        raise ValueError("Pricing currency must be nonempty text.")
    totals = Counter({key: 0 for key in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens", "cached_input_tokens")})
    missing, count = 0, 0
    for record in records:
        count += 1
        value = record.get("usage", record) if isinstance(record, dict) else None
        if not isinstance(value, dict):
            missing += 1
            continue
        def token(*keys):
            for key in keys:
                number = value.get(key)
                if type(number) is int and number >= 0:
                    return number
            return None
        incoming = token("input_tokens", "prompt_tokens")
        outgoing = token("output_tokens", "completion_tokens")
        total = token("total_tokens")
        if incoming is None or outgoing is None:
            missing += 1
        totals["input_tokens"] += incoming or 0
        totals["output_tokens"] += outgoing or 0
        totals["total_tokens"] += total if total is not None else (incoming or 0) + (outgoing or 0)
        details = value.get("output_tokens_details", value.get("completion_tokens_details", {}))
        reasoning = value.get("reasoning_tokens", details.get("reasoning_tokens") if isinstance(details, dict) else None)
        if type(reasoning) is int and reasoning >= 0:
            totals["reasoning_tokens"] += reasoning
        details = value.get("input_tokens_details", value.get("prompt_tokens_details", {}))
        cached = value.get("cached_input_tokens", details.get("cached_tokens") if isinstance(details, dict) else None)
        if type(cached) is int and cached >= 0:
            totals["cached_input_tokens"] += cached
    priced = all(rate is not None for rate in rates.values())
    estimate = ((totals["input_tokens"] * rates["input_per_million"] + totals["output_tokens"] * rates["output_per_million"]) / 1_000_000) if priced and missing == 0 else None
    return {
        **totals, "records": count, "records_with_incomplete_usage": missing,
        "pricing": {"currency": currency, **rates}, "estimated_recorded_usage_cost": estimate,
        "cost_complete": bool(priced and missing == 0),
        "cost_basis": "Recorded input/output tokens only; failed billed requests, cached-token discounts and separately billed reasoning may be unknown.",
    }


def reject_brief_leaks(messages, job):
    """Reject examples where private teacher-brief text surfaced in the conversation."""
    user_text = " ".join(m["content"] for m in messages if m["role"] == "user").lower()
    for phrase in REGISTER_GUIDE_PHRASES:
        if phrase in user_text:
            raise ValueError(f"User message copies the register definition ({phrase!r}).")
    # A quoted feature is legitimate task content; contextual leakage belongs to the judge.


def validated_messages(value, job):
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object with messages.")
    messages = value.get("messages")
    validate_chat_example({"id": job["id"], "messages": messages})
    turns = sum(message["role"] == "assistant" for message in messages)
    if turns != job["turns"]:
        raise ValueError(f"Expected {job['turns']} user/assistant exchange(s), got {turns}.")
    if job["subtype"] == "side_by_side":
        answer = messages[-1]["content"]
        if not re.search(r"(?im)^\s*(?:\*\*)?formal english\s*:", answer) or not re.search(
            r"(?im)^\s*(?:\*\*)?singlish\s*:", answer
        ):
            raise ValueError("Missing Formal English or Singlish section.")
    reject_brief_leaks(messages, job)
    cleaned = []
    for message in messages:
        role = message["role"]
        item = {"role": role, "content": message["content"].strip()}
        if role == "assistant":
            item["reasoning_content"] = ""
        cleaned.append(item)
    return cleaned


def candidate_from(raw, job, generator, prompt_version):
    try:
        envelope = json.loads(raw)
        if not isinstance(envelope, dict):
            raise ValueError("Expected a completion response object.")
        choices = envelope.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Expected exactly one completion choice.")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
            raise ValueError("Completion truncated or filtered.")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Completion has no text content.")
        content = content.strip()
        fenced = FENCE.fullmatch(content)
        output = json.loads(fenced[1] if fenced else content)
        messages = validated_messages(output, job)
    except (ValueError, TypeError) as exc:
        return None, str(exc)

    return {
        **job,
        "messages": messages,
        "source": job.get("source", "synthetic"),
        "input_source": job.get("input_source", "synthetic"),
        "target_source": "teacher_generated",
        "source_id": job.get("source_id"),
        "source_group_id": job.get("source_group_id"),
        "contrast_group_id": job.get("contrast_group_id"),
        "phenomena": [],
        "generator": generator,
        "generation_prompt": prompt_version,
        "reasoning_effort": "none",
    }, None


def prepare_prompts(template, style_guide, job):
    return template.render(mix=job["mix"], style_guide=style_guide), context_for(job)


class StageCheckpoint:
    """Each thread uses its own connection; every successful stage is durable."""

    def __init__(self, path):
        self.path = path

    def get(self, job_id, stage, signature):
        with closing(sqlite3.connect(self.path, timeout=60)) as connection:
            row = connection.execute(
                "SELECT input_sha, raw, parsed FROM stages WHERE job_id=? AND stage=?",
                (job_id, stage),
            ).fetchone()
        if row is None:
            return None
        if row[0] != signature:
            raise ValueError("Checkpoint stage input changed; use a new run ID.")
        return (row[1], json.loads(row[2])) if row[2] else None

    def put(self, job_id, stage, signature, raw, parsed):
        with closing(sqlite3.connect(self.path, timeout=60)) as connection:
            connection.execute("PRAGMA synchronous=FULL")
            with connection:
                connection.execute(
                    "INSERT OR REPLACE INTO stages VALUES (?, ?, ?, ?, ?)",
                    (job_id, stage, signature, raw, json.dumps(parsed, ensure_ascii=False) if parsed else None),
                )


def task_answer(raw):
    """Parse an ordinary assistant completion, never a teacher JSON conversation."""
    envelope = json.loads(raw)
    choices = envelope.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected one task-answering completion.")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Task answer truncated, filtered or incomplete.")
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str) or not message["content"].strip():
        raise ValueError("Missing task answer.")
    reasoning = message.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("Missing task-answering reasoning; outer planning traces cannot replace it.")
    return {"role": "assistant", "content": message["content"].strip(), "reasoning_content": reasoning.strip()}


def run_job(job, client, prompts, prompt_version, checkpoint=None):
    system, user = prompts
    raw = None
    try:
        signature = digest([system, user, client.model, "planning-v2"])
        cached = checkpoint.get(job["id"], "plan", signature) if checkpoint else None
        if cached:
            raw, candidate = cached
        else:
            raw = client.complete(system, user)
            if raw is None:
                return "cancelled", None, None, None
            candidate, error = candidate_from(raw, job, client.model, prompt_version)
            if checkpoint:
                checkpoint.put(job["id"], "plan", signature, raw, candidate)
            if candidate is None:
                return "rejected", raw, None, error
        messages = []
        answer_index = 0
        for draft in candidate["messages"]:
            if draft["role"] != "assistant":
                messages.append(dict(draft))
                continue
            # Only the actual task and regenerated history are shown to the solver.
            signature = digest([messages, client.model, "task-answer-v1", "low"])
            stage = f"answer:{answer_index}"
            cached = checkpoint.get(job["id"], stage, signature) if checkpoint else None
            if cached:
                answer_raw, answer = cached
            else:
                answer_raw = client.complete_messages(messages)
                if answer_raw is None:
                    return "cancelled", raw, None, None
                try:
                    answer = task_answer(answer_raw)
                except (ValueError, TypeError, AttributeError) as exc:
                    if checkpoint:
                        checkpoint.put(job["id"], stage, signature, answer_raw, None)
                    return "rejected", raw, None, str(exc)
                if checkpoint:
                    checkpoint.put(job["id"], stage, signature, answer_raw, answer)
            messages.append(answer)
            answer_index += 1
        validate_chat_example({"id": job["id"], "messages": messages})
        reject_brief_leaks(messages, job)
        if job.get("source_text") and job.get("subtype") != "target_to_en":
            if not any(job["source_text"] in m["content"] for m in messages if m["role"] == "user"):
                return "rejected", raw, None, "Supplied source wording was not preserved."
        if job.get("source_text") and job.get("subtype") == "target_to_en":
            if any(job["source_text"] in m["content"] for m in messages if m["role"] == "user"):
                return "rejected", raw, None, "English verification reference leaked into target-language input."
            candidate["verification"] = dict(candidate.get("verification", {}), source_text="\n".join(m["content"] for m in messages if m["role"] == "user"))
        candidate.update(messages=messages, reasoning_effort="low", task_reasoning_prompt="actual-conversation@v1")
        candidate["generation_stage"] = "task_answered"
        return "ok", raw, candidate, None
    except FatalRequest as exc:
        client.stop.set()
        return "fatal", raw, None, str(exc)
    except RequestsExhausted as exc:
        return "exhausted", raw, None, str(exc)
    except (ValueError, TypeError, AttributeError) as exc:
        return "rejected", raw, None, str(exc)


def run_pending(connection, jobs, client, workers, work):
    prior = dict(connection.execute("SELECT id, status FROM outcomes"))
    pending = iter(job for job in jobs if prior.get(job["id"]) not in {"ok", "rejected"})
    consecutive_exhausted = 0
    failure = None
    interrupted = False

    with ThreadPoolExecutor(max_workers=workers) as executor:
        active = {}

        def submit_next():
            if not client.stop.is_set() and (job := next(pending, None)) is not None:
                active[executor.submit(work, job)] = job

        for _ in range(workers):
            submit_next()
        while active:
            try:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    job = active[future]
                    status, raw, candidate, reason = future.result()
                    if status != "cancelled":
                        with connection:
                            connection.execute(
                                "INSERT OR REPLACE INTO outcomes VALUES (?, ?, ?, ?, ?)",
                                (job["id"], status, raw, json.dumps(candidate, ensure_ascii=False) if candidate else None, reason),
                            )
                    active.pop(future)
                    if status == "exhausted":
                        consecutive_exhausted += 1
                    elif status in {"ok", "rejected"}:
                        consecutive_exhausted = 0
                    if status == "fatal" or consecutive_exhausted >= 10:
                        failure = reason
                        client.stop.set()
                    submit_next()
            except KeyboardInterrupt:
                client.stop.set()
                interrupted = True
    if interrupted:
        return "Interrupted. Completed jobs were checkpointed."
    return failure


def candidate_feature_target(minimum, singlish_jobs):
    return (minimum * singlish_jobs + 7199) // 7200


def validate_planned_coverage(jobs, coverage):
    """Validate requests, not provisional retained coverage minima."""
    known = {(f["group"], f["item"]) for f in feature_inventory(coverage)}
    for job in jobs:
        features = job.get("features", [])
        if job["mix"] == "singlish" and job.get("source") != "authentic_grounded" and len(features) != 1:
            raise ValueError("Synthetic Singlish jobs require one primary feature.")
        if any((f["group"], f["item"]) not in known for f in features):
            raise ValueError("Unknown requested feature.")


def export_results(run_dir, jobs, outcomes, client, coverage, mode, prompts_for, pricing=None):
    ok = [job for job in jobs if outcomes.get(job["id"], (None,))[0] == "ok"]

    counts = {}
    for key in ("mix", "task", "subtype", "domain", "register", "length", "language"):
        planned = Counter(job[key] for job in jobs if key in job)
        valid = Counter(job[key] for job in jobs if key in job and outcomes.get(job["id"], (None,))[0] == "ok")
        counts[key] = {name: {"planned": count, "valid": valid[name]} for name, count in planned.items()}

    planned_features = Counter()
    features = Counter()
    functions = Counter()
    domains = {}
    usage = {"planning": Counter(), "task_answering": Counter()}
    calls = Counter()
    usage_records = []
    for job in jobs:
        result = outcomes.get(job["id"])
        for feature in job.get("features", []):
            key = f"{feature['group']}:{feature['item']}"
            planned_features[key] += 1
            if result and result[0] == "ok":
                features[key] += 1
                domains.setdefault(key, set()).add(job["domain"])
                if feature["function"]:
                    functions[f"{key}:{feature['function']}"] += 1
    with closing(sqlite3.connect(run_dir / "checkpoint.sqlite3")) as reader:
        for stage, raw in reader.execute("SELECT stage, raw FROM stages WHERE raw IS NOT NULL"):
            kind = "planning" if stage == "plan" else "task_answering"
            calls[kind] += 1
            try:
                envelope = json.loads(raw)
                tokens = envelope.get("usage")
                usage_records.append({"usage": tokens})
                if isinstance(tokens, dict):
                    usage[kind].update({key: count for key, count in tokens.items() if type(count) is int})
            except (ValueError, AttributeError):
                usage_records.append({"usage": None})
                continue

    def export_row(job):
        candidate = json.loads(outcomes[job["id"]][1])
        # This is audit metadata only, never injected into candidate.messages.
        candidate["system_prompt"] = prompts_for(job)[0]
        return json.dumps(candidate, ensure_ascii=False) + "\n"

    atomic_write(run_dir / "candidates.jsonl", (export_row(job) for job in ok))
    singlish_jobs = sum(job["mix"] == "singlish" for job in jobs)
    feature_targets = {}
    for feature in feature_inventory(coverage):
        key = f"{feature['group']}:{feature['item']}"
        goal = candidate_feature_target(feature["minimum"], singlish_jobs)
        feature_targets[key] = {
            "main_retained_minimum": feature["minimum"],
            "proportional_candidate_target": goal,
            "planned_requests": planned_features[key],
            "valid_candidates_with_request": features[key],
        }
    status = Counter(state for state, _, _ in outcomes.values())
    prior_report = load_json(run_dir / "report.json") if (run_dir / "report.json").is_file() else {}
    prior_calls = prior_report.get("provider_calls", {})
    attempts = prior_calls.get("cumulative_attempts", 0) + client.attempts
    retries = prior_calls.get("cumulative_retries", 0) + client.retries
    summary = usage_cost_summary(usage_records, pricing)
    unknown_attempts = max(0, attempts - sum(calls.values()))
    if unknown_attempts:
        summary["cost_complete"] = False
    report = {
        "run_id": run_dir.parent.name,
        "mode": mode, "planned": len(jobs), "exported": len(ok),
        "attempts_this_invocation": client.attempts, "retries_this_invocation": client.retries,
        "rate_limits_this_invocation": client.rate_limits, "status": dict(status), "coverage": counts,
        "feature_targets": feature_targets,
        "requested_functions_in_valid_candidates": dict(functions),
        "requested_feature_domains_in_valid_candidates": {key: sorted(items) for key, items in domains.items()},
        "reasons": dict(Counter(reason for _, _, reason in outcomes.values() if reason)),
        "usage": {kind: dict(tokens) for kind, tokens in usage.items()},
        "completed_provider_calls": dict(calls),
        "usage_totals": summary,
        "provider_calls": {
            "planned": len(jobs) + sum(job["turns"] for job in jobs),
            "recorded_responses": sum(calls.values()), "cumulative_attempts": attempts,
            "cumulative_retries": retries,
            "cumulative_rate_limits": prior_calls.get("cumulative_rate_limits", 0) + client.rate_limits,
            "attempts_without_recorded_usage": unknown_attempts + summary["records_with_incomplete_usage"],
            "unknown_failed_billed_attempts": unknown_attempts,
            "accounting_limit": "Attempt counters cover invocations that exported a report; a process killed before export can leave additional uncounted attempts.",
        },
        "planned_calls": {"planning": len(jobs), "task_answering": sum(job["turns"] for job in jobs)},
        "actual_feature_coverage": "pending post-filter verification",
        "authentic_grounded_jobs": sum(job.get("source") == "authentic_grounded" for job in jobs),
        "generator_reasoning_effort": client.reasoning_effort,

    }
    write_json(run_dir / "report.json", report)
    print(
        f"{run_dir}: {len(ok)}/{len(jobs)} candidates exported, "
        f"{client.attempts} API attempts this invocation.",
        flush=True,
    )
    return status


def read_outcomes(connection):
    return {job_id: (status, candidate, reason) for job_id, status, candidate, reason in connection.execute(
        "SELECT id, status, candidate, reason FROM outcomes"
    )}


def run_generation(args, config, coverage, mode, jobs, client, template_source, style_guide):
    if client.reasoning_effort != "low":
        raise ValueError("Kimi generation requires low reasoning effort for planning and actual task answers.")
    if not args.run_id or not RUN_ID.fullmatch(args.run_id):
        raise ValueError("Provide --run-id using 1–80 letters, numbers, dots, underscores, or dashes.")
    jobs = [job | {"id": f"{args.run_id}-{job['id']}"} for job in jobs]
    run_dir = PROJECT_ROOT / config["output_root"] / args.run_id / "kimi"
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt_code = Path(context_for.__code__.co_filename).read_text(encoding="utf-8")
    generation_code = Path(__file__).read_text(encoding="utf-8")
    prompt_version = f"{Path(config['prompts']['teacher']).name}@{digest([template_source, style_guide, prompt_code])[:12]}"
    instructions = [context_for(job) for job in jobs]
    quality_signature = digest([client.model, template_source, style_guide, prompt_code, coverage, config["max_tokens"], client.reasoning_effort])
    manifest = {
        "mode": mode, "model": client.model, "prompt": prompt_version,
        "endpoint_sha256": digest(client.endpoint),
        "generator_reasoning_effort": client.reasoning_effort,
        "quality_signature": digest([quality_signature, generation_code]),
        "pipeline_version": "task-reasoning-v2",
        "planned_calls": {"planning": len(jobs), "task_answering": sum(job["turns"] for job in jobs)},
        "plan_sha256": digest([jobs, instructions, config["seed"]]),
        "jobs": jobs,
    }

    with (run_dir / ".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"A generator already holds the run lock for {args.run_id}.") from None
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            saved_manifest = load_json(manifest_path)
            saved_manifest.pop("created_at", None)
            if saved_manifest != manifest:
                raise ValueError("Saved manifest differs from this job plan, model or prompts. Use a new run ID.")
        else:
            if (run_dir / "checkpoint.sqlite3").exists():
                raise ValueError("Checkpoint exists without a manifest.")
            write_json(manifest_path, manifest | {"created_at": datetime.now(timezone.utc).isoformat()})
        with closing(sqlite3.connect(run_dir / "checkpoint.sqlite3")) as connection:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS outcomes (id TEXT PRIMARY KEY, status TEXT NOT NULL, raw TEXT, candidate TEXT, reason TEXT)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS stages (job_id TEXT, stage TEXT, input_sha TEXT NOT NULL, raw TEXT, parsed TEXT, PRIMARY KEY(job_id, stage))"
            )
            connection.commit()
            checkpoint = StageCheckpoint(run_dir / "checkpoint.sqlite3")
            template = ENVIRONMENT.from_string(template_source)

            def prompts_for(job):
                return prepare_prompts(template, style_guide, job)

            def work(job):
                return run_job(job, client, prompts_for(job), prompt_version, checkpoint)

            def export(outcomes):
                return export_results(run_dir, jobs, outcomes, client, coverage, mode, prompts_for, config.get("pricing"))

            failure = run_pending(connection, jobs, client, config["workers"], work)
            outcomes = read_outcomes(connection)
            status = export(outcomes)
            if failure:
                raise ValueError(failure)
            if status["ok"] + status["rejected"] != len(jobs):
                raise ValueError("Unresolved jobs remain. Re-run with the same run ID to retry.")
            if mode == "spike" and status["ok"] != len(jobs):
                raise ValueError(f"{mode} needs {len(jobs)} valid candidates. Check report.json.")
            return 0


def source_screen(config):
    """Use the same frozen benchmark screen before sending supplied text to APIs."""
    from singlish.data.decontaminate import BenchmarkScreen, E5Encoder, load_benchmarks
    from singlish.eval.judge import JudgeClient
    external = yaml.safe_load((PROJECT_ROOT / config["external_config"]).read_text(encoding="utf-8"))
    references, benchmark_sha = load_benchmarks(PROJECT_ROOT / config["benchmark_dir"], external["benchmark_splits"])
    screen = BenchmarkScreen(references, encoder=E5Encoder(external["embedding"]), threshold=.90)
    judge = JudgeClient(config.get("judge", {}), cache_dir=PROJECT_ROOT / config.get("source_screen_cache", "data/filtered/source_screen"))

    def clear(text):
        record = {"id": digest(text), "messages": [{"role": "user", "content": text}]}
        for match in screen.matches(record):
            if match.get("kind") == "exact":
                return False
            if judge.contamination(record, match).get("verdict") != "clear":
                return False
        return True
    clear.benchmark_sha256 = benchmark_sha
    return clear


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", choices=("pilot", "main"), default="pilot")
    parser.add_argument("--run-id")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--spike", action="store_true")
    args = parser.parse_args(argv)
    client = None
    try:
        config = load_experiment(args.config)
        usage_cost_summary([], config.get("pricing"))
        if config.get("provider") == "inkling_base":
            from singlish.data.replay import run_replay
            return run_replay(args, config)
        if config.get("provider") != "kimi":
            if args.check:
                print(f"Generate training examples — validated {config['experiment']}")
                return 0
            raise ValueError("Execution backend pending for this provider. Use --check to validate this scaffold.")
        for key in ("workers", "requests_per_minute", "max_tokens"):
            if type(config.get(key)) is not int or config[key] < 1:
                raise ValueError(f"Expected a positive integer for {key}.")
        if config.get("reasoning_effort", "low") != "low" or config.get("answer_reasoning_effort", "low") != "low":
            raise ValueError("All Kimi planning and answering requests require low reasoning effort.")
        tpm = config.get("tokens_per_minute")
        if tpm is not None and (type(tpm) is not int or tpm <= config["max_tokens"]):
            raise ValueError("tokens_per_minute must be greater than max_tokens.")
        coverage = yaml.safe_load((PROJECT_ROOT / config["coverage"]).read_text(encoding="utf-8"))
        style_guide = (PROJECT_ROOT / config["style_guide"]).read_text(encoding="utf-8")
        template_source = (PROJECT_ROOT / config["prompts"]["teacher"]).read_text(encoding="utf-8")
        mode = "spike" if args.spike else args.profile
        jobs = build_jobs(coverage, mode, config["seed"])
        validate_planned_coverage(jobs, coverage)
        if args.check:
            # Structural/source-rights validation only; --check never calls providers.
            jobs = apply_source_jobs(jobs, config, lambda text: True)
            template = ENVIRONMENT.from_string(template_source)
            for job in jobs:
                prepare_prompts(template, style_guide, job)
            print(f"Generate training examples — validated {config['experiment']}, {len(jobs)} jobs")
            return 0
        jobs = apply_source_jobs(jobs, config, source_screen(config) if config.get("authentic_inputs") or config.get("wikipedia_inputs") else None)
        client = KimiClient(config)
        return run_generation(args, config, coverage, mode, jobs, client, template_source, style_guide)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error, yaml.YAMLError, TemplateError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if client:
            client.close()
