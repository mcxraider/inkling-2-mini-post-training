"""Resumable Batch execution for the benchmark judge; no synchronous fallback.

Immutable request/mapping files bind provider results to the frozen benchmark and
candidate. The append-only attempt ledger is authoritative; judgments are a view.
"""
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import time_ns
from uuid import uuid4

from singlish.eval import multilingual_bench as mb

MAX_REQUESTS = 50_000
MAX_BYTES = 200_000_000
TERMINAL = {"completed", "failed", "expired", "cancelled"}
RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def atomic_bytes(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def judge_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another command is mutating this judge; retry when it finishes.") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def request_entry(job, settings, benchmark_hash):
    body = settings.request(job.user_text)
    identity = {"job": list(job.key), "source_config_hash": job.source_config_hash,
                "candidate_sha256": mb.sha256_bytes(job.candidate.encode("utf-8")),
                "benchmark_sha256": benchmark_hash, "request_sha256": mb.sha256_bytes(encode(body))}
    custom_id = mb.canonical_hash(identity, 64)
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/responses", "body": body}, identity


def split_requests(entries, max_requests=None, max_bytes=None):
    """Count encoded bytes including line separators, never character counts."""
    max_requests = MAX_REQUESTS if max_requests is None else max_requests
    max_bytes = MAX_BYTES if max_bytes is None else max_bytes
    shard, size = [], 0
    for entry in entries:
        length = len(encode(entry)) + 1
        if length > max_bytes:
            raise ValueError(f"Individual Batch request {entry['custom_id']} exceeds the file byte limit.")
        if shard and (len(shard) >= max_requests or size + length > max_bytes):
            yield shard
            shard, size = [], 0
        shard.append(entry)
        size += length
    if shard:
        yield shard


def states(directory):
    out = []
    for path in sorted((directory / "batch").glob("*/state.json")):
        state = json.loads(path.read_text(encoding="utf-8"))
        for name in ("requests.jsonl", "mapping.json"):
            if mb.sha256_file(path.parent / name) != state["checksums"][name]:
                raise RuntimeError(f"Batch artifact checksum mismatch: {path.parent / name}")
        mapping = json.loads((path.parent / "mapping.json").read_text(encoding="utf-8"))
        requests = list(mb.read_jsonl(path.parent / "requests.jsonl"))
        if len(requests) != len(mapping) or len({r["custom_id"] for r in requests}) != len(requests):
            raise RuntimeError("Duplicate or mismatched request mapping.")
        for request in requests:
            item = mapping.get(request["custom_id"])
            if item is None or mb.sha256_bytes(encode(request["body"])) != item["identity"]["request_sha256"]:
                raise RuntimeError("Request does not match its checksummed mapping.")
            if mb.canonical_hash(item["identity"], 64) != request["custom_id"]:
                raise RuntimeError("Invalid Batch custom_id identity.")
        out.append((path, state, mapping))
    return out


def ledger(directory):
    path = directory / "attempts.jsonl"
    return list(mb.read_jsonl(path)) if path.exists() else []


def append_attempts(directory, rows):
    """Atomic append preserves the old byte prefix and tolerates process interruption."""
    if not rows:
        return
    path = directory / "attempts.jsonl"
    prefix = path.read_bytes() if path.exists() else b""
    atomic_bytes(path, prefix + b"".join(encode(row) + b"\n" for row in rows))


def latest_view(directory):
    # A newer skip must survive replaying an older attempt during crash recovery.
    path = directory / "judgments.jsonl"
    current = {mb.judgment_key(row): row for row in mb.read_jsonl(path)} if path.exists() else {}
    for row in ledger(directory):
        key = mb.judgment_key(row)
        if row.get("recorded_at_ns", 0) >= current.get(key, {}).get("recorded_at_ns", 0):
            current[key] = row
    return current


def materialize(directory):
    current = latest_view(directory)
    atomic_bytes(directory / "judgments.jsonl", b"".join(encode(row) + b"\n" for row in current.values()))


def accounting(directory, variant=None, model=None):
    def selected(row):
        return (variant is None or row["variant"] == variant) and (model is None or row["candidate_model"] == model)

    attempts = [row for row in ledger(directory) if selected(row)]
    recorded = {(r["submission_id"], r["custom_id"]): r for r in attempts}
    reserved, active, unresolved, expected = 0.0, 0, 0, set()
    for _, state, mapping in states(directory):
        for custom_id, item in mapping.items():
            if not selected(item["row"]):
                continue
            expected.add(custom_id)
            row = recorded.get((state["submission_id"], custom_id))
            if row is None or row.get("cost_usd") is None:
                reserved += item["reservation_usd"]
            if row is None:
                unresolved += 1
                active += state["status"] not in TERMINAL
    costs = [r["cost_usd"] for r in attempts if r.get("cost_usd") is not None]
    successes = {r["custom_id"] for r in attempts if r["status"] == "ok"}
    totals = mb.cost_totals(attempts)
    totals["estimate_complete"] &= unresolved == 0
    totals["standard_estimate_complete"] &= unresolved == 0
    return {**totals, "execution": "batch", "requests": len(expected), "completed_grades": len(successes),
            "active_requests": active, "unresolved_attempts": unresolved,
            "unresolved_requests": len(expected - successes), "attempts": len(attempts),
            "unknown_billing_attempts": sum(r.get("cost_usd") is None for r in attempts),
            "estimated_spend_usd": sum(costs), "reserved_usd": reserved,
            "standard_equivalent_usd": sum(r.get("standard_equivalent_usd") or 0 for r in attempts),
            "pricing_note": "Equivalent Standard uses identical observed tokens; unknown usage remains reserved."}


def prepare(directory, pending, settings, ctx, judge_id, remaining):
    benchmark_hash = ctx.data_manifests["external_eval"]["manifest_sha256"]
    entries, mapping = [], {}
    shortfall = 0
    for job in pending:
        request, identity = request_entry(job, settings, benchmark_hash)
        reservation = settings.reservation(job.user_text)
        if reservation > remaining:
            shortfall += 1
            continue
        remaining -= reservation
        entries.append(request)
        mapping[request["custom_id"]] = {
            "identity": identity, "reservation_usd": reservation,
            "row": mb.judge_row_base(job, ctx.run_id, judge_id, settings),
        }
    shards = list(split_requests(entries))  # Validate every request before publishing any shard.
    root = directory / "batch"
    root.mkdir(exist_ok=True)
    for shard in shards:
        submission_id = uuid4().hex
        with TemporaryDirectory(prefix=".preparing-", dir=root) as temporary:
            folder = Path(temporary)
            (folder / "requests.jsonl").write_bytes(b"".join(encode(r) + b"\n" for r in shard))
            mb.write_json(folder / "mapping.json", {r["custom_id"]: mapping[r["custom_id"]] for r in shard})
            state = {"submission_id": submission_id, "created_at": mb.utc_now(), "status": "prepared",
                     "batch_id": None, "input_file_id": None,
                     "checksums": {name: mb.sha256_file(folder / name) for name in ("requests.jsonl", "mapping.json")}}
            mb.write_json(folder / "state.json", state)
            folder.rename(root / submission_id)
    return shortfall


def validate_prepared(all_states, ctx):
    current = mb.response_index(ctx.run_dir)
    for _, state, mapping in all_states:
        if state["status"] not in {"prepared", "creating"}:
            continue
        if any(not mb.judgment_is_current(item["row"], current.get((item["row"]["variant"],
            item["row"]["sample_id"], item["row"]["candidate_model"]))) for item in mapping.values()):
            raise RuntimeError("Prepared Batch contains a stale candidate; resolve it before submitting.")


def submit(client, path, state):
    if state["status"] == "creating":
        # A lost create response is ambiguous. Never assume a missing list entry proves no batch exists.
        matches = [b for b in client.batches.list(limit=100)
                   if (getattr(b, "metadata", None) or {}).get("submission_id") == state["submission_id"]]
        if len(matches) != 1:
            raise RuntimeError("Batch creation outcome is uncertain; remote reconciliation found "
                               f"{len(matches)} matches for submission {state['submission_id']}. "
                               "Run submit again to reconcile; do not create another judge ID to retry this work.")
        batch = matches[0]
    else:
        if not state["input_file_id"]:
            with (path.parent / "requests.jsonl").open("rb") as stream:
                uploaded = client.files.create(file=stream, purpose="batch")
            state["input_file_id"] = uploaded.id
            mb.write_json(path, state)
        state["status"] = "creating"
        mb.write_json(path, state)
        try:
            batch = client.batches.create(input_file_id=state["input_file_id"], endpoint="/v1/responses",
                                          completion_window="24h", metadata={"submission_id": state["submission_id"]})
        except Exception as exc:
            # A definitive client rejection did not create a batch. Timeouts/5xx stay ambiguous.
            status = getattr(exc, "status_code", None)
            if status is not None and 400 <= status < 500 and status not in {408, 409}:
                state["status"] = "prepared"
                mb.write_json(path, state)
            raise
    update_state(path, state, batch)


def update_state(path, state, batch):
    if state.get("batch_id") and state["batch_id"] != batch.id:
        raise RuntimeError("Provider returned a different batch ID.")
    state.update(batch_id=batch.id, status=batch.status, checked_at=mb.utc_now())
    for name in ("output_file_id", "error_file_id", "created_at", "completed_at", "expired_at", "cancelled_at",
                 "failed_at", "request_counts", "errors"):
        value = getattr(batch, name, None)
        state["remote_" + name] = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
    mb.write_json(path, state)


def namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [namespace(v) for v in value]
    return value


def result_row(record, item, settings, state):
    response = record.get("response")
    body = response.get("body") if isinstance(response, dict) else None
    if isinstance(body, dict):
        try:
            result = mb.parse_judgment(namespace(body), settings, item["row"]["candidate"])
        except (ValueError, TypeError, AttributeError) as exc:
            result = {"status": "invalid", "error": f"Malformed Responses envelope: {type(exc).__name__}",
                      "cost_usd": None, "standard_equivalent_usd": None, "billing_status": "unknown"}
    else:
        result = {"status": "invalid", "error": "Missing or malformed Responses body",
                  "cost_usd": None, "standard_equivalent_usd": None, "billing_status": "unknown"}
    code = response.get("status_code") if isinstance(response, dict) else None
    error = record.get("error")
    if error or code != 200:
        error_code = error.get("code") if isinstance(error, dict) else None
        result.update(status="error", error=f"Batch request failed: HTTP {code}, code {error_code}",
                      error_status=code, retryable=code in RETRYABLE or error_code in {"batch_expired", "batch_cancelled", "missing_result"})
    else:
        result["retryable"] = False
    finished = next((state.get("remote_" + k) for k in ("completed_at", "expired_at", "cancelled_at", "failed_at")
                     if state.get("remote_" + k)), None)
    created = state.get("remote_created_at")
    return {**item["row"], **result, "execution": "batch", "submission_id": state["submission_id"],
            "batch_id": state["batch_id"], "custom_id": record["custom_id"],
            "provider_request_id": response.get("request_id") if isinstance(response, dict) else None,
            "attempts": 1, "finished_at": mb.utc_now(), "recorded_at_ns": time_ns(),
            "batch_turnaround_s": max(finished - created, 0) if finished and created else None}


def queue_rejected_without_execution(state):
    counts = state.get("remote_request_counts") or {}
    errors = state.get("remote_errors") or {}
    return (
        state["status"] == "failed"
        and all(counts.get(name) == 0 for name in ("total", "completed", "failed"))
        and not state.get("remote_output_file_id")
        and not state.get("remote_error_file_id")
        and any(error.get("code") == "token_limit_exceeded" for error in errors.get("data", []))
    )


def collect(client, directory, path, state, mapping, settings):
    records = {}
    for field in ("output_file_id", "error_file_id"):
        file_id = state.get("remote_" + field)
        if not file_id:
            continue
        target = path.parent / (field + ".jsonl")
        if not target.exists():
            content = client.files.content(file_id)
            payload = content.content
            atomic_bytes(target, payload)
        digest = mb.sha256_file(target)
        known = state.setdefault("download_checksums", {}).get(target.name)
        if known and known != digest:
            raise RuntimeError(f"Downloaded Batch artifact checksum mismatch: {target}")
        state["download_checksums"][target.name] = digest
        for record in mb.read_jsonl(target):
            custom_id = record.get("custom_id")
            if custom_id not in mapping or custom_id in records:
                raise RuntimeError(f"Unknown or duplicate Batch custom_id: {custom_id}")
            records[custom_id] = record
    # Validate both files in full before importing anything.
    prior = {(r["submission_id"], r["custom_id"]): r for r in ledger(directory)}
    rows = []
    for custom_id, item in mapping.items():
        if (state["submission_id"], custom_id) in prior:
            continue
        record = records.get(custom_id)
        if record is None and state["status"] in TERMINAL:
            record = {"custom_id": custom_id, "error": {"code":
                "batch_validation_failed" if state["status"] == "failed" else "missing_result"}}
        if record is not None:
            row = result_row(record, item, settings, state)
            if state.get("cancelled_before_upload"):
                row.update(cost_usd=0.0, standard_equivalent_usd=0.0, billing_status="not_submitted")
            elif queue_rejected_without_execution(state):
                row.update(cost_usd=0.0, standard_equivalent_usd=0.0, billing_status="not_executed",
                           retryable=True, batch_error_code="token_limit_exceeded",
                           cost_basis="Entire batch rejected at validation; provider reports zero executed requests")
            rows.append(row)
    append_attempts(directory, rows)
    materialize(directory)
    if state["status"] in TERMINAL:
        state["collected"] = True
    mb.write_json(path, state)


def run_batch_judge(args, cfg, settings, *, client=None):
    if args.concurrency is not None:
        raise ValueError("--concurrency does not apply to Batch scheduling.")
    judge_id = args.judge_id or settings.prompt_cache_key
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", judge_id):
        raise ValueError("Invalid judge-id; use letters, digits, dot, underscore and dash.")
    action = getattr(args, "batch_action", None) or "submit"
    cap = args.budget_usd if args.budget_usd is not None else settings.budget_usd
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("Judge budget must be finite and nonnegative.")
    ctx, _ = mb.load_run(cfg, args.run_id)  # Verifies the published benchmark and run identity.
    directory = mb.judge_dir(ctx.run_dir, judge_id)
    manifest_path = directory / "manifest.json"
    jobs, skipped = mb.plan_judge_jobs(ctx, settings, args.models, args.limit)

    def inspect():
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["judge_hash"] != settings.judge_hash:
                raise RuntimeError("Judge settings changed; use a fresh --judge-id.")
        all_states = states(directory)
        owned = {cid for _, state, mapping in all_states if not state.get("collected") for cid in mapping}
        existing = latest_view(directory)
        benchmark_hash = ctx.data_manifests["external_eval"]["manifest_sha256"]
        pending = []
        for job in jobs:
            request, _ = request_entry(job, settings, benchmark_hash)
            old = existing.get(job.key)
            needed = old is None or old.get("candidate") != job.candidate or old.get("source_config_hash") != job.source_config_hash
            needed |= bool(old and old["status"] != "ok" and (old.get("retryable") or args.retry_failed))
            if needed and request["custom_id"] not in owned:
                pending.append(job)
        return all_states, existing, pending

    if args.dry_run:
        _, _, pending = inspect()
        result = {**accounting(directory), "pending": len(pending),
                  "projected_usd": sum(settings.reservation(j.user_text) for j in pending),
                  "budget_usd": cap, "estimate_basis": "Conservative full-request bound; no assumed cache hits"}
        print(json.dumps(result, indent=2))
        return result

    with judge_lock(directory):
        all_states, existing, pending = inspect()
        if action == "submit":
            validate_prepared(all_states, ctx)
        if not manifest_path.exists():
            mb.write_json(manifest_path, {"run_id": ctx.run_id, "judge_id": judge_id,
                "judge_hash": settings.judge_hash, "created_at": mb.utc_now(),
                "judge": settings.identity(), "schema": mb.GRADE_FORMAT,
                "benchmark": ctx.data_manifests["external_eval"],
                "pricing": {"date": settings.pricing_date, "basis": "Standard rates x 0.5 for Batch",
                            "standard_rates": {n: getattr(settings, n) for n in mb.JUDGE_COST_FIELDS},
                            "long_context_threshold": 272_000, "long_input_multiplier": 2, "long_output_multiplier": 1.5}})
        skips = [dict(mb.judge_row_base(j, ctx.run_id, judge_id, settings), status="skipped_no_candidate",
                      execution="batch", cost_usd=0.0, finished_at=mb.utc_now(), recorded_at_ns=time_ns()) for j in skipped
                 if (existing.get(j.key) or {}).get("status") != "skipped_no_candidate"]
        if skips:
            current = mb.latest_judgments(directory / "judgments.jsonl")
            current.update({mb.judgment_key(r): r for r in skips})
            atomic_bytes(directory / "judgments.jsonl", b"".join(encode(r) + b"\n" for r in current.values()))
        shortfall = 0
        if action == "submit":
            usage = accounting(directory)
            shortfall = prepare(directory, pending, settings, ctx, judge_id,
                                max(0, cap - usage["estimated_spend_usd"] - usage["reserved_usd"]))
            all_states = states(directory)
            usage = accounting(directory)
            if usage["estimated_spend_usd"] + usage["reserved_usd"] > cap + 1e-12 and any(
                s["status"] in {"prepared", "creating"} for _, s, _ in all_states):
                raise RuntimeError("Existing Batch reservations exceed the budget; raise --budget-usd to resume submission.")
        remote_work = any((action == "submit" and s["status"] in {"prepared", "creating"}) or
                          (action != "submit" and s.get("batch_id")) for _, s, _ in all_states)
        owned_client = client is None
        if remote_work and client is None:
            from openai import OpenAI

            key = os.environ.get(settings.api_key_env)
            if not key:
                raise RuntimeError(f"Set {settings.api_key_env} for the Batch judge.")
            client = OpenAI(api_key=key, base_url=settings.base_url,
                            timeout=float(cfg.get("timeout_s", 180)), max_retries=0)
        try:
            for path, state, mapping in all_states:
                if action == "submit" and state["status"] in {"prepared", "creating"}:
                    submit(client, path, state)
                elif action == "cancel" and state["status"] == "prepared":
                    state.update(status="cancelled", cancelled_before_upload=True)
                    mb.write_json(path, state)
                    collect(client, directory, path, state, mapping, settings)
                elif action == "collect" and state.get("cancelled_before_upload"):
                    collect(client, directory, path, state, mapping, settings)
                elif action != "submit" and state.get("batch_id"):
                    batch = client.batches.retrieve(state["batch_id"])
                    update_state(path, state, batch)
                    if action == "cancel" and state["status"] not in TERMINAL | {"cancelling"}:
                        update_state(path, state, client.batches.cancel(state["batch_id"]))
                    if action == "collect":
                        collect(client, directory, path, state, mapping, settings)
                counts = state.get("remote_request_counts")
                progress = f" | provider requests {json.dumps(counts, sort_keys=True)}" if counts is not None else ""
                print(f"Batch {state.get('batch_id') or state['submission_id']}: {state['status']}{progress}")
        except AttributeError as exc:
            raise RuntimeError("Configured endpoint/client must support Files and Batches APIs; no synchronous fallback.") from exc
        except Exception as exc:
            if getattr(exc, "status_code", None) in {404, 405, 501}:
                raise RuntimeError("Configured endpoint does not support the required Files/Batches operation; "
                                   "no synchronous fallback.") from exc
            raise
        finally:
            if owned_client and client is not None:
                client.close()
        if (directory / "attempts.jsonl").exists():
            materialize(directory)
        mb.build_paired(ctx)
        result = {**accounting(directory), "pending": len(pending), "budget_shortfall": shortfall}
        mb.write_json(directory / "batch_summary.json", result)
        print(json.dumps(result, indent=2))
        return result
