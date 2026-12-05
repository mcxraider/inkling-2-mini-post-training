"""Normal Responses API execution and durable attempts."""
import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4

from singlish.eval import batch_judge as bj
from singlish.eval import multilingual_bench as mb


CONTRACT_FIELDS = ("model_id", "base_url", "reasoning_effort", "max_output_tokens", "system_sha256",
                   "user_template_sha256", "schema_sha256", "context", "dimensions")


def grading_contract(identity):
    contract = {name: identity[name] for name in CONTRACT_FIELDS}
    contract["base_url"] = (contract["base_url"] or "https://api.openai.com/v1").rstrip("/")
    return contract


def logical_key(row):
    return row["variant"], row["sample_id"], row["candidate_model"]


def member(row):
    return {name: row[name] for name in ("variant", "sample_id", "candidate_model", "source_config_hash")} | {
        "candidate_sha256": mb.sha256_bytes(row["candidate"].encode("utf-8")),
        "source_sha256": mb.sha256_bytes(row["source"].encode("utf-8")),
        "reference_sha256": mb.sha256_bytes(row["reference"].encode("utf-8")),
    }


def linked_data(run_dir, sources, variant=None, model=None):
    """Return only attempts and reservations belonging to the linked accepted Batch IDs."""
    attempts, reserved, pending = [], 0.0, 0
    for source in sources:
        directory = run_dir / "judge" / source["source_judge_id"]
        matches = [x for x in bj.states(directory) if x[1].get("batch_id") == source["batch_id"]]
        if len(matches) != 1:
            raise ValueError("Linked Batch mapping is missing or ambiguous.")
        _, state, mapping = matches[0]
        if state["checksums"] != source["checksums"] or state["submission_id"] != source["submission_id"]:
            raise ValueError("Linked Batch checksums changed.")
        expected = {m["custom_id"]: m for m in source["members"]}
        if set(expected) != set(mapping):
            raise ValueError("Linked Batch membership changed.")
        mine = [r for r in bj.ledger(directory) if r.get("batch_id") == source["batch_id"]]
        seen = set()
        for row in mine:
            identity = expected.get(row.get("custom_id"))
            if identity is None or member(row) != {k: v for k, v in identity.items() if k != "custom_id"}:
                raise ValueError("Collected Batch result does not match its reserved candidate.")
            if row["custom_id"] in seen:
                raise ValueError("Duplicate collected Batch result.")
            seen.add(row["custom_id"])
            mb.validate_judgment_row(row, directory / "attempts.jsonl", 0)
        recorded = {r["custom_id"]: r for r in mine}
        for cid, item in mapping.items():
            row = item["row"]
            if (variant is not None and row["variant"] != variant) or (model is not None and row["candidate_model"] != model):
                continue
            if cid in recorded:
                attempts.append(recorded[cid])
            if cid not in recorded or recorded[cid].get("cost_usd") is None:
                reserved += item["reservation_usd"]
            pending += cid not in recorded
    return attempts, reserved, pending


def normal_attempts(directory):
    path = directory / "attempts.jsonl"
    rows = list(mb.read_jsonl(path)) if path.exists() else []
    old = directory / "judgments.jsonl"
    # Preserve historical calls and hand-recorded unknown costs without counting new rows twice.
    rows += [r for r in mb.read_jsonl(old) if not r.get("attempt_id")] if old.exists() else []
    inflight = directory / "inflight.json"
    known = {r.get("attempt_id") for r in rows}
    if inflight.exists():
        rows += [{**r, "status": "unknown_outcome", "cost_usd": None, "standard_equivalent_usd": None}
                 for aid, r in json.loads(inflight.read_text()).items() if aid not in known]
    return rows


def combined_rows(run_dir, directory, rows, manifest):
    """A derived view only: raw source grades and their identities remain untouched."""
    expected_contract = manifest["grading_contract_hash"]
    result = {}
    current_responses = mb.response_index(run_dir)
    for source in manifest.get("batch_sources", []):
        source_dir = run_dir / "judge" / source["source_judge_id"]
        original = json.loads((source_dir / "manifest.json").read_text())
        if mb.canonical_hash(grading_contract(original["judge"]), 64) != expected_contract:
            raise ValueError("Linked Batch grading contract changed.")
        attempts, _, _ = linked_data(run_dir, [source])
        available = {r["custom_id"]: r for r in attempts}
        for _, state, mapping in bj.states(source_dir):
            if state.get("batch_id") != source["batch_id"]:
                continue
            for cid, item in mapping.items():
                row = available.get(cid) or {**item["row"], "status": "pending_batch", "cost_usd": None,
                    "execution": "batch", "batch_id": source["batch_id"], "custom_id": cid}
                if not mb.judgment_is_current(row, current_responses.get(logical_key(row))):
                    raise ValueError("Batch-reserved candidate changed; combined scores would be stale.")
                result[logical_key(row)] = {**row, "source_judge_id": source["source_judge_id"], "execution": "batch"}
    for key, row in rows.items():
        if key in result:
            raise ValueError("Normal judgment overlaps a Batch-reserved candidate.")
        result[key] = {**row, "source_judge_id": directory.name, "execution": "sync"}
    return result


def combined_accounting(run_dir, directory, manifest, variant=None, model=None):
    normal = [r for r in normal_attempts(directory)
              if (variant is None or r["variant"] == variant) and (model is None or r["candidate_model"] == model)]
    if not manifest.get("batch_sources"):
        totals = mb.cost_totals(normal)
        reserved = sum(r.get("reservation_usd", 0) for r in normal if r.get("cost_usd") is None)
        return {**totals, "execution": "sync", "reserved_usd": reserved,
                "by_execution": {"sync": totals},
                "history_note": "Normal API attempts use Standard rates; unknown usage remains reserved."}
    batch, batch_reserved, pending = linked_data(run_dir, manifest.get("batch_sources", []), variant, model)
    normal_reserved = sum(r.get("reservation_usd", 0) for r in normal if r.get("cost_usd") is None)
    total = mb.cost_totals(normal + batch)
    batch_total = mb.cost_totals(batch)
    for totals in (total, batch_total):
        totals["estimate_complete"] &= pending == 0
        totals["standard_estimate_complete"] &= pending == 0
    return {**total, "execution": "combined" if manifest.get("batch_sources") else "sync",
            "reserved_usd": batch_reserved + normal_reserved,
            "by_execution": {"sync": mb.cost_totals(normal), "batch": batch_total},
            "batch_pending": pending,
            "history_note": "Original Batch and normal attempts retain their own rates; pending usage remains reserved."}


class Journal:
    def __init__(self, directory, settings, run_id, judge_id):
        self.directory, self.settings = directory, settings
        self.run_id, self.judge_id = run_id, judge_id
        path = directory / "inflight.json"
        self.inflight = json.loads(path.read_text()) if path.exists() else {}
        self.fatal = False
        self.cooldown = 0.0

    def recover(self):
        ledger = list(mb.read_jsonl(self.directory / "attempts.jsonl")) if (self.directory / "attempts.jsonl").exists() else []
        known = {r["attempt_id"] for r in ledger}
        unknown = [{**r, "status": "unknown_outcome", "error": "Interrupted request; acceptance is uncertain",
                    "cost_usd": None, "standard_equivalent_usd": None, "billing_status": "unknown", "attempts": 1}
                   for aid, r in self.inflight.items() if aid not in known]
        bj.append_attempts(self.directory, unknown)
        self.inflight.clear()
        mb.write_json(self.directory / "inflight.json", self.inflight)
        current = mb.latest_judgments(self.directory / "judgments.jsonl")
        newest = {}
        for row in ledger + unknown:
            newest[mb.judgment_key(row)] = row
        with_writer = mb.JsonlWriter(self.directory / "judgments.jsonl")
        try:
            for key, row in newest.items():
                if current.get(key, {}).get("attempt_id") != row["attempt_id"]:
                    with_writer.write(row)
        finally:
            with_writer.close()

    async def dispatch(self, engine, job):
        max_attempts = min(6, max(1, int(engine.retry.get("max_attempts", 6))))
        started_at, started = mb.utc_now(), engine.clock()
        final = None
        for number in range(1, max_attempts + 1):
            if self.fatal:
                break
            while True:
                deadline = self.cooldown
                wait = deadline - engine.clock()
                if wait <= 0:
                    break
                await engine.sleep(wait)
                if self.cooldown <= deadline:
                    break
            if self.fatal:
                break
            reserve = self.settings.reservation(job.user_text)
            if not engine.budget.reserve(job.candidate_model, reserve):
                break
            aid = uuid4().hex
            base = {**mb.judge_row_base(job, self.run_id, self.judge_id, self.settings),
                    "execution": "sync", "attempt_id": aid, "attempt_number": number, "attempts": 1,
                    "reservation_usd": reserve, "started_at": mb.utc_now()}
            self.inflight[aid] = base
            mb.write_json(self.directory / "inflight.json", self.inflight)
            retry, delay = False, 0.0
            request_start = engine.clock()
            try:
                response = await engine.client.responses.create(**self.settings.request(job.user_text),
                    extra_headers={"X-Client-Request-Id": aid})
                result = mb.parse_judgment(response, self.settings, job.candidate)
                result.update(response_id=getattr(response, "id", None),
                              provider_request_id=getattr(response, "_request_id", None),
                              latency_s=round(engine.clock() - request_start, 3))
            except Exception as exc:
                status, retryable, after = mb.error_info(exc)
                headers = getattr(getattr(exc, "response", None), "headers", None) or {}
                if after is None and headers.get("retry-after"):
                    try:
                        after = max(0, (parsedate_to_datetime(headers["retry-after"]) - datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        pass
                definite = status is not None
                rejected = status in {400, 401, 403, 404, 409, 422, 429}
                result = {"status": "error" if definite else "unknown_outcome", "error_status": status,
                          "error": f"{type(exc).__name__}: HTTP {status}" if definite else f"{type(exc).__name__}: acceptance uncertain",
                          "cost_usd": 0.0 if rejected else None, "standard_equivalent_usd": 0.0 if rejected else None,
                          "billing_status": "not_executed" if rejected else "unknown",
                          "provider_request_id": getattr(exc, "request_id", None)}
                self.fatal |= status in {400, 401, 403, 404, 405, 422, 501}
                retry = definite and retryable and not self.fatal and number < max_attempts
                delay = mb.backoff_delay(number, float(engine.retry.get("base_delay_s", 2)),
                                         float(engine.retry.get("max_delay_s", 60)), None, engine.rng)
                if after is not None:
                    delay = max(delay, after)
                if status == 429:
                    self.cooldown = max(self.cooldown, engine.clock() + delay)
            row = {**base, **result, "finished_at": mb.utc_now()}
            bj.append_attempts(self.directory, [row])
            self.inflight.pop(aid)
            mb.write_json(self.directory / "inflight.json", self.inflight)
            engine.budget.settle(job.candidate_model, reserve, row["cost_usd"] if row.get("cost_usd") is not None else reserve)
            final = {**row, "attempts": number, "started_at": started_at, "elapsed_s": round(engine.clock() - started, 3)}
            if not retry:
                break
            if getattr(self, "cooldown", 0) <= engine.clock():
                await engine.sleep(delay)
        return final


def run_sync_judge(args, cfg, settings, *, client=None, sleep=asyncio.sleep):
    judge_id = args.judge_id or settings.prompt_cache_key
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", judge_id):
        raise ValueError("Invalid judge-id.")
    cap = args.budget_usd if args.budget_usd is not None else settings.budget_usd
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("Judge budget must be finite and nonnegative.")
    ctx, _ = mb.load_run(cfg, args.run_id)
    from singlish.eval.bench_combine import validate_baseline

    if cfg.get("baseline"):
        validate_baseline(ctx, settings)
    directory = mb.judge_dir(ctx.run_dir, judge_id)
    manifest_path = directory / "manifest.json"

    def inspect():
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        if manifest and manifest["judge_hash"] != settings.judge_hash:
            raise RuntimeError("Judge settings changed; use a fresh --judge-id.")
        if manifest and any(manifest["judge"].get(n, getattr(settings, n)) != getattr(settings, n) for n in mb.JUDGE_COST_FIELDS):
            raise RuntimeError("Frozen judge prices changed; use a fresh --judge-id.")
        if manifest and manifest.get("batch_sources"):
            raise ValueError("This historical judge links Batch results; use a fresh --judge-id for normal-only grading.")
        all_jobs, all_skips = mb.plan_judge_jobs(ctx, settings)
        jobs, skipped = mb.plan_judge_jobs(ctx, settings, args.models, args.limit)
        eligible_counts = Counter(j.candidate_model for j in all_jobs)
        partition = {"total_candidates": len(all_jobs) + len(all_skips),
                     "normal_candidates": len(all_jobs), "normal_by_model": dict(eligible_counts)}
        if manifest and manifest.get("selection") and manifest["selection"] != partition:
            raise ValueError("Frozen candidate partition changed.")
        existing = mb.latest_judgments(directory / "judgments.jsonl")
        # Reflect durable attempts even before crash recovery writes the latest-grade view.
        ledger_path = directory / "attempts.jsonl"
        latest = {mb.judgment_key(r): r for r in mb.read_jsonl(ledger_path)} if ledger_path.exists() else {}
        for row in latest.values():
            key = mb.judgment_key(row)
            if existing.get(key, {}).get("attempt_id") != row["attempt_id"]:
                existing[key] = row
        inflight_path = directory / "inflight.json"
        if inflight_path.exists():
            known = {r.get("attempt_id") for r in mb.read_jsonl(ledger_path)} if ledger_path.exists() else set()
            for aid, row in json.loads(inflight_path.read_text()).items():
                if aid not in known:
                    existing[mb.judgment_key(row)] = {**row, "status": "unknown_outcome"}
        pending = [j for j in jobs if mb.needs_judgment(existing.get(j.key), j, args.retry_failed)]
        return manifest, jobs, skipped, pending, partition

    if args.dry_run:
        manifest, jobs, skipped, pending, partition = inspect()
        totals = combined_accounting(ctx.run_dir, directory, {})
        observed = [r["cost_usd"] for r in normal_attempts(directory) if r.get("status") == "ok" and r.get("cost_usd") is not None]
        projected = (len(pending) * sum(observed) / len(observed)) if observed else sum(
            settings.cost((len(json.dumps(settings.request(j.user_text), ensure_ascii=False).encode("utf-8")) + 3) // 4, 0, 1000) for j in pending)
        basis = "Observed mean" if observed else "Uncached estimate at 4 UTF-8 bytes/token and 1,000 output tokens; not a ceiling"
        result = {**partition, "pending": len(pending), "projected_usd": projected, "estimate_basis": basis,
                  "budget_usd": cap, "remaining_budget_usd": max(0, cap - totals["estimated_spend_usd"] - totals["reserved_usd"]), "accounting": totals}
        print(json.dumps(result, indent=2))
        return result
    with bj.judge_lock(directory):
        manifest, jobs, skipped, pending, partition = inspect()
        if manifest is None:
            manifest = {"run_id": ctx.run_id, "judge_id": judge_id, "judge_hash": settings.judge_hash,
                        "judge": {**settings.identity(), **{n: getattr(settings, n) for n in mb.JUDGE_COST_FIELDS}, "pricing_date": settings.pricing_date},
                        "schema": mb.GRADE_FORMAT, "created_at": mb.utc_now(),
                        "grading_contract_hash": mb.canonical_hash(grading_contract(settings.identity()), 64),
                        "selection": partition, "invocations": []}
            mb.write_json(manifest_path, manifest)
        journal = Journal(directory, settings, ctx.run_id, judge_id)
        journal.recover()
        manifest, jobs, skipped, pending, partition = inspect()
        attempts = normal_attempts(directory)
        spent = defaultdict(float)
        for row in attempts:
            spent[row["candidate_model"]] += row["cost_usd"] if row.get("cost_usd") is not None else row.get("reservation_usd", 0)
        budget = mb.Budget(cap, None, spent)
        writer = mb.JsonlWriter(directory / "judgments.jsonl")
        invocation = {**partition, "pending": len(pending), "started_at": mb.utc_now()}
        owned = client is None
        engine = None
        closed = False
        try:
            existing = mb.latest_judgments(directory / "judgments.jsonl")
            for job in skipped:
                if (existing.get(job.key) or {}).get("status") != "skipped_no_candidate":
                    writer.write({**mb.judge_row_base(job, ctx.run_id, judge_id, settings), "status": "skipped_no_candidate",
                                  "execution": "sync", "cost_usd": 0.0, "finished_at": mb.utc_now()})
            if pending:
                if client is None:
                    from openai import AsyncOpenAI
                    key = os.environ.get(settings.api_key_env)
                    if not key:
                        raise RuntimeError(f"Set {settings.api_key_env} for the normal judge.")
                    client = AsyncOpenAI(api_key=key, base_url=settings.base_url, timeout=float(cfg.get("timeout_s", 180)), max_retries=0)
                engine = mb.JudgeEngine(settings, client, writer, budget, cfg.get("retry", {}), ctx.run_id, judge_id,
                    concurrency=args.concurrency, sleep=sleep, progress_every=int(cfg.get("progress_every", 50)), journal=journal)
                async def execute():
                    nonlocal closed
                    try:
                        return await engine.run(pending)
                    finally:
                        if owned:
                            closed = True
                            await client.close()
                asyncio.run(execute())
        finally:
            writer.close()
            if owned and client is not None and not closed:
                asyncio.run(client.close())
            invocation.update(finished_at=mb.utc_now(), fatal_error=journal.fatal,
                budget_exhausted=sorted(budget.exhausted), status_counts={f"{m}/{s}": n for (m, s), n in (engine.counts.items() if engine else [])},
                spent_usd=dict(budget.spent))
            manifest["invocations"].append(invocation)
            mb.write_json(manifest_path, manifest)
        mb.build_paired(ctx)
        print(json.dumps(invocation, indent=2))
        return invocation
