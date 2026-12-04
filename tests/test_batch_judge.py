"""Batch lifecycle tests use a real tiny frozen benchmark and a fake OpenAI SDK."""
import copy
import json
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from singlish.eval import batch_judge as bj
from singlish.eval import multilingual_bench as mb
from test_multilingual_bench import env, jenv, args, grade, infer, responses  # noqa: F401


class FakeBatchClient:
    def __init__(self):
        self.files = NS(create=self.upload, content=self.content)
        self.batches = NS(create=self.create, retrieve=self.retrieve, list=self.list, cancel=self.cancel)
        self.uploads, self.remote, self.blobs = {}, {}, {}
        self.calls = []
        self.lose_create_response = False
        self.responder = None

    def upload(self, file, purpose):
        assert purpose == "batch"
        file_id = f"file-{len(self.uploads)}"
        self.uploads[file_id] = file.read()
        self.calls.append("upload")
        return NS(id=file_id)

    def create(self, **kwargs):
        assert kwargs["endpoint"] == "/v1/responses" and kwargs["completion_window"] == "24h"
        batch_id = f"batch-{len(self.remote)}"
        batch = NS(id=batch_id, status="in_progress", metadata=kwargs["metadata"],
                   input_file_id=kwargs["input_file_id"], created_at=1000, completed_at=None,
                   output_file_id=None, error_file_id=None, request_counts=None)
        self.remote[batch_id] = batch
        self.calls.append("create")
        if self.lose_create_response:
            raise TimeoutError("lost acknowledgement")
        return batch

    def retrieve(self, batch_id):
        self.calls.append("retrieve")
        return self.remote[batch_id]

    def list(self, limit):
        self.calls.append("list")
        return list(self.remote.values())

    def cancel(self, batch_id):
        self.calls.append("cancel")
        self.remote[batch_id].status = "cancelling"
        return self.remote[batch_id]

    def content(self, file_id):
        self.calls.append("download")
        return NS(content=self.blobs[file_id])

    def complete(self, batch_id="batch-0", status="completed", records=None, error_records=None):
        batch = self.remote[batch_id]
        batch.status, batch.completed_at = status, 1100
        requests = [json.loads(line) for line in self.uploads[batch.input_file_id].splitlines()]
        if records is None:
            records = [self.result(r) for r in reversed(requests)]
        batch.output_file_id = f"out-{batch_id}"
        self.blobs[batch.output_file_id] = b"".join(bj.encode(r) + b"\n" for r in records)
        if error_records:
            batch.error_file_id = f"err-{batch_id}"
            self.blobs[batch.error_file_id] = b"".join(bj.encode(r) + b"\n" for r in error_records)

    @staticmethod
    def result(request):
        return {"custom_id": request["custom_id"], "error": None, "response": {
            "status_code": 200, "request_id": "req-test", "body": {
                "model": "gpt-6.1-sol", "status": "completed",
                "output": [{"type": "reasoning", "summary": [], "private_trace": "DO NOT RETAIN"},
                           {"type": "message", "content": [{"type": "output_text", "text": json.dumps(grade())}]}],
                "usage": {"input_tokens": 1200, "output_tokens": 300,
                          "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 200},
                          "output_tokens_details": {"reasoning_tokens": 200}}}}}


@pytest.fixture
def benv(jenv):
    jenv.cfg["judge"].update(execution="batch", reasoning_effort="medium",
                             prompt_cache_key="singlish-judge-v3-batch-medium")
    jenv.client = FakeBatchClient()
    jenv.directory = jenv.tmp / "out/j/judge/singlish-judge-v3-batch-medium"
    return jenv


def run(benv, action="submit", *extra):
    return mb.run_judge(args("judge", "--run-id", "j", "--batch-action", action, *extra),
                        benv.cfg, client=benv.client)


def latest(benv):
    return list(mb.latest_judgments(benv.directory / "judgments.jsonl").values())


def test_default_contract_and_read_only_dry_run(benv):
    result = run(benv, "submit", "--dry-run")
    assert result["pending"] == 20 and result["projected_usd"] > 0
    assert not benv.directory.exists() and benv.client.calls == []
    run(benv)
    request = json.loads(next(iter(benv.client.uploads.values())).splitlines()[0])
    settings = mb.judge_settings(benv.cfg)
    assert request["body"]["reasoning"] == {"effort": "medium"}
    assert request["body"]["model"] == "gpt-6.1-sol"
    assert request["body"]["text"] == {"format": mb.GRADE_FORMAT}
    assert request["body"]["input"][0]["content"] == settings.system
    assert request["body"]["store"] is False and "temperature" not in request["body"]
    assert "inkling" not in json.dumps(request) and "kimi" not in json.dumps(request)
    assert run(benv)["pending"] == 0 and benv.client.calls.count("create") == 1


def test_shuffled_results_collection_is_idempotent_and_reports(benv):
    run(benv)
    benv.client.complete()
    result = run(benv, "collect")
    assert result["completed_grades"] == 20 and result["reserved_usd"] == 0
    assert result["estimated_spend_usd"] == pytest.approx(20 * (200 * 1.25 + 1000 * .05 + 300 * 5) / 1e6)
    assert result["standard_equivalent_usd"] == pytest.approx(2 * result["estimated_spend_usd"])
    rows = latest(benv)
    assert all(r["batch_turnaround_s"] == 100 and r["provider_request_id"] == "req-test" for r in rows)
    assert all("latency_s" not in r and r["reasoning_effort"] == "medium" for r in rows)
    assert "DO NOT RETAIN" not in (benv.directory / "attempts.jsonl").read_text()
    before = (benv.directory / "attempts.jsonl").read_bytes()
    run(benv, "collect")
    assert (benv.directory / "attempts.jsonl").read_bytes() == before
    assert len(latest(benv)) == 20 and run(benv)["pending"] == 0
    summary = mb.run_score(args("score", "--run-id", "j", "--bootstrap", "10"), benv.cfg)
    assert summary["judge"][benv.directory.name]["batch"]["completed_grades"] == 20
    text = "\n".join(mb.judge_tables(summary))
    assert "Equivalent Standard cost" in text and "50% lower" in text
    paired = list(mb.read_jsonl(benv.tmp / "out/j/paired.jsonl"))
    assert all(benv.directory.name in r["judge"] for item in paired for r in item["responses"].values())


def test_crash_after_ledger_append_recovers_without_duplicates(benv, monkeypatch):
    run(benv)
    benv.client.complete()
    original = bj.materialize
    monkeypatch.setattr(bj, "materialize", lambda directory: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError, match="crash"):
        run(benv, "collect")
    assert len(bj.ledger(benv.directory)) == 20
    monkeypatch.setattr(bj, "materialize", original)
    run(benv, "collect")
    assert len(bj.ledger(benv.directory)) == len(latest(benv)) == 20


def test_ambiguous_creation_reconciles_and_never_resubmits(benv):
    benv.client.lose_create_response = True
    with pytest.raises(TimeoutError):
        run(benv)
    run(benv)
    assert benv.client.calls.count("create") == 1 and "list" in benv.client.calls


def test_uncertain_creation_stops_without_duplicate(benv):
    benv.client.lose_create_response = True
    with pytest.raises(TimeoutError):
        run(benv)
    benv.client.remote.clear()
    with pytest.raises(RuntimeError, match="uncertain"):
        run(benv)
    assert benv.client.calls.count("create") == 1


@pytest.mark.parametrize("bad", ["unknown", "duplicate", "cross_file_duplicate"])
def test_bad_ids_import_nothing(benv, bad):
    run(benv)
    request = json.loads(next(iter(benv.client.uploads.values())).splitlines()[0])
    record = benv.client.result(request)
    records = [record]
    errors = None
    if bad == "unknown":
        record["custom_id"] = "unknown"
    elif bad == "duplicate":
        records.append(copy.deepcopy(record))
    else:
        errors = [copy.deepcopy(record)]
    benv.client.complete(records=records, error_records=errors)
    with pytest.raises(RuntimeError, match="Unknown or duplicate"):
        run(benv, "collect")
    assert bj.ledger(benv.directory) == []


def test_expiration_partial_results_retry_and_cumulative_budget(benv):
    run(benv, "submit", "--limit", "1")
    reqs = [json.loads(line) for line in next(iter(benv.client.uploads.values())).splitlines()]
    benv.client.complete(status="expired", records=[benv.client.result(reqs[0])])
    first = run(benv, "collect")
    assert first["completed_grades"] == 1 and first["unknown_billing_attempts"] == 1
    assert first["reserved_usd"] > 0 and next(r for r in latest(benv) if r["status"] == "error")["cost_usd"] is None
    run(benv, "submit", "--limit", "1")
    assert len(benv.client.uploads) == 2
    benv.client.complete("batch-1")
    final = run(benv, "collect")
    assert final["completed_grades"] == 2 and len(bj.ledger(benv.directory)) == 3
    assert final["estimated_spend_usd"] > first["estimated_spend_usd"]
    assert final["reserved_usd"] > 0  # unknown old billing remains reserved after successful retry


@pytest.mark.parametrize("kind", ["invalid", "truncated", "refusal", "http", "failed_status"])
def test_failed_grades_visible_and_explicit_retry(benv, kind):
    run(benv, "submit", "--limit", "1")
    reqs = [json.loads(line) for line in next(iter(benv.client.uploads.values())).splitlines()]
    records = [benv.client.result(r) for r in reqs]
    for record in records:
        response = record["response"]
        body = response["body"]
        if kind == "invalid":
            body["output"][1]["content"][0]["text"] = "bad JSON"
        elif kind == "truncated":
            body["status"] = "incomplete"
        elif kind == "refusal":
            body["output"][1]["content"] = [{"type": "refusal", "refusal": "cannot"}]
        elif kind == "http":
            response["status_code"] = 400
        else:
            body["status"] = "failed"
    benv.client.complete(records=records)
    result = run(benv, "collect")
    assert result["completed_grades"] == 0 and all(r["status"] != "ok" for r in latest(benv))
    assert all(r["cost_usd"] > 0 for r in latest(benv))
    run(benv, "submit", "--limit", "1")
    assert len(benv.client.uploads) == 1
    run(benv, "submit", "--limit", "1", "--retry-failed")
    assert len(benv.client.uploads) == 2


def test_transient_http_error_retries_after_terminal_collection(benv):
    run(benv, "submit", "--limit", "1")
    reqs = [json.loads(line) for line in next(iter(benv.client.uploads.values())).splitlines()]
    records = [benv.client.result(r) for r in reqs]
    records[0]["response"]["status_code"] = 503
    benv.client.complete(records=records)
    run(benv, "submit", "--limit", "1")
    assert len(benv.client.uploads) == 1
    run(benv, "collect")
    run(benv, "submit", "--limit", "1")
    assert len(benv.client.uploads) == 2


def test_budget_caps_outstanding_and_retry_spend(benv):
    result = run(benv, "submit", "--budget-usd", "0.000001")
    assert result["budget_shortfall"] == 20 and benv.client.calls == []
    result = run(benv, "submit", "--limit", "1")
    assert result["reserved_usd"] > 0
    result = run(benv, "submit", "--budget-usd", str(result["reserved_usd"]))
    assert result["budget_shortfall"] == 18 and len(benv.client.uploads) == 1


def test_lock_and_concurrency_errors(benv):
    with pytest.raises(ValueError, match="concurrency"):
        run(benv, "submit", "--concurrency", "8")
    with bj.judge_lock(benv.directory):
        with pytest.raises(RuntimeError, match="Another command"):
            run(benv)


def test_cancel_and_status_do_not_create_new_batches(benv):
    run(benv, "submit", "--limit", "1")
    result = run(benv, "status")
    assert result["active_requests"] == 2
    run(benv, "cancel")
    assert "cancel" in benv.client.calls and benv.client.calls.count("create") == 1
    benv.client.complete(status="cancelled", records=[])
    assert run(benv, "collect")["unknown_billing_attempts"] == 2


def test_artifact_checksums_and_stale_prepared_candidate(benv):
    # Stop after preparation, before upload; an invocation without a key still leaves resumable artifacts.
    original = benv.client.files.create
    benv.client.files.create = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline"))
    with pytest.raises(RuntimeError, match="offline"):
        run(benv, "submit", "--limit", "1")
    benv.client.files.create = original
    path, _, _ = bj.states(benv.directory)[0]
    target = responses(benv, "j")[0]
    with (benv.tmp / "out/j/responses.jsonl").open("a") as stream:
        stream.write(json.dumps({**target, "content": "Changed candidate lah"}) + "\n")
    with pytest.raises(RuntimeError, match="stale candidate"):
        run(benv, "submit", "--limit", "1")
    assert benv.client.uploads == {}
    (path.parent / "requests.jsonl").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="checksum"):
        run(benv, "status")


def test_benchmark_changes_rejected_before_api_calls(benv):
    target = benv.set_dir / "singlish/samples.jsonl"
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises((RuntimeError, ValueError), match="checksum|match|Checksum"):
        run(benv)
    assert benv.client.calls == []


def test_identity_changes_require_fresh_judge(benv):
    run(benv)
    benv.cfg["judge"]["reasoning_effort"] = "high"
    with pytest.raises(RuntimeError, match="fresh --judge-id"):
        run(benv, "collect")


def test_utf8_split_and_oversized_request():
    entries = [{"custom_id": str(i), "body": "你好"} for i in range(3)]
    one = len(bj.encode(entries[0])) + 1
    assert len(list(bj.split_requests(entries, max_bytes=one * 2))) == 2
    assert len(list(bj.split_requests(entries, max_requests=1))) == 3
    with pytest.raises(ValueError, match="Individual Batch request"):
        list(bj.split_requests(entries, max_bytes=one - 1))


def test_long_context_pricing_and_full_request_reservation(benv):
    settings = mb.judge_settings(benv.cfg)
    assert settings.cost(272001, 0, 1000) == pytest.approx((272001 * 2 + 7500) / 1e6)
    assert settings.cost(272000, 0, 1000) == pytest.approx((272000 + 5000) / 1e6)
    assert settings.cost(1000, 0, 100) == replace(settings, execution="sync").cost(1000, 0, 100) * .5
    assert settings.reservation("你好") > settings.cost(len(settings.system), 0, settings.max_output_tokens)


def test_changed_benchmark_manifest_identity_rejected(benv):
    manifest = benv.set_dir / "manifest.json"
    value = json.loads(manifest.read_text())
    value["audit_note"] = "Different published manifest"
    mb.write_json(manifest, value)
    with pytest.raises(RuntimeError, match="no longer matches"):
        run(benv)
    assert benv.client.calls == []


def test_prepared_cancel_releases_reservation_without_provider_calls(benv):
    benv.client.files.create = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline"))
    with pytest.raises(RuntimeError, match="offline"):
        run(benv, "submit", "--limit", "1")
    assert bj.accounting(benv.directory)["reserved_usd"] > 0
    result = run(benv, "cancel")
    assert result["reserved_usd"] == 0 and result["estimated_spend_usd"] == 0
    assert benv.client.calls == []


def test_definitive_create_rejection_is_resumable_and_unsupported_endpoint_clear(benv):
    class Rejection(Exception):
        status_code = 404

    original = benv.client.batches.create
    benv.client.batches.create = lambda **kwargs: (_ for _ in ()).throw(Rejection())
    with pytest.raises(RuntimeError, match="no synchronous fallback"):
        run(benv, "submit", "--limit", "1")
    assert bj.states(benv.directory)[0][1]["status"] == "prepared"
    benv.client.batches.create = original
    run(benv, "submit", "--limit", "1")
    assert len(benv.client.uploads) == 1 and len(benv.client.remote) == 1


def test_missing_body_and_negative_usage_remain_unknown(benv):
    run(benv, "submit", "--limit", "1")
    reqs = [json.loads(line) for line in next(iter(benv.client.uploads.values())).splitlines()]
    records = [benv.client.result(r) for r in reqs]
    records[0]["response"]["body"] = "not an envelope"
    records[1]["response"]["body"]["usage"]["output_tokens"] = -10
    benv.client.complete(records=records)
    result = run(benv, "collect")
    assert result["unknown_billing_attempts"] == 2 and result["reserved_usd"] > 0
    assert next(r for r in latest(benv) if r["custom_id"] == records[0]["custom_id"])["status"] == "invalid"


def test_batch_report_renders_with_existing_figures(benv):
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    run(benv)
    benv.client.complete()
    run(benv, "collect")
    mb.run_score(args("score", "--run-id", "j", "--bootstrap", "10"), benv.cfg)
    path = mb.run_report(args("report", "--run-id", "j"), benv.cfg)
    assert "Batch execution" in path.read_text() and "Equivalent Standard cost" in path.read_text()
    assert (benv.tmp / "out/j/scores" / mb.SCORING_VERSION / "figures" / f"judge_{benv.directory.name}_en2sg_means.png").exists()


def test_new_skip_survives_rebuilding_old_attempts(benv):
    run(benv)
    benv.client.complete()
    run(benv, "collect")
    target = responses(benv, "j")[0]
    with (benv.tmp / "out/j/responses.jsonl").open("a") as stream:
        stream.write(json.dumps({**target, "status": "truncated", "content": ""}) + "\n")
    run(benv)
    rows = mb.current_judgments(benv.tmp / "out/j")[benv.directory.name]
    assert rows[("en2sg", target["sample_id"], target["model_key"])]["status"] == "skipped_no_candidate"
    # Restoring a usable candidate must schedule a new grade, rather than trusting an old ledger row.
    with (benv.tmp / "out/j/responses.jsonl").open("a") as stream:
        stream.write(json.dumps(target) + "\n")
    result = run(benv, "submit", "--dry-run")
    assert result["pending"] == 1


def test_failed_validation_requires_explicit_retry(benv):
    run(benv, "submit", "--limit", "1")
    benv.client.complete(status="failed", records=[])
    run(benv, "collect")
    run(benv, "submit", "--limit", "1")
    assert benv.client.calls.count("create") == 1
    run(benv, "submit", "--limit", "1", "--retry-failed")
    assert benv.client.calls.count("create") == 2


@pytest.mark.parametrize("execution", ["sync", "batch"])
@pytest.mark.parametrize("written", [None, 0, 200, -1, True, "200"])
def test_usage_estimates_and_reservations(benv, execution, written):
    settings = replace(mb.judge_settings(benv.cfg), execution=execution)
    details = {"cached_tokens": 1000}
    if written is not None:
        details["cache_write_tokens"] = written
    response = bj.namespace({"status": "completed", "output_text": json.dumps(grade()),
                             "usage": {"input_tokens": 1200, "output_tokens": 300, "input_tokens_details": details}})
    row = mb.parse_judgment(response, settings, "Wah nice lah")
    if type(written) not in {int, type(None)} or (written is not None and written < 0):
        assert row["cost_usd"] is None and row["billing_status"] == "unknown"
    else:
        assert row["cost_usd"] == pytest.approx(settings.cost(1200, 1000, 300, written))
        assert row["cache_write_usage"] == ("unspecified" if written is None else "reported")
        assert row["cost_policy"] == mb.COST_POLICY
        assert settings.reservation("Wah nice lah") > row["cost_usd"]
    assert row["usage_raw"]["input_tokens_details"] == details


def test_batch_accounting_retries_unknowns_stale_and_pending(benv):
    run(benv, "submit", "--limit", "1")
    pending = mb.run_score(args("score", "--run-id", "j", "--bootstrap", "10"), benv.cfg)
    account = pending["judge"][benv.directory.name]["accounting"]
    assert account["active_requests"] == 2 and account["reserved_usd"] > 0 and not account["estimate_complete"]
    benv.client.complete()
    run(benv, "collect")
    old = bj.ledger(benv.directory)[0]
    # Another collected attempt for the same candidate, plus unknown billing for a stale candidate.
    bj.append_attempts(benv.directory, [{**old, "submission_id": "retry", "cost_usd": .1, "standard_equivalent_usd": .2},
                                      {**old, "submission_id": "stale", "candidate": "old lah", "cost_usd": None,
                                       "standard_equivalent_usd": None}])
    before = (benv.directory / "attempts.jsonl").read_bytes()
    summary = mb.run_score(args("score", "--run-id", "j", "--bootstrap", "10"), benv.cfg)
    result = summary["judge"][benv.directory.name]
    account = result["accounting"]
    groups = list(result["attempt_cost_by_variant_model"]["en2sg"].values())
    assert account["attempts"] == 4 and account["unknown_billing_attempts"] == 1
    assert not account["estimate_complete"] and not account["standard_estimate_complete"]
    assert sum(g["estimated_spend_usd"] for g in groups) == pytest.approx(account["estimated_spend_usd"])
    assert sum(g["attempts"] for g in groups) == account["attempts"]
    assert result["variants"]["en2sg"]["latest_judgment_cost"]["attempts"] == 2
    mb.run_score(args("score", "--run-id", "j", "--bootstrap", "10"), benv.cfg)
    assert (benv.directory / "attempts.jsonl").read_bytes() == before


def test_cost_long_context_boundary(benv):
    settings = mb.judge_settings(benv.cfg)
    assert settings.cost(272000, 0, 100) == pytest.approx(.5 * (272000 * 2 + 100 * 10) / 1e6)
    assert settings.cost(272001, 0, 100) == pytest.approx(.5 * (272001 * 4 + 100 * 15) / 1e6)


def test_queue_limit_validation_releases_reservation_and_can_retry(benv):
    run(benv, "submit", "--limit", "1")
    batch = benv.client.remote["batch-0"]
    batch.status = "failed"
    batch.request_counts = {"total": 0, "completed": 0, "failed": 0}
    batch.errors = {"object": "list", "data": [{"code": "token_limit_exceeded", "message": "Queue limit reached"}]}
    result = run(benv, "collect")
    assert result["reserved_usd"] == 0 and result["unknown_billing_attempts"] == 0
    assert all(r["cost_usd"] == 0 and r["billing_status"] == "not_executed" and r["retryable"]
               for r in bj.ledger(benv.directory))
    run(benv, "submit", "--limit", "1")
    assert len(benv.client.remote) == 2


def test_queue_error_with_execution_evidence_keeps_unknown_billing(benv):
    run(benv, "submit", "--limit", "1")
    batch = benv.client.remote["batch-0"]
    batch.status = "failed"
    batch.request_counts = {"total": 2, "completed": 1, "failed": 1}
    batch.errors = {"object": "list", "data": [{"code": "token_limit_exceeded"}]}
    result = run(benv, "collect")
    assert result["reserved_usd"] > 0 and result["unknown_billing_attempts"] == 2
