"""Offline readers for historical Batch artifacts and durable judge storage."""
from contextlib import contextmanager
import fcntl
import json
import os

from singlish.eval import multilingual_bench as mb

TERMINAL = {"completed", "failed", "expired", "cancelled"}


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
