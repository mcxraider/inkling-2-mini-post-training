"""Distil Kimi SFT examples and export resumable candidate artifacts.

Pools that need input text first make an author call (its output becomes the user's text);
every job then makes one distillation call. Only the distillation call is trained on.
"""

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
from threading import Lock

from jinja2 import Environment, StrictUndefined, TemplateError
import yaml

from singlish.data.answer_format import ANSWER_FORMAT_VERSION, with_output_block
from singlish.data.authentic import apply_source_jobs
from singlish.data.grid import REGISTER_GUIDE_PHRASES, build_jobs, feature_inventory
from singlish.data.filters import PARTICLES
from singlish.data.progress import Progress
from singlish.data.kimi import ChatClient, FatalRequest, RequestsExhausted, gateway_limiter, role_spec
from singlish.data.prompt_builder import AUTHOR_ATTEMPTS, PromptBuilder, primary_feature, required_token, token_present
from singlish.data.schema import validate_chat_example
from singlish.data.shards import SHARD_SIZE, write_shards
from singlish.utils.run import PROJECT_ROOT, load_experiment


ENVIRONMENT = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
PIPELINE_VERSION = "distill-v3"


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


JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
# The answer quoting the format back, e.g. a nested {"answer": ...} or "the JSON".
FORMAT_ECHO = re.compile(r'\{\s*"answer"|"answer"\s*:|\bjson\b', re.IGNORECASE)
# A preamble before a translation. Unlike META_LEAD, a bare "Sure"/"Okay" is allowed:
# the translated text itself can start with one ("Sure lah, I come.").
TRANSLATION_LEAD = re.compile(
    r"^\s*(?:here(?:'s| is| are)\b|below is\b|as requested\b|(?:sure|okay|certainly)[,!.]?\s+here(?:'s| is)\b)",
    re.IGNORECASE,
)
# Commentary lines a translation must not carry: notes, alternatives, breakdowns, offers.
NOTE_LINE = re.compile(
    r"^\s*(?:\*\*)?(?:quick |a (?:couple|few) (?:of )?(?:quick )?)?notes?\b"
    r"|^\s*(?:\*\*)?(?:alternatives?|alternative versions?|breaking it down|word-by-word)\b"
    r"|^\s*let me know\b",
    re.IGNORECASE | re.MULTILINE,
)


def answer_json(content, kind):
    """Extract the answer from Kimi's {"answer": "..."} reply, enforcing the format."""
    text = JSON_FENCE.sub("", content.strip())
    try:
        value = json.loads(text)
    except ValueError:
        raise ValueError("Answer is not the required JSON object.") from None
    if not isinstance(value, dict):
        raise ValueError("Answer is not the required JSON object.")
    answer = value.get("answer")
    if set(value) != {"answer"} or not isinstance(answer, str) or not answer.strip():
        raise ValueError('Answer JSON must have only a non-empty "answer" string.')
    answer = answer.strip()
    if FORMAT_ECHO.search(answer):
        raise ValueError("Answer mentions the output format.")
    if kind == "translate" and (TRANSLATION_LEAD.match(answer) or NOTE_LINE.search(answer)):
        raise ValueError("Translation answer contains commentary.")
    return answer


def task_answer(raw, kind):
    """Parse an ordinary assistant completion whose content is the {"answer": ...} object."""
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
    return {"role": "assistant", "content": answer_json(message["content"], kind), "reasoning_content": reasoning.strip()}


def author_output(raw, input_kind):
    """Parse an author completion; it needs no reasoning trace, only finished text."""
    envelope = json.loads(raw)
    choices = envelope.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected one author completion.")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Author text truncated, filtered or incomplete.")
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str) or not message["content"].strip():
        raise ValueError("Missing author text.")
    text = message["content"].strip()
    if input_kind != "passage_question":
        return {"content": clean_source(text), "question": None}
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except ValueError:
        raise ValueError("Author passage is not JSON.") from None
    if not isinstance(value, dict) or not all(isinstance(value.get(key), str) and value[key].strip() for key in ("passage", "question")):
        raise ValueError("Author JSON needs passage and question strings.")
    return {"content": value["passage"].strip(), "question": value["question"].strip()}


SOURCE_LABEL = re.compile(
    r"^\s*(?:\*\*)?(?:singlish|english|manglish|malay|mandarin|tamil|indonesian|translation|message|passage|text|draft|notes?)"
    r"(?:\*\*)?\s*:\s*", re.IGNORECASE,
)
META_LEAD = re.compile(r"(?i)^\s*(?:here(?:'s| is| are)\b|sure\b|okay\b|certainly\b|below is\b|as requested\b)")
QUOTES = {'"': '"', "“": "”", "'": "'"}


def clean_source(text):
    """Drop a leading label and one pair of wrapping quotes; the gate judges the rest."""
    text = SOURCE_LABEL.sub("", text.strip(), count=1).strip()
    close = QUOTES.get(text[:1])
    if close and len(text) > 2 and text.endswith(close) and close not in text[1:-1]:
        text = text[1:-1].strip()
    return text


# Generous word bands per requested length; they catch empty or runaway texts, not style.
LENGTH_WORDS = {"short": (1, 90), "medium": (10, 240), "long": (35, 700)}
SCRIPTS = {"Mandarin": r"[一-鿿]", "Tamil": r"[஀-௿]"}


def script_share(text, pattern):
    letters = [char for char in text if char.isalpha()]
    return sum(bool(re.match(pattern, char)) for char in letters) / max(1, len(letters))


def gate_source(job, meta, content, question=None):
    """Return None if the authored input is usable, else the reason it is not."""
    if not content or META_LEAD.match(content):
        return "authored text is empty or starts with commentary"
    language = job.get("language") if meta["input"] in {"target", "passage_question"} else None
    if language in SCRIPTS:
        texts = [content] + ([question] if question else [])
        if any(script_share(text, SCRIPTS[language]) < .5 for text in texts):
            return f"authored text is not mostly in {language} script"
        words = len(content) // 2 if language == "Mandarin" else len(content.split())
    else:
        if any(script_share(content, pattern) > .05 for pattern in SCRIPTS.values()):
            return "authored text uses an unexpected script"
        words = len(content.split())
    low, high = LENGTH_WORDS.get(job.get("length"), (1, 700))
    if not low <= words <= high:
        return f"authored text has {words} words; {job.get('length')} expects {low}–{high}"
    feature = primary_feature(job)
    if meta["feature_in"] == "input" and feature:
        if feature.get("subgroup") == "particle_free":
            if PARTICLES.search(content):
                return "authored text uses a particle but must be particle-free"
        elif (token := required_token(feature)) and not token_present(content, token):
            return f'authored text does not contain "{token}"'
    if meta["feature_in"] == "output" and meta["input"] == "english" and feature and (
        feature["group"] == "local_vocabulary" or feature.get("subgroup") == "exclamation"
    ):
        # A draft that already uses the word leaves the rewrite nothing to do. Other tokens
        # ("never", "until", "what") are ordinary English and stay allowed.
        if (token := required_token(feature)) and token_present(content, token):
            return f'authored text already uses the target feature "{token}"'
    return None


class SourceRegistry:
    """Run-wide record of accepted authored texts, so no two jobs train on the same input."""

    def __init__(self, path=None):
        self.lock = Lock()
        self.owners = {}
        if path is not None and path.is_file():
            with closing(sqlite3.connect(path)) as reader:
                for job_id, parsed in reader.execute("SELECT job_id, parsed FROM stages WHERE stage LIKE 'source:%' AND parsed IS NOT NULL"):
                    value = json.loads(parsed)
                    if value.get("ok"):
                        self.owners.setdefault(self.key(value["content"]), job_id)

    @staticmethod
    def key(text):
        return digest(" ".join(text.casefold().split()))

    def claim(self, text, job_id):
        with self.lock:
            return self.owners.setdefault(self.key(text), job_id) == job_id


# Pools whose answer replies to the user. Translate and compose pools render a message,
# which can legitimately be a question (a tag question, a clarification request).
REPLY_KINDS = {"chat", "advise", "explain"}
QUESTION = re.compile(r"[?？]")


def clarify_only(text, source):
    """A reply that only asks a question back, when the user's own text asked none."""
    text = text.strip()
    if not text.endswith(("?", "？")) or (source and QUESTION.search(source)):
        return False
    statements = re.sub(r"[^.!?。！？\n]*[?？]", "", text)
    return len(statements.strip()) < 120


def singlish_part(job, content):
    if job["subtype"] == "side_by_side":
        match = re.search(r"(?is)^\s*(?:\*\*)?singlish\s*:(?:\*\*)?(.*)", content, re.MULTILINE)
        return match[1] if match else ""
    return content


def check_answer(job, answer, meta, source=None):
    """Task-format and instruction checks; returns whether the assigned feature was realised."""
    content = answer["content"]
    if job["subtype"] == "side_by_side":
        if not re.search(r"(?im)^\s*(?:\*\*)?formal english\s*:", content) or not re.search(
            r"(?im)^\s*(?:\*\*)?singlish\s*:", content
        ):
            raise ValueError("Missing Formal English or Singlish section.")
    if meta["kind"] in REPLY_KINDS and clarify_only(content, source):
        raise ValueError("Reply only asks a question back instead of answering.")
    feature = primary_feature(job)
    if feature is None or meta["feature_in"] == "none":
        return None
    if meta["feature_in"] == "input":
        return "pass" if feature.get("subgroup") == "particle_free" or required_token(feature) else "unverified"
    text = singlish_part(job, content)
    if feature.get("subgroup") == "particle_free":
        if PARTICLES.search(text):
            raise ValueError("Reply uses a particle but the feature requires particle-free Singlish.")
        return "pass"
    token = required_token(feature)
    if token is None:
        return "unverified"
    if not token_present(text, token):
        raise ValueError(f'Reply does not use the requested feature "{token}".')
    return "pass"


def author_stage(job, builder, author, checkpoint, registry):
    """Run the author call (with gated retries). Returns (status, record, reason)."""
    meta = builder.pool(job)
    reasons = []
    for attempt in range(AUTHOR_ATTEMPTS):
        system, user, chosen = builder.build_author(job, attempt)
        stage = f"source:{attempt}"
        signature = digest([system, user, author.model, PIPELINE_VERSION, author.reasoning_effort])
        cached = checkpoint.get(job["id"], stage, signature) if checkpoint else None
        if cached:
            _, parsed = cached
        else:
            raw = author.complete(system, user)
            if raw is None:
                return "cancelled", None, None
            try:
                value = author_output(raw, meta["input"])
                reason = gate_source(job, meta, value["content"], value["question"])
                if reason is None and registry is not None and not registry.claim(value["content"], job["id"]):
                    reason = "authored text duplicates another job's input"
            except (ValueError, TypeError, AttributeError) as exc:
                value, reason = {"content": None, "question": None}, str(exc)
            parsed = {"ok": reason is None, "reason": reason, **value}
            if checkpoint:
                checkpoint.put(job["id"], stage, signature, raw, parsed)
        if parsed["ok"]:
            return "ok", {
                "model": author.model, "reasoning_effort": author.reasoning_effort, "template": chosen["user"],
                "attempts": attempt + 1, "text": parsed["content"], "question": parsed["question"],
            }, None
        reasons.append(parsed["reason"])
    return "rejected", None, "Author gate: " + "; ".join(reasons)


def run_job(job, client, builder, prompt_version, checkpoint=None, author=None, registry=None):
    """Author call when the pool needs input, then one distillation call; only the latter is trained on."""
    raw = None
    try:
        meta = builder.pool(job)
        source = None
        if builder.needs_author(job):
            if author is None:
                raise FatalRequest("This job needs an author client.")
            status, source, reason = author_stage(job, builder, author, checkpoint, registry)
            if status != "ok":
                return status, None, None, reason
            system, user, templates = builder.build(job, source["text"], source["question"])
        else:
            system, user, templates = builder.build(job)
        # The format spec goes to Kimi only in the system prompt; the user message is sent as-is.
        system = system + "\n\n" + builder.answer_format(job)
        signature = digest([system, user, client.model, PIPELINE_VERSION, client.reasoning_effort])
        cached = checkpoint.get(job["id"], "answer", signature) if checkpoint else None
        if cached:
            raw, answer = cached
        else:
            raw = client.complete(system, user)
            if raw is None:
                return "cancelled", None, None, None
            try:
                answer = task_answer(raw, meta["kind"])
            except (ValueError, TypeError, AttributeError) as exc:
                if checkpoint:
                    checkpoint.put(job["id"], "answer", signature, raw, None)
                return "rejected", raw, None, str(exc)
            if checkpoint:
                checkpoint.put(job["id"], "answer", signature, raw, answer)
        # The saved user turn asks for the format, so the fine-tuned model learns why its
        # reasoning plans it; the assistant turn is the extracted answer text.
        messages = [{"role": "system", "content": system}, {"role": "user", "content": with_output_block(user)}, answer]
        validate_chat_example({"id": job["id"], "messages": messages})
        reject_brief_leaks(messages, job)
        realised = check_answer(job, answer, meta, source["text"] if source else job.get("source_text"))
        candidate = {
            **job,
            "messages": messages,
            "source": job.get("source", "synthetic"),
            "input_source": job.get("input_source", "teacher_authored" if source else "synthetic"),
            "target_source": "teacher_generated",
            "source_id": job.get("source_id"),
            "source_group_id": job.get("source_group_id"),
            "contrast_group_id": job.get("contrast_group_id"),
            "phenomena": [],
            "generator": client.model,
            "generation_prompt": prompt_version,
            "prompt_templates": templates,
            "reasoning_effort": client.reasoning_effort,
            "generation_stage": "distilled",
            "source_generation": source,
            "feature_realised": realised,
            "answer_format": ANSWER_FORMAT_VERSION,
        }
        return "ok", raw, candidate, None
    except FatalRequest as exc:
        client.stop.set()
        return "fatal", raw, None, str(exc)
    except RequestsExhausted as exc:
        return "exhausted", raw, None, str(exc)
    except (ValueError, TypeError, AttributeError) as exc:
        return "rejected", raw, None, str(exc)


def run_pending(connection, jobs, client, workers, work, progress=None):
    prior = dict(connection.execute("SELECT id, status FROM outcomes"))
    pending = iter(job for job in jobs if prior.get(job["id"]) not in {"ok", "rejected"})
    consecutive_exhausted = 0
    failure = None
    interrupted = False
    if progress is None:
        progress = Progress("generate", len(jobs), Counter(prior[job["id"]] for job in jobs if job["id"] in prior), [client])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        active = {}

        def submit_next():
            if not client.stop.is_set() and (job := next(pending, None)) is not None:
                active[executor.submit(work, job)] = job

        for _ in range(workers):
            submit_next()
        progress.active = len(active)
        progress.render(force=True)
        while active:
            try:
                done, _ = wait(active, timeout=1.0, return_when=FIRST_COMPLETED)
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
                    if status != "cancelled":
                        progress.record(prior.get(job["id"]), status)
                        prior[job["id"]] = status
                    if status == "fatal" or consecutive_exhausted >= 10:
                        failure = reason
                        client.stop.set()
                    submit_next()
                progress.active = len(active)
                progress.render()
            except KeyboardInterrupt:
                if not interrupted:
                    progress.note(f"Interrupted: waiting for {len(active)} in-flight request(s) to stop; completed jobs are checkpointed.")
                client.stop.set()
                interrupted = True
    progress.active = 0
    progress.close()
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


def stage_kind(stage):
    return "author" if stage.startswith("source") else "distillation"


def export_results(run_dir, jobs, outcomes, client, coverage, mode, templates_for, pricing=None, author=None, builder=None,
                   shard_size=SHARD_SIZE):
    ok = [job for job in jobs if outcomes.get(job["id"], (None,))[0] == "ok"]
    clients = [client] + ([author] if author is not None else [])

    counts = {}
    for key in ("mix", "task", "subtype", "domain", "register", "length", "language"):
        planned = Counter(job[key] for job in jobs if key in job)
        valid = Counter(job[key] for job in jobs if key in job and outcomes.get(job["id"], (None,))[0] == "ok")
        counts[key] = {name: {"planned": count, "valid": valid[name]} for name, count in planned.items()}

    planned_features = Counter()
    features = Counter()
    functions = Counter()
    domains = {}
    usage = {"author": Counter(), "distillation": Counter()}
    calls = Counter()
    templates = {}
    usage_records = []
    pools = {}
    for job in jobs:
        result = outcomes.get(job["id"])
        chosen = templates_for(job)
        pool = templates.setdefault(f"{job['mix']}/{job['subtype']}", {"system": Counter(), "user": Counter()})
        pool["system"][chosen["system"]] += 1
        pool["user"][chosen["user"]] += 1
        stats = pools.setdefault(f"{job['mix']}/{job['task']}/{job['subtype']}", {
            "planned": 0, "status": Counter(), "reasons": Counter(), "feature_realised": Counter(),
            "author_attempts": Counter(), "short_reasoning": 0,
        })
        stats["planned"] += 1
        if result:
            stats["status"][result[0]] += 1
            if result[2]:
                stats["reasons"][result[2].split(":")[0] if result[2].startswith("Author gate") else result[2]] += 1
            if result[0] == "ok" and result[1]:
                candidate = json.loads(result[1])
                stats["feature_realised"][str(candidate.get("feature_realised"))] += 1
                if candidate.get("source_generation"):
                    stats["author_attempts"][candidate["source_generation"]["attempts"]] += 1
                trace = candidate["messages"][-1].get("reasoning_content") or ""
                stats["short_reasoning"] += len(trace.split()) < 30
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
            kind = stage_kind(stage)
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

    shards = write_shards(run_dir / "candidates", (outcomes[job["id"]][1] + "\n" for job in ok), shard_size)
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
    invocation = {key: sum(getattr(item, key) for item in clients) for key in ("attempts", "retries", "rate_limits")}
    attempts = prior_calls.get("cumulative_attempts", 0) + invocation["attempts"]
    retries = prior_calls.get("cumulative_retries", 0) + invocation["retries"]
    summary = usage_cost_summary(usage_records, pricing)
    unknown_attempts = max(0, attempts - sum(calls.values()))
    if unknown_attempts:
        summary["cost_complete"] = False
    planned_author = sum(builder.needs_author(job) for job in jobs) if builder else 0
    report = {
        "run_id": run_dir.parent.name,
        "mode": mode, "planned": len(jobs), "exported": len(ok),
        "shards": {"shard_size": shard_size, "count": len(shards["shards"]), "records": shards["records"]},
        "attempts_this_invocation": invocation["attempts"], "retries_this_invocation": invocation["retries"],
        "rate_limits_this_invocation": invocation["rate_limits"], "status": dict(status), "coverage": counts,
        "feature_targets": feature_targets,
        "requested_functions_in_valid_candidates": dict(functions),
        "requested_feature_domains_in_valid_candidates": {key: sorted(items) for key, items in domains.items()},
        "reasons": dict(Counter(reason for _, _, reason in outcomes.values() if reason)),
        "usage": {kind: dict(tokens) for kind, tokens in usage.items() if tokens},
        "completed_provider_calls": {kind: count for kind, count in calls.items() if count},
        "usage_totals": summary,
        "provider_calls": {
            "planned": len(jobs) + planned_author,
            "recorded_responses": sum(calls.values()), "cumulative_attempts": attempts,
            "cumulative_retries": retries,
            "cumulative_rate_limits": prior_calls.get("cumulative_rate_limits", 0) + invocation["rate_limits"],
            "attempts_without_recorded_usage": unknown_attempts + summary["records_with_incomplete_usage"],
            "unknown_failed_billed_attempts": unknown_attempts,
            "accounting_limit": "Attempt counters cover invocations that exported a report; a process killed before export can leave additional uncounted attempts. Author retries after a failed gate add calls beyond the plan.",
        },
        "planned_calls": {"distillation": len(jobs)} | ({"author": planned_author} if planned_author else {}),
        "planned_template_usage": {key: {field: dict(sorted(counts.items())) for field, counts in pool.items()} for key, pool in sorted(templates.items())},
        "pools": {key: {name: dict(value) if isinstance(value, Counter) else value for name, value in stats.items()} for key, stats in sorted(pools.items())},
        "actual_feature_coverage": "pending post-filter verification",
        "authentic_grounded_jobs": sum(job.get("source") == "authentic_grounded" for job in jobs),
        "generator_reasoning_effort": client.reasoning_effort,
        "models": {"distill": {"model": getattr(client, "model", None), "reasoning_effort": client.reasoning_effort}}
        | ({"author": {"model": author.model, "reasoning_effort": author.reasoning_effort}} if author is not None else {}),
    }
    write_json(run_dir / "report.json", report)
    print(
        f"{run_dir}: {len(ok)}/{len(jobs)} candidates exported, "
        f"{invocation['attempts']} API attempts this invocation.",
        flush=True,
    )
    return status


def read_outcomes(connection):
    return {job_id: (status, candidate, reason) for job_id, status, candidate, reason in connection.execute(
        "SELECT id, status, candidate, reason FROM outcomes"
    )}


def run_generation(args, config, coverage, mode, jobs, client, builder, author=None):
    if client.reasoning_effort != "medium":
        raise ValueError("Kimi distillation requires medium reasoning effort.")
    if not args.run_id or not RUN_ID.fullmatch(args.run_id):
        raise ValueError("Provide --run-id using 1–80 letters, numbers, dots, underscores, or dashes.")
    jobs = [job | {"id": f"{args.run_id}-{job['id']}"} for job in jobs]
    if any(builder.needs_author(job) for job in jobs):
        if author is None:
            raise ValueError("These jobs need an author client for their input text.")
        if author.reasoning_effort != "low":
            raise ValueError("Author calls require low reasoning effort.")
    run_dir = PROJECT_ROOT / config["output_root"] / args.run_id / "kimi"
    run_dir.mkdir(parents=True, exist_ok=True)
    generation_code = Path(__file__).read_text(encoding="utf-8")
    prompt_version = f"distill@{builder.version}"
    # The authored text is not known yet; the plan pins each job's first author prompt
    # (or its full prompt when there is no author call) and its template choices.
    plan = {
        job["id"]: [builder.build_author(job) if builder.needs_author(job) else builder.build(job), builder.templates(job)]
        for job in jobs
    }
    author_spec = {"model": author.model, "reasoning_effort": author.reasoning_effort} if author is not None else None
    quality_signature = digest([client.model, author_spec, builder.version, coverage, config["max_tokens"], client.reasoning_effort])
    manifest = {
        "mode": mode, "model": client.model, "prompt": prompt_version,
        "endpoint_sha256": digest(client.endpoint),
        "generator_reasoning_effort": client.reasoning_effort,
        "author": author_spec,
        "quality_signature": digest([quality_signature, generation_code]),
        "pipeline_version": PIPELINE_VERSION,
        "planned_calls": {"distillation": len(jobs), "author": sum(builder.needs_author(job) for job in jobs)},
        "plan_sha256": digest([jobs, plan, config["seed"]]),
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
            registry = SourceRegistry(run_dir / "checkpoint.sqlite3")

            def work(job):
                return run_job(job, client, builder, prompt_version, checkpoint, author, registry)

            def export(outcomes):
                return export_results(
                    run_dir, jobs, outcomes, client, coverage, mode, builder.templates, config.get("pricing"), author, builder,
                    config.get("shard_size", SHARD_SIZE),
                )

            prior = dict(connection.execute("SELECT id, status FROM outcomes"))
            progress = Progress(
                args.run_id, len(jobs), Counter(prior[job["id"]] for job in jobs if job["id"] in prior),
                [client, author], run_dir / "progress.json",
            )
            failure = run_pending(connection, jobs, client, config["workers"], work, progress)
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


MODEL_EFFORTS = {"author": "low", "distill": "medium"}


def check_model_roles(config):
    models = config.get("models")
    if not isinstance(models, dict) or set(models) != set(MODEL_EFFORTS):
        raise ValueError("Configure models.author and models.distill.")
    for role, effort in MODEL_EFFORTS.items():
        spec = role_spec(config, role)
        if spec.get("reasoning_effort") != effort:
            raise ValueError(f"{role.capitalize()} calls require {effort} reasoning effort.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", choices=("pilot", "main"), default="pilot")
    parser.add_argument("--run-id")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--spike", action="store_true")
    args = parser.parse_args(argv)
    client = author = None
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
        shard_size = config.get("shard_size", SHARD_SIZE)
        if type(shard_size) is not int or shard_size < 1:
            raise ValueError("Expected a positive integer for shard_size.")
        check_model_roles(config)
        tpm = config.get("tokens_per_minute")
        if tpm is not None and (type(tpm) is not int or tpm <= config["max_tokens"]):
            raise ValueError("tokens_per_minute must be greater than max_tokens.")
        coverage = yaml.safe_load((PROJECT_ROOT / config["coverage"]).read_text(encoding="utf-8"))
        style_guide = (PROJECT_ROOT / config["style_guide"]).read_text(encoding="utf-8")
        builder = PromptBuilder(PROJECT_ROOT / config["prompt_pools"], style_guide, config["seed"])
        mode = "spike" if args.spike else args.profile
        jobs = build_jobs(coverage, mode, config["seed"])
        validate_planned_coverage(jobs, coverage)
        if args.check:
            # Structural/source-rights validation only; --check never calls providers.
            jobs = apply_source_jobs(jobs, config, lambda text: True)
            authored = 0
            for job in jobs:
                if builder.needs_author(job):
                    builder.build_author(job)
                    authored += 1
                builder.build_stub(job)
            print(
                f"Generate training examples — validated {config['experiment']}, {len(jobs)} jobs "
                f"({authored} author calls + {len(jobs)} distillation calls planned)"
            )
            return 0
        jobs = apply_source_jobs(jobs, config, source_screen(config) if config.get("authentic_inputs") or config.get("wikipedia_inputs") else None)
        limiter = gateway_limiter(config)
        client = ChatClient(config, "distill", limiter=limiter)
        author = ChatClient(config, "author", limiter=limiter)
        return run_generation(args, config, coverage, mode, jobs, client, builder, author)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error, yaml.YAMLError, TemplateError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        for item in (client, author):
            if item:
                item.close()
