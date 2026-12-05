"""Benchmark API models on SEAT English->Singlish (chrF++) and Global-MMLU zh/ms (accuracy).

The single source of truth is the published external eval set (``data/benchmarks/external_eval``,
built by ``make eval-ext-set``): samples, frozen prompt text and per-dataset reasoning effort come
from it and are verified against its manifest, so API results line up row for row with the
offline vLLM checkpoint evals. Stages: ``prepare`` verifies that set (no downloads), ``infer``
(or ``pilot``) fans every prompt out to every configured model and appends one JSONL row per
call, ``judge`` grades a run's SEAT en2sg candidates with an LLM judge (OpenAI Responses API)
into ``<run>/judge/<judge_id>/``, and ``score`` and ``report`` read only run artifacts and never
call a model. Run with
``python -m singlish.eval.multilingual_bench <command> --config configs/eval/multilingual_bench.yaml``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml
from jinja2 import Environment, StrictUndefined

from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT, load_experiment

SCORING_VERSION = "external-eval-v2-repeated-letter"
COST_POLICY = "usage-v2-ordinary-input-unspecified-writes"

DEFAULT_CONFIG = PROJECT_ROOT / "configs/eval/multilingual_bench.yaml"
TERMINAL_STATUSES = {"ok", "empty", "truncated"}
MODEL_FIELDS = ("model_id", "base_url", "api_key_env", "input_cost", "output_cost")
# kimi_gateway resolves its endpoint, key and model ID from .env exactly as the SFT generator does.
BACKEND_FIELDS = {"openai": MODEL_FIELDS, "kimi_gateway": ("input_cost", "output_cost")}
SPEC_FIELDS = (*MODEL_FIELDS, "reasoning_effort", "extra_body", "max_concurrency", "backend", "requests_per_minute")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_hash(value, length: int = 16) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    base_url: str
    api_key_env: str
    input_cost: float
    output_cost: float
    reasoning_effort: str | None = None
    extra_body: dict = field(default_factory=dict)
    max_concurrency: int | None = None
    backend: str = "openai"
    requests_per_minute: int | None = None

    def effective_generation(self, generation: dict) -> dict:
        """The sampling parameters actually sent. The gateway client sends no temperature."""
        if self.backend == "kimi_gateway":
            return {
                "temperature": None,
                "max_tokens": generation["max_tokens"],
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
            }
        return dict(generation)

    def cost(self, prompt_tokens: int | None, completion_tokens: int | None) -> float:
        return ((prompt_tokens or 0) * self.input_cost + (completion_tokens or 0) * self.output_cost) / 1e6


def load_config(path: Path) -> dict:
    cfg = load_experiment(path)
    models = cfg.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("Expected a non-empty models mapping.")
    for key, spec in models.items():
        backend = spec.get("backend", "openai")
        if backend not in BACKEND_FIELDS:
            raise ValueError(f"Model {key} has unknown backend {backend!r}; use one of {sorted(BACKEND_FIELDS)}.")
        if backend == "kimi_gateway" and spec.get("model_id"):
            raise ValueError(f"Model {key}: set the gateway model ID in .env (KIMI_MODEL), not in the config.")
        missing = [name for name in BACKEND_FIELDS[backend] if spec.get(name) in (None, "")]
        if missing:
            raise ValueError(f"Model {key} is missing {', '.join(missing)}.")
    for legacy in ("tasks", "prompts", "data_root"):
        if legacy in cfg:
            raise ValueError(f"{legacy!r} is no longer read: data and prompts come from eval_set (external_eval).")
    if not (cfg.get("eval_set") or {}).get("config"):
        raise ValueError("Expected eval_set.config pointing at the external_eval config.")
    validate_judge_config(cfg)
    return cfg


def model_specs(cfg: dict, reasoning_override: str | None = None) -> dict[str, ModelSpec]:
    specs = {}
    for key, raw in cfg["models"].items():
        backend = raw.get("backend", "openai")
        if backend == "kimi_gateway" and not raw.get("model_id"):
            # Resolved configs from earlier runs already carry the model ID; fresh ones read .env.
            raw = {**raw, **gateway_identity()}
        spec = ModelSpec(
            key=key,
            backend=backend,
            requests_per_minute=raw.get("requests_per_minute"),
            model_id=raw["model_id"],
            base_url=raw["base_url"],
            api_key_env=raw["api_key_env"],
            input_cost=float(raw["input_cost"]),
            output_cost=float(raw["output_cost"]),
            reasoning_effort=raw.get("reasoning_effort"),
            extra_body=dict(raw.get("extra_body") or {}),
            max_concurrency=raw.get("max_concurrency"),
        )
        if reasoning_override is not None:
            spec = replace(spec, reasoning_effort=reasoning_override)
        specs[key] = spec
    return specs


def gateway_identity() -> dict:
    """Endpoint, key variable and model ID chosen the same way as singlish.data.kimi.ChatClient."""
    from singlish.data.kimi import role_model

    if os.environ.get("AI_PLATFORM_BASE_URL") or os.environ.get("AI_PLATFORM_API_KEY"):
        url_env, key_env = "AI_PLATFORM_BASE_URL", "AI_PLATFORM_API_KEY"
    else:
        url_env, key_env = "KIMI_BASE_URL", "KIMI_API_KEY"
    base_url = os.environ.get(url_env, "").strip()
    if not base_url:
        raise ValueError(f"Set {url_env} and {key_env} in .env for the kimi_gateway backend.")
    return {"model_id": role_model("distill"), "base_url": base_url.rstrip("/"), "api_key_env": key_env}


def effort_for(spec: ModelSpec, dataset_effort: str | None) -> str | None:
    """Reasoning effort actually sent: --reasoning-effort, else the model's own setting, else the
    eval set's per-dataset effort. ``default`` means send none and use the provider default."""
    chosen = spec.reasoning_effort if spec.reasoning_effort is not None else dataset_effort
    return None if chosen in (None, "default") else chosen


# --------------------------------------------------------------------------- data


@dataclass
class Sample:
    task: str
    variant: str
    sample_id: str
    order: int
    prompt: str  # verbatim from the eval set's prompts.jsonl
    reference: str
    meta: dict
    effort: str | None = None  # the eval set's reasoning effort for this dataset


def hf_fetch(dataset_id: str, filename: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=dataset_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            token=os.environ.get("HF_TOKEN") or None,
        )
    )


def read_table(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        return list(read_jsonl(path))
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    raise ValueError(f"Unsupported data file {path}")


def encode_jsonl(rows: Iterable[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def write_frozen(path: Path, payload: bytes) -> str:
    """Write once; an existing file must be byte-identical so frozen eval data never drifts."""
    digest = sha256_bytes(payload)
    if path.exists():
        if sha256_file(path) != digest:
            raise RuntimeError(
                f"{path} already exists with different content. Frozen evaluation data is immutable; "
                "pin a new dataset revision or change the selection parameters instead."
            )
        return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return digest


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify_files(base: Path, files: dict) -> None:
    for entry in files.values():
        path = base / entry["path"]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run prepare.")
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"{path} does not match its recorded checksum.")


MMLU_FIELDS = ("question", "option_a", "option_b", "option_c", "option_d", "answer")
MMLU_META = ("subject", "subject_category", "cultural_sensitivity_label", "is_annotated")
# external_eval dataset name -> (task, variant) used throughout this module.
EVAL_SET_VARIANTS = {"seat_en2sg": ("seat", "en2sg"), "gmmlu_zh": ("global_mmlu", "zh"), "gmmlu_ms": ("global_mmlu", "ms")}
TASK_NAMES = ("seat", "global_mmlu")


class ExternalEvalSet:
    """The published, immutable eval set under data/benchmarks/external_eval (built by
    ``make eval-ext-set``) is the single source of truth: samples, prompt text and reasoning
    effort all come from it, verified against its manifest and the external_eval config."""

    def __init__(self, cfg: dict):
        from singlish.data import eval_prepare as ep  # imported lazily: eval_prepare imports this module

        spec = cfg.get("eval_set") or {}
        if not spec.get("config"):
            raise ValueError("Expected eval_set.config (the external_eval config, e.g. configs/eval/external_eval_v1.yaml).")
        self.ep = ep
        self.config_path = PROJECT_ROOT / spec["config"]
        self.config = ep.select_eval_split(ep.load_eval_config(self.config_path), spec.get("split"))
        self.data_root = PROJECT_ROOT / spec.get("data_root", "data")
        self.directory = ep.eval_set_dir(self.config, self.data_root)
        self.seed = int(self.config["seed"])
        datasets = self.config["datasets"]
        self.efforts = {"seat": datasets["seat"]["reasoning_effort"], "global_mmlu": datasets["global_mmlu"]["reasoning_effort"]}

    def verify(self) -> dict:
        try:
            return self.ep.verify_eval_set(self.directory, self.ep.data_identity(self.config))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{exc} Build it once with `make eval-ext-set`.") from exc

    def describe(self, manifest: dict) -> dict:
        return {
            "path": str(self.directory.relative_to(PROJECT_ROOT)) if self.directory.is_relative_to(PROJECT_ROOT) else str(self.directory),
            "config": str(self.config_path.relative_to(PROJECT_ROOT)) if self.config_path.is_relative_to(PROJECT_ROOT) else str(self.config_path),
            **({"eval_split": self.config["eval_split"]} if "eval_split" in self.config else {}),
            "release": self.config["release"],
            "manifest_sha256": sha256_file(self.directory / "manifest.json"),
            "counts": manifest["counts"],
            "reasoning_effort": self.efforts,
            "files": manifest["files"],
        }

    def load(self, manifest: dict) -> dict[tuple[str, str], list[Sample]]:
        rows_by_name = self.ep.load_eval_set(self.directory, manifest)
        unknown = sorted(set(rows_by_name) - set(EVAL_SET_VARIANTS))
        if unknown:
            raise ValueError(f"Eval set has datasets this benchmark does not map: {unknown}.")
        mmlu_ids = {tuple(sorted(r["sample_id"] for r in rows)) for name, rows in rows_by_name.items() if name.startswith("gmmlu_")}
        if len(mmlu_ids) > 1:
            raise ValueError("Global-MMLU languages in the eval set do not share the same question IDs.")
        # Seeded run order: --limit and the pilot take a random prefix; zh and ms share it.
        orders = {}
        for name, rows in rows_by_name.items():
            task = EVAL_SET_VARIANTS[name][0]
            if task not in orders:
                ids = sorted(r["sample_id"] for r in rows)
                random.Random(f"{self.seed}:{task}").shuffle(ids)
                orders[task] = {sid: position for position, sid in enumerate(ids)}
        out = {}
        for name, rows in rows_by_name.items():
            task, variant = EVAL_SET_VARIANTS[name]
            samples = []
            for row in rows:
                if task == "seat":
                    flags = ["ref_equals_src"] if row["source_text"].casefold() == row["reference"].casefold() else []
                    meta = {"source_language": "English", "target_language": "Singlish", "source_text": row["source_text"],
                            "row_index": row["row_index"], "length_bin": row["length_bin"], "flags": flags}
                else:
                    meta = {"language": row["language"], "question": row["question"],
                            **{field: row.get(field) for field in MMLU_META}}
                samples.append(Sample(task, variant, row["sample_id"], orders[task][row["sample_id"]], row["prompt"],
                                      row["reference"], meta, self.efforts[task]))
            out[(task, variant)] = sorted(samples, key=lambda s: s.order)
        return out


class SftHoldoutSet(ExternalEvalSet):
    def __init__(self, cfg):
        from singlish.data import eval_prepare as ep, sft_holdout

        spec = cfg["eval_set"]
        if spec.get("split", "test") != "test":
            raise ValueError("SFT holdout only provides the test split.")
        self.ep = ep
        self.config_path = PROJECT_ROOT / spec["config"]
        self.config = sft_holdout.load_config(self.config_path)
        self.directory = PROJECT_ROOT / self.config["eval_set_root"]
        self.seed = self.config["seed"]
        self.efforts = {"seat": "none"}

    def verify(self):
        from singlish.data import sft_holdout

        return sft_holdout.verify(self.directory, self.config, PROJECT_ROOT)

    def describe(self, manifest):
        return {**super().describe(manifest), "kind": "sft_holdout", "label": manifest["label"], "eval_split": "test"}


def benchmark_set(cfg):
    kind = cfg["eval_set"].get("kind", "external_eval")
    if kind == "external_eval":
        return ExternalEvalSet(cfg)
    if kind == "sft_holdout":
        return SftHoldoutSet(cfg)
    raise ValueError(f"Unknown eval_set.kind: {kind}")


# --------------------------------------------------------------------------- inference

RETRYABLE_STATUS = {408, 409, 429}
RETRYABLE_NAMES = {"APITimeoutError", "APIConnectionError", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError"}


def error_info(exc: BaseException) -> tuple[int | None, bool, float | None]:
    status = getattr(exc, "status_code", None)
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    retry_after = None
    try:
        value = headers.get("retry-after")
        retry_after = float(value) if value is not None else None
    except (TypeError, ValueError):
        retry_after = None
    if isinstance(status, int):
        retryable = status in RETRYABLE_STATUS or status >= 500
    else:
        status = None
        retryable = isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in RETRYABLE_NAMES
    return status, retryable, retry_after


def backoff_delay(attempt: int, base: float, cap: float, retry_after: float | None, rng: random.Random) -> float:
    delay = rng.uniform(0, min(cap, base * 2 ** (attempt - 1)))
    if retry_after is not None:
        delay = max(delay, min(retry_after, cap * 2))
    return delay


def parse_response(response, headers, spec: ModelSpec) -> dict:
    choice = response.choices[0] if getattr(response, "choices", None) else None
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) or ""
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    finish = getattr(choice, "finish_reason", None)
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    details = getattr(usage, "completion_tokens_details", None)
    reported = getattr(usage, "cost", None)
    estimated = spec.cost(prompt_tokens, completion_tokens)
    if not content.strip():
        status = "truncated" if finish == "length" else "empty"
    else:
        status = "truncated" if finish == "length" else "ok"
    return {
        "status": status,
        "content": content,
        "reasoning": reasoning if isinstance(reasoning, str) else None,
        "finish_reason": finish,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        "cost_reported": float(reported) if isinstance(reported, (int, float)) else None,
        "cost_estimated": estimated,
        "cost_usd": float(reported) if isinstance(reported, (int, float)) else estimated,
        "response_model": getattr(response, "model", None),
        "provider": (headers or {}).get("x-inference-provider"),
    }


class Budget:
    """Reserve worst-case cost before each dispatch so concurrent calls cannot overshoot the caps."""

    def __init__(self, total_usd: float, per_model_usd: dict | None = None, spent: dict | None = None):
        self.total = float(total_usd)
        self.per_model = {k: float(v) for k, v in (per_model_usd or {}).items()}
        self.spent = defaultdict(float, spent or {})
        self.reserved = defaultdict(float)
        self.exhausted: set[str] = set()

    def reserve(self, model: str, amount: float) -> bool:
        if model in self.exhausted:
            return False
        committed = sum(self.spent.values()) + sum(self.reserved.values())
        cap = self.per_model.get(model)
        if committed + amount > self.total or (
            cap is not None and self.spent[model] + self.reserved[model] + amount > cap
        ):
            self.exhausted.add(model)
            return False
        self.reserved[model] += amount
        return True

    def settle(self, model: str, reserved: float, actual: float) -> None:
        self.reserved[model] -= reserved
        self.spent[model] += actual


def reservation(spec: ModelSpec, prompt: str, max_tokens: int) -> float:
    # A character is an upper bound on tokens for these scripts; 64 covers chat-template overhead.
    return spec.cost(len(prompt) + 64, max_tokens)


def config_hash(spec: ModelSpec, generation: dict, effort: str | None, prompts_sha: str, eval_set_identity: str) -> str:
    return canonical_hash(
        {
            "backend": spec.backend,
            "model_id": spec.model_id,
            "base_url": spec.base_url,
            "reasoning_effort": effort,
            "extra_body": spec.extra_body,
            "generation": spec.effective_generation(generation),
            "prompts": prompts_sha,
            "eval_set": eval_set_identity,
        }
    )


@dataclass
class Job:
    sample: Sample
    spec: ModelSpec
    prompt: str
    config_hash: str
    effort: str | None = None

    @property
    def key(self) -> tuple:
        return (self.sample.task, self.sample.variant, self.sample.sample_id, self.spec.key, self.config_hash)


def row_key(row: dict) -> tuple:
    return (row["task"], row["variant"], row["sample_id"], row["model_key"], row["config_hash"])


class JsonlWriter:
    """Append-only writer. The event loop is single-threaded and each write is synchronous,
    so rows from concurrent calls never interleave."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a", encoding="utf-8")

    def write(self, row: dict) -> None:
        self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()


class Engine:
    def __init__(
        self,
        cfg: dict,
        clients: dict,
        writer: JsonlWriter,
        budget: Budget,
        run_id: str,
        *,
        sleep: Callable = asyncio.sleep,
        rng: random.Random | None = None,
        clock: Callable = time.perf_counter,
    ):
        self.cfg = cfg
        self.generation = dict(cfg["generation"])
        self.retry = cfg.get("retry", {})
        self.clients = clients
        self.writer = writer
        self.budget = budget
        self.run_id = run_id
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.clock = clock
        self.semaphore = asyncio.Semaphore(int(cfg.get("concurrency", 10)))
        self.model_semaphores: dict[str, asyncio.Semaphore] = {}
        self.counts = Counter()
        self.done = 0
        self.total = 0

    def _model_semaphore(self, spec: ModelSpec) -> asyncio.Semaphore | None:
        if not spec.max_concurrency:
            return None
        if spec.key not in self.model_semaphores:
            self.model_semaphores[spec.key] = asyncio.Semaphore(int(spec.max_concurrency))
        return self.model_semaphores[spec.key]

    async def run(self, jobs: list[Job]) -> Counter:
        self.total = len(jobs)
        await asyncio.gather(*(self._job(job) for job in jobs))
        return self.counts

    async def _job(self, job: Job) -> None:
        model_semaphore = self._model_semaphore(job.spec)
        async with self.semaphore:
            if model_semaphore is None:
                await self._dispatch(job)
            else:
                async with model_semaphore:
                    await self._dispatch(job)

    async def _dispatch(self, job: Job) -> None:
        reserved = reservation(job.spec, job.prompt, self.generation["max_tokens"])
        if not self.budget.reserve(job.spec.key, reserved):
            self.counts[(job.spec.key, "budget_skipped")] += 1
            return
        row = await self.call(job)
        self.budget.settle(job.spec.key, reserved, row.get("cost_usd") or 0.0)
        self.writer.write(row)
        self.counts[(job.spec.key, row["status"])] += 1
        self.done += 1
        every = int(self.cfg.get("progress_every", 50))
        if every and self.done % every == 0:
            spend = " ".join(f"{k} ${v:.4f}" for k, v in sorted(self.budget.spent.items()))
            errors = sum(n for (_, status), n in self.counts.items() if status == "error")
            log(f"{self.done}/{self.total} calls | {spend} | errors {errors}")

    async def call(self, job: Job) -> dict:
        spec, sample = job.spec, job.sample
        max_attempts = int(self.retry.get("max_attempts", 6))
        base = float(self.retry.get("base_delay_s", 2))
        cap = float(self.retry.get("max_delay_s", 60))
        generation = spec.effective_generation(self.generation)
        request = {
            "model": spec.model_id,
            "messages": [{"role": "user", "content": job.prompt}],
            **{name: value for name, value in generation.items() if value is not None},
        }
        if job.effort:
            request["reasoning_effort"] = job.effort
        if spec.extra_body:
            request["extra_body"] = spec.extra_body
        started_at, started = utc_now(), self.clock()
        result: dict = {}
        attempt = 0
        for attempt in range(1, max_attempts + 1):
            attempt_start = self.clock()
            try:
                raw = await self.clients[spec.key].chat.completions.with_raw_response.create(**request)
                result = parse_response(raw.parse(), raw.headers, spec)
                result["latency_s"] = round(self.clock() - attempt_start, 3)
                break
            except Exception as exc:  # noqa: BLE001 - every failure is recorded or retried
                status, retryable, retry_after = error_info(exc)
                result = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                    "error_status": status,
                    "cost_usd": 0.0,
                }
                if not retryable or attempt == max_attempts:
                    break
                await self.sleep(backoff_delay(attempt, base, cap, retry_after, self.rng))
        return {
            "run_id": self.run_id,
            "task": sample.task,
            "variant": sample.variant,
            "sample_id": sample.sample_id,
            "order": sample.order,
            "model_key": spec.key,
            "model_id": spec.model_id,
            "base_url": spec.base_url,
            "config_hash": job.config_hash,
            "backend": spec.backend,
            "generation": {**generation, "reasoning_effort": job.effort, "extra_body": spec.extra_body},
            "prompt": job.prompt,
            "reference": sample.reference,
            "content": None,
            "reasoning": None,
            "error": None,
            **result,
            "attempts": attempt,
            "elapsed_s": round(self.clock() - started, 3),
            "started_at": started_at,
            "finished_at": utc_now(),
        }


def latest_rows(path: Path) -> dict[tuple, dict]:
    rows = {}
    if path.exists():
        for row in read_jsonl(path):
            rows[row_key(row)] = row
    return rows


def needs_call(row: dict | None, retry_failed: bool) -> bool:
    if row is None or row["status"] == "error":
        return True
    return retry_failed and row["status"] != "ok"


# --------------------------------------------------------------------------- run orchestration


@dataclass
class RunContext:
    cfg: dict
    run_id: str
    run_dir: Path
    specs: dict[str, ModelSpec]
    tasks: list[str]
    samples: dict[tuple[str, str], list[Sample]]
    data_manifests: dict
    hashes: dict[tuple[str, str, str], str]
    fingerprint: str
    efforts: dict[tuple[str, str, str], str | None] = field(default_factory=dict)


def selected_task_names(task_names=None) -> list[str]:
    chosen = list(task_names or TASK_NAMES)
    unknown = sorted(set(chosen) - set(TASK_NAMES))
    if unknown:
        raise ValueError(f"Unknown tasks {unknown}; available: {list(TASK_NAMES)}.")
    return chosen


def build_context(cfg: dict, run_id: str, task_names=None, reasoning_override=None) -> RunContext:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("run-id may contain letters, digits, dot, underscore and dash only.")
    specs = model_specs(cfg, reasoning_override)
    tasks = selected_task_names(task_names)
    eval_set = benchmark_set(cfg)
    set_manifest = eval_set.verify()
    identity = canonical_hash(set_manifest["identity"])
    samples, hashes, efforts = {}, {}, {}
    for (task, variant), items in eval_set.load(set_manifest).items():
        if task not in tasks:
            continue
        samples[(task, variant)] = items
        name = next(n for n, tv in EVAL_SET_VARIANTS.items() if tv == (task, variant))
        prompts_sha = {part: set_manifest["files"][f"{name}:{part}"]["sha256"] for part in ("samples", "prompts")}
        for spec in specs.values():
            effort = effort_for(spec, eval_set.efforts[task])
            efforts[(task, variant, spec.key)] = effort
            hashes[(task, variant, spec.key)] = config_hash(spec, cfg["generation"], effort, prompts_sha, identity)
    if not samples:
        raise ValueError(f"The eval set has no datasets for tasks {tasks}.")
    fingerprint = canonical_hash(
        {
            "models": {key: asdict(spec) for key, spec in specs.items()},
            "hashes": sorted([list(k) + [v] for k, v in hashes.items()]),
        }
    )
    run_dir = PROJECT_ROOT / cfg["output_root"] / run_id
    manifests = {"external_eval": eval_set.describe(set_manifest)}
    return RunContext(cfg, run_id, run_dir, specs, tasks, samples, manifests, hashes, fingerprint, efforts)


def init_run_dir(ctx: RunContext, config_path: Path) -> dict:
    manifest_path = ctx.run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["fingerprint"] != ctx.fingerprint:
            raise RuntimeError(
                f"Run {ctx.run_id} was created with a different configuration (models, generation, prompts, "
                "or data). Use a fresh --run-id."
            )
        for name, data in ctx.data_manifests.items():
            manifest.setdefault("data", {})[name] = data
        return manifest
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    resolved = dict(ctx.cfg)
    resolved["models"] = {key: asdict(spec) for key, spec in ctx.specs.items()}
    (ctx.run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    manifest = {
        "run_id": ctx.run_id,
        "created_at": utc_now(),
        "config_path": str(config_path),
        "fingerprint": ctx.fingerprint,
        "models": list(ctx.specs),
        "config_hashes": {"/".join(k): v for k, v in sorted(ctx.hashes.items())},
        "reasoning_effort": {"/".join(k): v for k, v in sorted(ctx.efforts.items())},
        "tasks": ctx.tasks,
        "data": ctx.data_manifests,
        "seed": ctx.cfg["seed"],
        "invocations": [],
    }
    write_json(manifest_path, manifest)
    return manifest


def package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": sys.version.split()[0]}
    for name in ("openai", "sacrebleu", "huggingface-hub", "pyarrow", "pandas", "seaborn"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def plan_jobs(ctx: RunContext, variants=None, limit=None, models=None) -> list[Job]:
    chosen_models = models or list(ctx.specs)
    unknown = sorted(set(chosen_models) - set(ctx.specs))
    if unknown:
        raise ValueError(f"Unknown models {unknown}; configured: {sorted(ctx.specs)}.")
    known_variants = {variant for _, variant in ctx.samples}
    if variants and sorted(set(variants) - known_variants):
        raise ValueError(f"Unknown variants {sorted(set(variants) - known_variants)}; available: {sorted(known_variants)}.")
    jobs = []
    for (task, variant), samples in ctx.samples.items():
        if variants and variant not in variants:
            continue
        for sample in samples[:limit] if limit else samples:
            for key in chosen_models:
                jobs.append(Job(sample, ctx.specs[key], sample.prompt, ctx.hashes[(task, variant, key)],
                                ctx.efforts[(task, variant, key)]))
    return jobs


def to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


class GatewayStopped(Exception):
    """The wrapped gateway client was stopped before it returned a response."""


class GatewayClient:
    """Run the SFT generator's Kimi client (singlish.data.kimi.ChatClient) behind the engine's
    async OpenAI-style interface. That client owns its retries (4 attempts), rate limit and
    payload; the engine treats its failures as final so retries are never doubled. It fixes
    reasoning effort at construction, so there is one client per effort the run sends (no effort
    means the client's own default, medium). The clients share the configured request rate."""

    GATEWAY_DEFAULT_EFFORT = "medium"

    def __init__(self, spec: ModelSpec, max_tokens: int, efforts: Iterable[str | None] = (None,), factory=None):
        if factory is None:
            from singlish.data.kimi import ChatClient

            def factory(effort: str, rpm: int):
                return ChatClient(
                    {
                        "requests_per_minute": rpm,
                        "tokens_per_minute": None,
                        "max_tokens": max_tokens,
                        "models": {"distill": {"reasoning_effort": effort, "max_tokens": max_tokens}},
                    },
                    role="distill",
                )

        wanted = sorted({effort or self.GATEWAY_DEFAULT_EFFORT for effort in efforts})
        rpm = max(1, (spec.requests_per_minute or 60) // max(1, len(wanted)))
        self.clients = {effort: factory(effort, rpm) for effort in wanted}
        for client in self.clients.values():
            if client.model != spec.model_id:
                raise RuntimeError(f"Gateway model {client.model!r} does not match the run's {spec.model_id!r}.")
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=self))

    async def create(self, **request):
        effort = request.get("reasoning_effort") or self.GATEWAY_DEFAULT_EFFORT
        if effort not in self.clients:
            raise RuntimeError(f"No gateway client for reasoning effort {effort!r}; built {sorted(self.clients)}.")
        text = await asyncio.to_thread(self.clients[effort].complete_messages, request["messages"])
        if text is None:
            raise GatewayStopped("Gateway client stopped before responding.")
        response = to_namespace(json.loads(text))
        return SimpleNamespace(parse=lambda: response, headers={"x-inference-provider": "kimi_gateway"})

    def close(self) -> None:
        for client in self.clients.values():
            client.close()


def make_clients(specs: Iterable[ModelSpec], timeout: float, max_tokens: int = 2048, efforts: dict | None = None) -> dict:
    """``efforts`` maps model key -> the reasoning efforts its pending jobs send."""
    pool, clients = {}, {}
    for spec in specs:
        if spec.backend == "kimi_gateway":
            clients[spec.key] = GatewayClient(spec, max_tokens, (efforts or {}).get(spec.key, (None,)))
            continue
        from openai import AsyncOpenAI

        api_key = os.environ.get(spec.api_key_env)
        if not api_key:
            raise RuntimeError(f"Set {spec.api_key_env} in .env or the environment for model {spec.key}.")
        ident = (spec.base_url, spec.api_key_env)
        if ident not in pool:
            pool[ident] = AsyncOpenAI(base_url=spec.base_url, api_key=api_key, timeout=timeout, max_retries=0)
        clients[spec.key] = pool[ident]
    return clients


def project_costs(pending: list[Job], history: Iterable[dict], max_tokens: int) -> dict:
    observed = defaultdict(list)
    for row in history:
        if row.get("status") != "error" and row.get("cost_usd") is not None:
            observed[(row["model_key"], row["variant"])].append(row["cost_usd"])
    table = defaultdict(lambda: {"calls": 0, "projected_usd": 0.0, "basis": "observed"})
    for job in pending:
        key = (job.spec.key, job.sample.variant)
        entry = table[key]
        entry["calls"] += 1
        if observed.get(key):
            entry["projected_usd"] += sum(observed[key]) / len(observed[key])
        else:
            entry["basis"] = "worst-case"
            entry["projected_usd"] += reservation(job.spec, job.prompt, max_tokens)
    return dict(table)


def print_projection(table: dict) -> None:
    total = 0.0
    print(f"{'model':<18}{'variant':<8}{'calls':>7}{'projected $':>14}  basis")
    for (model, variant), entry in sorted(table.items()):
        total += entry["projected_usd"]
        print(f"{model:<18}{variant:<8}{entry['calls']:>7}{entry['projected_usd']:>14.4f}  {entry['basis']}")
    print(f"{'total':<33}{total:>14.4f}")


def import_reused_rows(ctx: RunContext, source_run: str, existing: dict, writer: JsonlWriter) -> int:
    source = PROJECT_ROOT / ctx.cfg["output_root"] / source_run / "responses.jsonl"
    if not source.exists():
        raise FileNotFoundError(f"No responses for run {source_run} at {source}.")
    wanted = {(t, v, m): h for (t, v, m), h in ctx.hashes.items()}
    copied = 0
    for key, row in latest_rows(source).items():
        if row["status"] not in TERMINAL_STATUSES:
            continue
        if wanted.get((row["task"], row["variant"], row["model_key"])) != row["config_hash"] or key in existing:
            continue
        reused = {**row, "run_id": ctx.run_id, "reused_from": source_run}
        writer.write(reused)
        existing[key] = reused
        copied += 1
    return copied


def run_infer(args, cfg: dict, config_path: Path, *, clients=None, sleep=asyncio.sleep) -> dict:
    ctx = build_context(cfg, args.run_id, args.tasks, args.reasoning_effort)
    from singlish.eval.bench_combine import validate_baseline

    validate_baseline(ctx, live=True)
    responses_path = ctx.run_dir / "responses.jsonl"
    existing = latest_rows(responses_path)
    jobs = plan_jobs(ctx, args.variants, args.limit, args.models)
    pending = [job for job in jobs if needs_call(existing.get(job.key), args.retry_failed)]
    history = list(existing.values())
    for source in [args.estimate_from] if getattr(args, "estimate_from", None) else []:
        history += list(latest_rows(PROJECT_ROOT / cfg["output_root"] / source / "responses.jsonl").values())
    if args.dry_run:
        print(f"Run {ctx.run_id}: {len(jobs)} selected calls, {len(pending)} pending.")
        print_projection(project_costs(pending, history, cfg["generation"]["max_tokens"]))
        return {"pending": len(pending)}

    manifest = init_run_dir(ctx, config_path)
    writer = JsonlWriter(responses_path)
    invocation = {
        "command": args.command,
        "argv": sys.argv[1:],
        "started_at": utc_now(),
        "selected_calls": len(jobs),
        "versions": package_versions(),
    }
    try:
        if args.reuse_from:
            invocation["reused_rows"] = import_reused_rows(ctx, args.reuse_from, existing, writer)
            pending = [job for job in jobs if needs_call(existing.get(job.key), args.retry_failed)]
        invocation["pending_calls"] = len(pending)
        spent = defaultdict(float)
        for row in existing.values():
            if not row.get("reused_from"):
                spent[row["model_key"]] += row.get("cost_usd") or 0.0
        budget_cfg = cfg.get("budget", {})
        budget = Budget(
            args.budget_usd if args.budget_usd is not None else budget_cfg.get("total_usd", 25),
            budget_cfg.get("per_model_usd"),
            spent,
        )
        if args.concurrency:
            cfg = {**cfg, "concurrency": args.concurrency}
        chosen = {job.spec.key: job.spec for job in pending}
        efforts = defaultdict(set)
        for job in pending:
            efforts[job.spec.key].add(job.effort)
        clients = clients if clients is not None else make_clients(
            chosen.values(), float(cfg.get("timeout_s", 180)), int(cfg["generation"]["max_tokens"]), efforts
        )
        log(f"Run {ctx.run_id}: {len(pending)} calls pending of {len(jobs)} selected; spent so far ${sum(spent.values()):.4f}")
        engine = Engine(cfg, clients, writer, budget, ctx.run_id, sleep=sleep)
        counts = asyncio.run(engine.run(pending)) if pending else Counter()
    finally:
        writer.close()
        for client in {id(c): c for c in (clients or {}).values()}.values():
            if isinstance(client, GatewayClient):
                client.close()
    invocation.update(
        {
            "finished_at": utc_now(),
            "status_counts": {f"{m}/{s}": n for (m, s), n in sorted(counts.items())},
            "spent_usd": {k: round(v, 6) for k, v in sorted(budget.spent.items())},
            "budget_exhausted": sorted(budget.exhausted),
        }
    )
    manifest.setdefault("invocations", []).append(invocation)
    write_json(ctx.run_dir / "manifest.json", manifest)
    build_paired(ctx)
    skipped = {m: n for (m, s), n in counts.items() if s == "budget_skipped"}
    for (model, status), n in sorted(counts.items()):
        log(f"{model:<18} {status:<15} {n}")
    if skipped:
        log(f"BUDGET SHORTFALL: calls not dispatched {skipped}. Raise the cap and re-run to resume.")
    log(f"Spent this run so far: {', '.join(f'{k} ${v:.4f}' for k, v in sorted(budget.spent.items()))}")
    return invocation


def build_paired(ctx: RunContext) -> Path:
    """Rebuild paired.jsonl (one line per prompt, every model's answer) from responses.jsonl."""
    rows = latest_rows(ctx.run_dir / "responses.jsonl")
    by_sample = defaultdict(dict)
    for row in rows.values():
        by_sample[(row["task"], row["variant"], row["sample_id"])][row["model_key"]] = row
    lookup = {(s.task, s.variant, s.sample_id): s for items in ctx.samples.values() for s in items}
    judged = current_judgments(ctx.run_dir)

    def judgments_for(task, variant, sid, model):
        if task != "seat":
            return None
        out = {}
        for judge_id, rows in judged.items():
            row = rows.get((variant, sid, model))
            if row is not None:
                out[judge_id] = {name: row.get(name) for name in
                                 ("status", "scores", "offensive_caricature", "evidence_grounded", "cost_usd", "execution", "source_judge_id", "batch_id")}
        return out or None

    lines = []
    for key in sorted(by_sample, key=lambda k: (k[0], k[1], lookup[k].order if k in lookup else 10**9, k[2])):
        answers = by_sample[key]
        first = next(iter(answers.values()))
        sample = lookup.get(key)
        lines.append(
            {
                "task": key[0],
                "variant": key[1],
                "sample_id": key[2],
                "prompt": first["prompt"],
                "reference": first["reference"],
                "meta": sample.meta if sample else None,
                "responses": {
                    model: {
                        **{
                            name: answers[model].get(name)
                            for name in (
                                "status",
                                "content",
                                "reasoning",
                                "finish_reason",
                                "prompt_tokens",
                                "completion_tokens",
                                "reasoning_tokens",
                                "cost_usd",
                                "latency_s",
                                "provider",
                                "error",
                            )
                        },
                        **({"judge": j} if (j := judgments_for(*key, model)) else {}),
                    }
                    for model in ctx.specs
                    if model in answers
                },
            }
        )
    path = ctx.run_dir / "paired.jsonl"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(encode_jsonl(lines))
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- scoring

THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
LEADING_LABEL = re.compile(
    r"^\s*(?:translation|translated text|standard english|english|singlish)\s*[:：]\s*", re.IGNORECASE
)
QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」"}
PARTICLES = re.compile(
    r"(?<![A-Za-z])(lah|leh|lor|liao|meh|hor|sia|walao|alamak|paiseh|jialat|bojio|shiok|kiasu)(?![A-Za-z])",
    re.IGNORECASE,
)
COMMENTARY = re.compile(
    r"(?:^|\n)\s*(?:note|explanation|literal(?:ly)?|alternatively|translation)\b|\n\s*\n", re.IGNORECASE
)


def clean_translation(text: str | None) -> str:
    out = THINK.sub("", text or "").strip()
    out = LEADING_LABEL.sub("", out).strip()
    if len(out) >= 2 and QUOTE_PAIRS.get(out[0]) == out[-1] and out[0] not in out[1:-1]:
        out = out[1:-1].strip()
    return out


STRICT_LETTER = re.compile(r"^\W*([ABCD])\W*$")
LABELLED_LETTER = re.compile(
    r"(?:正确答案|答案|选项|jawapan(?:\s+yang\s+betul)?|pilihan|answer|option)\s*(?:是|为|ialah|adalah|is)?\s*[:：]?\s*"
    r"[\(（]?([ABCD])(?![A-Za-z])",
    re.IGNORECASE,
)
REPEATED_LETTER = re.compile(r"^\W*([ABCD])\1+\W*$")
STANDALONE_LETTER = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")


def extract_letter(text: str | None) -> tuple[str | None, str | None]:
    """Return (strict, lenient) predictions. Strict accepts only a bare letter."""
    body = THINK.sub("", text or "").strip()
    strict = STRICT_LETTER.match(body)
    if strict:
        return strict.group(1), strict.group(1)
    repeated = REPEATED_LETTER.fullmatch(body)
    if repeated:
        return None, repeated.group(1)
    labelled = LABELLED_LETTER.search(body)
    if labelled:
        return None, labelled.group(1).upper()
    letters = set(STANDALONE_LETTER.findall(body))
    return None, (letters.pop() if len(letters) == 1 else None)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def perf_stats(rows: list[dict]) -> dict:
    latencies = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    costs = [r.get("cost_usd") or 0.0 for r in rows]

    def avg(name):
        values = [r[name] for r in rows if r.get(name) is not None]
        return sum(values) / len(values) if values else None

    total = sum(costs)
    return {
        "calls": len(rows),
        "status": dict(sorted(Counter(r["status"] for r in rows).items())),
        "latency_mean_s": sum(latencies) / len(latencies) if latencies else None,
        "latency_p50_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
        "prompt_tokens_mean": avg("prompt_tokens"),
        "completion_tokens_mean": avg("completion_tokens"),
        "reasoning_tokens_mean": avg("reasoning_tokens"),
        "cost_usd": total,
        "cost_per_1k_usd": 1000 * total / len(rows) if rows else None,
        "reported_cost_coverage": sum(r.get("cost_reported") is not None for r in rows) / len(rows) if rows else None,
        "providers": dict(Counter(str(r.get("provider")) for r in rows)),
    }


class ChrfScorer:
    def __init__(self, lowercase: bool):
        from sacrebleu.metrics import CHRF

        self.metric = CHRF(word_order=2, lowercase=lowercase)

    def stats(self, hyps: list[str], refs: list[str]):
        import numpy as np

        return np.asarray(self.metric._extract_corpus_statistics(hyps, [refs]), dtype=np.int64)

    def from_stats(self, stats) -> float:
        return self.metric._compute_score_from_stats(stats.sum(axis=0).tolist()).score

    def sentence(self, hyp: str, ref: str) -> float:
        return self.metric.sentence_score(hyp, [ref]).score


def bootstrap_indices(n: int, resamples: int, seed: int):
    import numpy as np

    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def bootstrap_ci(scorer: ChrfScorer, stats, indices) -> tuple[float, float]:
    import numpy as np

    scores = np.array([scorer.from_stats(stats[row]) for row in indices])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def model_order(rows: Iterable[dict], preferred: list[str]) -> list[str]:
    present = {r["model_key"] for r in rows}
    return [m for m in preferred if m in present] + sorted(present - set(preferred))


def score_seat(variant: str, rows: list[dict], samples: dict, models: list[str], seed: int, resamples: int):
    cased, lower = ChrfScorer(False), ChrfScorer(True)
    by_model = defaultdict(dict)
    for row in rows:
        by_model[row["model_key"]][row["sample_id"]] = row
    per_sample, summary = [], {"models": {}, "comparisons": []}
    hyps = {}
    for model in models:
        ids = sorted((sid for sid in by_model[model] if sid in samples), key=lambda s: samples[s].order)
        if not ids:
            continue
        model_hyps = {}
        for sid in ids:
            row, sample = by_model[model][sid], samples[sid]
            hyp = clean_translation(row.get("content")) if row["status"] != "error" else ""
            model_hyps[sid] = hyp
            source = sample.meta["source_text"]
            chrf = cased.sentence(hyp, sample.reference)
            src_chrf = cased.sentence(hyp, source) if hyp else 0.0
            per_sample.append(
                {
                    "task": "seat",
                    "variant": variant,
                    "sample_id": sid,
                    "model_key": model,
                    "status": row["status"],
                    "source_text": source,
                    "reference": sample.reference,
                    "hypothesis": hyp,
                    "raw_content": row.get("content"),
                    "chrf": chrf,
                    "chrf_lower": lower.sentence(hyp, sample.reference),
                    "chrf_vs_source": src_chrf,
                    "flags": sample.meta["flags"],
                    "length_bin": sample.meta.get("length_bin"),
                    "tags": translation_tags(row["status"], hyp, source, sample.reference, variant, chrf, src_chrf),
                    "reasoning_excerpt": (row.get("reasoning") or "")[:300],
                    "cost_usd": row.get("cost_usd"),
                    "latency_s": row.get("latency_s"),
                    "completion_tokens": row.get("completion_tokens"),
                    "reasoning_tokens": row.get("reasoning_tokens"),
                }
            )
        hyps[model] = model_hyps
        refs = [samples[sid].reference for sid in ids]
        hyp_list = [model_hyps[sid] for sid in ids]
        indices = bootstrap_indices(len(ids), resamples, seed)
        entry = {"n": len(ids), "perf": perf_stats([by_model[model][sid] for sid in ids])}
        for name, scorer in (("chrf", cased), ("chrf_lower", lower)):
            stats = scorer.stats(hyp_list, refs)
            entry[name] = scorer.from_stats(stats)
            entry[f"{name}_ci95"] = bootstrap_ci(scorer, stats, indices)
        clean_ids = [sid for sid in ids if not samples[sid].meta["flags"]]
        entry["n_unflagged"] = len(clean_ids)
        entry["chrf_unflagged"] = (
            cased.metric.corpus_score([model_hyps[s] for s in clean_ids], [[samples[s].reference for s in clean_ids]]).score
            if clean_ids
            else None
        )
        bins = defaultdict(list)
        for sid in ids:
            if samples[sid].meta.get("length_bin") is not None:
                bins[samples[sid].meta["length_bin"]].append(sid)
        # The eval set is stratified on English length, so this is the natural breakdown.
        entry["by_length_bin"] = {
            str(name): {"n": len(members), "chrf": cased.metric.corpus_score(
                [model_hyps[s] for s in members], [[samples[s].reference for s in members]]).score}
            for name, members in sorted(bins.items(), key=lambda item: str(item[0]))
        }
        summary["models"][model] = entry
    for first, second in itertools.combinations([m for m in models if m in hyps], 2):
        shared = sorted(set(hyps[first]) & set(hyps[second]), key=lambda s: samples[s].order)
        if not shared:
            continue
        refs = [samples[s].reference for s in shared]
        indices = bootstrap_indices(len(shared), resamples, seed + 1)
        comparison = {"a": first, "b": second, "n": len(shared)}
        for name, scorer in (("chrf", cased), ("chrf_lower", lower)):
            sa = scorer.stats([hyps[first][s] for s in shared], refs)
            sb = scorer.stats([hyps[second][s] for s in shared], refs)
            observed = scorer.from_stats(sb) - scorer.from_stats(sa)
            diffs = [scorer.from_stats(sb[row]) - scorer.from_stats(sa[row]) for row in indices]
            flips = sum(d <= 0 for d in diffs) if observed > 0 else sum(d >= 0 for d in diffs)
            ordered = sorted(diffs)
            comparison[name] = {
                "diff_b_minus_a": observed,
                "ci95": (percentile(ordered, 0.025), percentile(ordered, 0.975)),
                "p_bootstrap": min(1.0, 2 * flips / len(diffs)),
            }
        summary["comparisons"].append(comparison)
    return summary, per_sample


def translation_tags(status, hyp, source, reference, variant, chrf, src_chrf) -> list[str]:
    tags = []
    if status == "error":
        tags.append("error")
    if status == "truncated":
        tags.append("truncated")
    if not hyp:
        tags.append("empty")
        return tags
    if src_chrf >= 90 or hyp.casefold() == source.casefold():
        tags.append("copy_through")
    if variant == "sg2en" and PARTICLES.search(hyp) and not PARTICLES.search(reference):
        tags.append("leftover_particles")
    if COMMENTARY.search(hyp):
        tags.append("added_commentary")
    elif len(hyp) > 2 * max(len(source), len(reference)) + 20:
        tags.append("over_expansion")
    if not tags and chrf < 20:
        tags.append("meaning_drift")
    return tags


def score_mmlu(rows_by_variant: dict, samples_by_variant: dict, models: list[str]):
    summary = {"languages": {}, "comparisons": {}, "cross_lingual": {}}
    per_sample = []
    preds = defaultdict(dict)  # (model, variant) -> sid -> (pred, correct)
    for variant, rows in rows_by_variant.items():
        samples = samples_by_variant[variant]
        by_model = defaultdict(dict)
        for row in rows:
            by_model[row["model_key"]][row["sample_id"]] = row
        lang = {}
        for model in models:
            ids = [sid for sid in by_model[model] if sid in samples]
            if not ids:
                continue
            correct = strict_correct = strict_ok = invalid = 0
            groups = defaultdict(lambda: [0, 0])
            for sid in sorted(ids, key=lambda s: samples[s].order):
                row, sample = by_model[model][sid], samples[sid]
                strict, lenient = extract_letter(row.get("content") if row["status"] != "error" else "")
                is_correct = lenient == sample.reference
                correct += is_correct
                strict_correct += strict == sample.reference
                strict_ok += strict is not None
                invalid += lenient is None
                preds[(model, variant)][sid] = (lenient, is_correct)
                category = sample.meta.get("subject_category") or "unknown"
                culture = {"CS": "culturally_sensitive", "CA": "culturally_agnostic"}.get(
                    sample.meta.get("cultural_sensitivity_label"), "unlabelled"
                )
                for group in (f"category:{category}", f"culture:{culture}"):
                    groups[group][0] += is_correct
                    groups[group][1] += 1
                per_sample.append(
                    {
                        "task": "global_mmlu",
                        "variant": variant,
                        "sample_id": sid,
                        "model_key": model,
                        "status": row["status"],
                        "language": sample.meta.get("language"),
                        "subject": sample.meta.get("subject"),
                        "subject_category": category,
                        "cultural_label": culture,
                        "question": sample.meta["question"][:300],
                        "reference": sample.reference,
                        "prediction": lenient,
                        "strict_prediction": strict,
                        "correct": is_correct,
                        "raw_content": (row.get("content") or "")[:300],
                        "reasoning_excerpt": (row.get("reasoning") or "")[:300],
                        "cost_usd": row.get("cost_usd"),
                        "latency_s": row.get("latency_s"),
                        "completion_tokens": row.get("completion_tokens"),
                        "reasoning_tokens": row.get("reasoning_tokens"),
                    }
                )
            n = len(ids)
            lang[model] = {
                "n": n,
                "accuracy": correct / n,
                "accuracy_ci95": wilson(correct, n),
                "strict_accuracy": strict_correct / n,
                "strict_format_rate": strict_ok / n,
                "invalid_rate": invalid / n,
                "groups": {k: {"accuracy": c / t, "n": t} for k, (c, t) in sorted(groups.items())},
                "perf": perf_stats([by_model[model][sid] for sid in ids]),
            }
        summary["languages"][variant] = lang
        comparisons = []
        for first, second in itertools.combinations([m for m in models if m in lang], 2):
            shared = set(preds[(first, variant)]) & set(preds[(second, variant)])
            b = sum(preds[(first, variant)][s][1] and not preds[(second, variant)][s][1] for s in shared)
            c = sum(preds[(second, variant)][s][1] and not preds[(first, variant)][s][1] for s in shared)
            comparisons.append(
                {
                    "a": first,
                    "b": second,
                    "n": len(shared),
                    "only_a_correct": b,
                    "only_b_correct": c,
                    "diff_b_minus_a": (c - b) / len(shared) if shared else None,
                    "p_mcnemar": mcnemar_exact(b, c),
                }
            )
        summary["comparisons"][variant] = comparisons
    variants = list(rows_by_variant)
    for model in models:
        tables = [preds.get((model, v), {}) for v in variants]
        if len(variants) < 2 or not all(tables):
            continue
        shared = set.intersection(*(set(t) for t in tables))
        if not shared:
            continue
        same = sum(len({t[s][0] for t in tables}) == 1 and tables[0][s][0] is not None for s in shared)
        all_correct = sum(all(t[s][1] for t in tables) for s in shared)
        entry = {"n": len(shared), "languages": variants, "consistency": same / len(shared), "all_correct": all_correct / len(shared)}
        if "en" in variants:
            en = preds[(model, "en")]
            entry["gap_vs_en"] = {
                v: sum(preds[(model, v)][s][1] for s in shared) / len(shared) - sum(en[s][1] for s in shared) / len(shared)
                for v in variants
                if v != "en"
            }
            entry["en_correct_other_wrong"] = {
                v: sum(en[s][1] and not preds[(model, v)][s][1] for s in shared) for v in variants if v != "en"
            }
        summary["cross_lingual"][model] = entry
    return summary, per_sample


def load_run(cfg: dict, run_id: str) -> tuple[RunContext, dict]:
    run_dir = PROJECT_ROOT / cfg["output_root"] / run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No run at {run_dir}; run infer first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    # Score with the configuration the run was created with, not whatever is in the YAML now.
    resolved_models = resolved["models"]
    resolved["models"] = {
        k: {f: v.get(f) for f in SPEC_FIELDS if f in v}
        for k, v in resolved_models.items()
    }
    recorded = manifest.get("data", {}).get("external_eval")
    if recorded is None or not resolved.get("eval_set"):
        raise RuntimeError(f"Run {run_id} predates the external_eval source of truth and cannot be re-scored by this version.")
    ctx = build_context(resolved, run_id, manifest.get("tasks"), None)
    if ctx.data_manifests["external_eval"]["manifest_sha256"] != recorded["manifest_sha256"]:
        raise RuntimeError(f"The eval set at {recorded['path']} no longer matches the one run {run_id} used.")
    return ctx, manifest


def run_score(args, cfg: dict, *, persist=True) -> dict | tuple[dict, list[dict]]:
    ctx, manifest = load_run(cfg, args.run_id)
    rows = [r for r in latest_rows(ctx.run_dir / "responses.jsonl").values()]
    seed = int(ctx.cfg["seed"])
    resamples = int(getattr(args, "bootstrap", None) or 1000)
    models = list(manifest["models"]) if ctx.cfg["eval_set"].get("kind") == "sft_holdout" else model_order(rows, manifest["models"])
    summary = {"scoring_version": SCORING_VERSION, "run_id": ctx.run_id, "models": models, "seat": {}, "global_mmlu": {}}
    if ctx.cfg["eval_set"].get("kind") == "sft_holdout":
        summary["dataset_label"] = "SFT translation holdout"
    per_sample = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["variant"])].append(row)
    for (task, variant), samples in ctx.samples.items():
        if task != "seat" or (task, variant) not in grouped:
            continue
        lookup = {s.sample_id: s for s in samples}
        result, items = score_seat(variant, grouped[(task, variant)], lookup, models, seed, resamples)
        summary["seat"][variant] = result
        per_sample += items
    mmlu_rows = {v: grouped[(t, v)] for (t, v) in ctx.samples if t == "global_mmlu" and (t, v) in grouped}
    if mmlu_rows:
        lookups = {v: {s.sample_id: s for s in ctx.samples[("global_mmlu", v)]} for v in mmlu_rows}
        summary["global_mmlu"], items = score_mmlu(mmlu_rows, lookups, models)
        per_sample += items
    chrf = {(r["variant"], r["sample_id"], r["model_key"]): r["chrf"] for r in per_sample if r["task"] == "seat"}
    judged = current_judgments(ctx.run_dir)
    if judged:
        responses = response_index(ctx.run_dir)
        summary["judge"] = {}
        for judge_id, judgments in judged.items():
            summary["judge"][judge_id], items = score_judge(judge_id, judgments, responses, models, chrf, seed, resamples)
            per_sample += items
    if ctx.cfg["eval_set"].get("kind") == "sft_holdout":
        summary["bootstrap_resamples"] = resamples
    attach_judge_accounting(ctx.run_dir, summary)
    summary["coverage"] = {
        f"{task}/{variant}/{model}": {
            "expected": len(samples),
            "scored": sum(1 for r in grouped[(task, variant)] if r["model_key"] == model),
        }
        for (task, variant), samples in ctx.samples.items()
        for model in models
    }
    if not persist:
        return summary, per_sample
    scores_dir = ctx.run_dir / "scores" / SCORING_VERSION
    scores_dir.mkdir(parents=True, exist_ok=True)
    (scores_dir / "per_sample.jsonl").write_bytes(encode_jsonl(per_sample))
    write_json(scores_dir / "summary.json", summary)
    write_summary_csv(scores_dir / "summary.csv", summary)
    write_judge_accounting_csv(scores_dir / "judge_accounting.csv", summary)
    print_summary(summary)
    return summary


def summary_rows(summary: dict) -> list[dict]:
    out = []
    for variant, result in summary["seat"].items():
        for model, entry in result["models"].items():
            for metric in ("chrf", "chrf_lower"):
                lo, hi = entry[f"{metric}_ci95"]
                out.append(row_for("seat", variant, model, metric, entry[metric], lo, hi, entry["n"], entry["perf"]))
            if entry["chrf_unflagged"] is not None:
                out.append(
                    row_for("seat", variant, model, "chrf_unflagged", entry["chrf_unflagged"], None, None,
                            entry["n_unflagged"], entry["perf"])
                )
    for variant, models in summary["global_mmlu"].get("languages", {}).items():
        for model, entry in models.items():
            lo, hi = entry["accuracy_ci95"]
            out.append(row_for("global_mmlu", variant, model, "accuracy", 100 * entry["accuracy"], 100 * lo, 100 * hi, entry["n"], entry["perf"]))
            out.append(row_for("global_mmlu", variant, model, "invalid_rate", 100 * entry["invalid_rate"], None, None, entry["n"], entry["perf"]))
    judges = summary.get("judge", {})
    for judge_id, result in judges.items():
        for variant, entry in result["variants"].items():
            for model, e in entry["models"].items():
                for name in JUDGE_DIMENSIONS:
                    d = e["dimensions"][name]
                    if d["mean"] is None:
                        continue
                    metric = name if len(judges) == 1 else f"{judge_id}:{name}"
                    row = row_for("seat_judge", variant, model, metric, d["mean"], *d["ci95"], e["n"], e["perf"])
                    row["cost_scope"] = "latest_current_judgments"
                    row["cost_estimate_complete"] = e["latest_judgment_cost"]["estimate_complete"]
                    row["cost_usd"] = e["latest_judgment_cost"]["estimated_spend_usd"]
                    out.append(row)
    return out


def row_for(task, variant, model, metric, value, lo, hi, n, perf) -> dict:
    return {
        "task": task,
        "variant": variant,
        "model": model,
        "metric": metric,
        "value": round(value, 4),
        "ci95_low": None if lo is None else round(lo, 4),
        "ci95_high": None if hi is None else round(hi, 4),
        "n": n,
        "cost_scope": "inference",
        "cost_estimate_complete": True,
        "cost_usd": round(perf["cost_usd"], 6),
        "cost_per_1k_usd": None if perf["cost_per_1k_usd"] is None else round(perf["cost_per_1k_usd"], 6),
        "latency_p50_s": None if perf["latency_p50_s"] is None else round(perf["latency_p50_s"], 3),
    }


def write_summary_csv(path: Path, summary: dict) -> None:
    rows = summary_rows(summary)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["task"])
        writer.writeheader()
        writer.writerows(rows)


def write_judge_accounting_csv(path: Path, summary: dict) -> None:
    fields = ["judge_id", "variant", "model", "scope", "execution", "attempts", "estimated_spend_usd",
              "unknown_billing_attempts", "unrecorded_retry_attempts", "estimate_complete", "reserved_usd",
              "standard_equivalent_usd", "standard_estimate_complete"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for judge_id, result in summary.get("judge", {}).items():
            if "accounting" in result:
                writer.writerow({**result["accounting"], "judge_id": judge_id, "scope": "cumulative_attempts"})
                for mode, totals in result["accounting"].get("by_execution", {}).items():
                    writer.writerow({**totals, "judge_id": judge_id, "scope": "cumulative_attempts_by_execution", "execution": mode})
            for variant, models in result.get("attempt_cost_by_variant_model", {}).items():
                for model, totals in models.items():
                    writer.writerow({**totals, "judge_id": judge_id, "variant": variant, "model": model,
                                     "scope": "cumulative_attempts"})
                    for mode, part in totals.get("by_execution", {}).items():
                        writer.writerow({**part, "judge_id": judge_id, "variant": variant, "model": model,
                                         "scope": "cumulative_attempts_by_execution", "execution": mode})
            for variant, entry in result["variants"].items():
                writer.writerow({**entry["latest_judgment_cost"], "judge_id": judge_id, "variant": variant,
                                 "scope": "latest_current_judgments"})


def accounting_text(totals: dict) -> str:
    completeness = "complete estimate" if totals["estimate_complete"] else "INCOMPLETE estimate"
    standard = "complete" if totals["standard_estimate_complete"] else "INCOMPLETE"
    return (f"Cumulative known estimated spend ${totals['estimated_spend_usd']:.4f} ({completeness}); "
            f"unknown billing attempts {totals['unknown_billing_attempts']}; "
            f"unrecorded internal retry attempts {totals.get('unrecorded_retry_attempts', 0)}; "
            f"outstanding reservation ${totals.get('reserved_usd', 0):.4f}. "
            f"Equivalent Standard cost for identical observed usage: ${totals['standard_equivalent_usd']:.4f} ({standard}).")


def print_summary(summary: dict) -> None:
    for row in summary_rows(summary):
        ci = "" if row["ci95_low"] is None else f" [{row['ci95_low']:.2f}, {row['ci95_high']:.2f}]"
        print(
            f"{row['task']:<12}{row['variant']:<7}{row['model']:<18}{row['metric']:<15}"
            f"{row['value']:>8.2f}{ci:<20} n={row['n']:<5} ${row['cost_usd']:.4f}"
        )
    for variant, result in summary["seat"].items():
        for c in result["comparisons"]:
            d = c["chrf"]
            print(f"seat {variant}: {c['b']} - {c['a']} chrF++ {d['diff_b_minus_a']:+.2f} (p={d['p_bootstrap']:.3f}, n={c['n']})")
    for variant, comparisons in summary["global_mmlu"].get("comparisons", {}).items():
        for c in comparisons:
            if c["diff_b_minus_a"] is not None:
                print(
                    f"mmlu {variant}: {c['b']} - {c['a']} accuracy {100 * c['diff_b_minus_a']:+.1f}pp "
                    f"(McNemar p={c['p_mcnemar']:.3f}, n={c['n']})"
                )
    for judge_id, result in summary.get("judge", {}).items():
        if "accounting" in result:
            print(f"judge {judge_id}: {accounting_text(result["accounting"])}")
        for variant, entry in result["variants"].items():
            for c in entry["comparisons"]:
                diffs = ", ".join(f"{d} {c['dimensions'][d]['diff_b_minus_a']:+.2f} (p={c['dimensions'][d]['p_sign']:.3f})"
                                  for d in JUDGE_DIMENSIONS)
                print(f"judge {judge_id} {variant}: {c['b']} - {c['a']} {diffs} n={c['n']}")
            print(f"judge {judge_id} {variant}: latest-judgment known estimate ${entry['latest_judgment_cost']['estimated_spend_usd']:.4f}, unknown billing {entry['latest_judgment_cost']['unknown_billing_attempts']}, cached input share "
                  f"{entry['cached_input_share'] if entry['cached_input_share'] is not None else 'n/a'}")


# --------------------------------------------------------------------------- LLM judge (SEAT en2sg)

JUDGE_DIMENSIONS = ("meaning_fidelity", "naturalness", "register", "fluency")
JUDGE_ALL = (*JUDGE_DIMENSIONS, "offensive_caricature")
# One constant object with fixed key order: the schema is part of the cached prefix.
# Within each dimension, evidence precedes reasoning precedes score (rubric rule 4).
GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        **{
            name: {
                "type": "object",
                "properties": {
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "reasoning": {"type": "string"},
                    "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                },
                "required": ["evidence", "reasoning", "score"],
                "additionalProperties": False,
            }
            for name in JUDGE_DIMENSIONS
        },
        "offensive_caricature": {"type": "boolean"},
    },
    "required": list(JUDGE_ALL),
    "additionalProperties": False,
}
GRADE_FORMAT = {"type": "json_schema", "name": "singlish_grade", "strict": True, "schema": GRADE_SCHEMA}
JUDGE_COST_FIELDS = ("input_cost", "cached_input_cost", "cache_write_cost", "output_cost")


@dataclass(frozen=True)
class JudgeSettings:
    model_id: str
    base_url: str | None
    api_key_env: str
    reasoning_effort: str
    prompt_cache_key: str
    max_output_tokens: int
    concurrency: int
    budget_usd: float
    input_cost: float
    cached_input_cost: float
    cache_write_cost: float
    output_cost: float
    variants: tuple
    context: str
    dimensions: tuple
    system: str
    user_source: str
    execution: str = "sync"
    pricing_date: str = "2026-12-04"

    @property
    def grade_line(self) -> str:
        return ", ".join(self.dimensions)

    def render_user(self, source: str, reference: str, candidate: str) -> str:
        template = Environment(undefined=StrictUndefined, keep_trailing_newline=False, autoescape=False).from_string(
            self.user_source
        )
        return template.render(
            context=self.context, source=source, reference=reference, candidate=candidate, dimensions=self.grade_line
        )

    def request(self, user_text: str) -> dict:
        return {
            "model": self.model_id,
            "input": [{"role": "system", "content": self.system}, {"role": "user", "content": user_text}],
            "reasoning": {"effort": self.reasoning_effort},
            "text": {"format": GRADE_FORMAT},
            "prompt_cache_key": self.prompt_cache_key,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
            **({"service_tier": "default"} if self.execution == "sync" else {}),
        }

    def cost(self, input_tokens, cached_tokens, output_tokens, cache_write_tokens=None) -> float:
        input_tokens, cached = input_tokens or 0, cached_tokens or 0
        uncached = max(input_tokens - cached, 0)
        written = min(cache_write_tokens or 0, uncached)
        factor = 0.5 if self.execution == "batch" else 1.0
        input_factor = 2 if input_tokens > 272_000 else 1
        output_factor = 1.5 if input_tokens > 272_000 else 1
        return factor * (
            input_factor * (
                (uncached - written) * self.input_cost
                + written * self.cache_write_cost
                + cached * self.cached_input_cost
            )
            + output_factor * (output_tokens or 0) * self.output_cost
        ) / 1e6

    def reservation(self, user_text: str) -> float:
        bound = len(json.dumps(self.request(user_text), ensure_ascii=False).encode("utf-8")) + 256
        return self.cost(bound, 0, self.max_output_tokens, bound)

    def identity(self) -> dict:
        return {
            "model_id": self.model_id,
            "base_url": self.base_url,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "prompt_cache_key": self.prompt_cache_key,
            "system_sha256": sha256_bytes(self.system.encode("utf-8")),
            "user_template_sha256": sha256_bytes(self.user_source.encode("utf-8")),
            "schema_sha256": canonical_hash(GRADE_FORMAT, 64),
            "context": self.context,
            "dimensions": list(self.dimensions),
            **({"execution": "batch", "request_contract_version": 1, "pricing_date": self.pricing_date,
                "standard_rates": {n: getattr(self, n) for n in JUDGE_COST_FIELDS}}
               if self.execution == "batch" else {}),
        }

    @property
    def judge_hash(self) -> str:
        return canonical_hash(self.identity())


def validate_judge_config(cfg: dict) -> dict | None:
    raw = cfg.get("judge")
    if raw is None:
        return None
    if raw.get("execution", "sync") != "sync":
        raise ValueError("Only normal API grading is supported; judge.execution must be sync.")
    if raw.get("reasoning_effort") not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Unsupported judge.reasoning_effort.")
    for name in JUDGE_COST_FIELDS:
        value = raw.get(name)
        if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
            raise ValueError(f"judge.{name} must be a finite nonnegative price.")
    for name in ("max_output_tokens", "concurrency"):
        value = raw.get(name, 4000 if name == "max_output_tokens" else 8)
        if type(value) is not int or value <= 0:
            raise ValueError(f"judge.{name} must be a positive integer.")
    cap = raw.get("budget_usd", 40)
    if type(cap) not in {int, float} or not math.isfinite(cap) or cap < 0:
        raise ValueError("judge.budget_usd must be finite and nonnegative.")
    if tuple(raw.get("dimensions", ())) != JUDGE_ALL:
        raise ValueError(f"judge.dimensions must be {list(JUDGE_ALL)} (one call grades every dimension).")
    if set(raw.get("variants", [])) - {"en2sg"} or not raw.get("variants"):
        raise ValueError("judge.variants supports en2sg only: the rubric grades a Singlish candidate.")
    for name in ("system", "user"):
        path = PROJECT_ROOT / raw.get("prompts", {}).get(name, "")
        if not path.is_file():
            raise ValueError(f"judge.prompts.{name} not found at {path}.")
    for name in (*JUDGE_COST_FIELDS, "model_env", "api_key_env", "reasoning_effort", "prompt_cache_key", "context"):
        if raw.get(name) in (None, ""):
            raise ValueError(f"judge.{name} is required.")
    return raw


def judge_settings(cfg: dict) -> JudgeSettings:
    raw = validate_judge_config(cfg)
    if raw is None:
        raise ValueError("No judge block in the config.")
    model_id = os.environ.get(raw["model_env"], "").strip()
    if not model_id:
        raise RuntimeError(f"Set {raw['model_env']} in .env (for example gpt-6.1-sol).")
    base_url = os.environ.get(raw.get("base_url_env") or "", "").strip() or None
    prompts = raw["prompts"]
    return JudgeSettings(
        model_id=model_id,
        execution=raw.get("execution", "sync"),
        pricing_date=raw.get("pricing_date", "2026-12-04"),
        base_url=base_url.rstrip("/") if base_url else None,
        api_key_env=raw["api_key_env"],
        reasoning_effort=raw["reasoning_effort"],
        prompt_cache_key=raw["prompt_cache_key"],
        max_output_tokens=int(raw.get("max_output_tokens", 4000)),
        concurrency=int(raw.get("concurrency", 8)),
        budget_usd=float(raw.get("budget_usd", 40)),
        **{name: float(raw[name]) for name in JUDGE_COST_FIELDS},
        variants=tuple(raw["variants"]),
        context=raw["context"],
        dimensions=tuple(raw["dimensions"]),
        # Loaded once, sent verbatim: the static prefix must be byte-identical on every call.
        system=(PROJECT_ROOT / prompts["system"]).read_text(encoding="utf-8").rstrip("\n"),
        user_source=(PROJECT_ROOT / prompts["user"]).read_text(encoding="utf-8").rstrip("\n"),
    )


@dataclass
class JudgeJob:
    variant: str
    sample_id: str
    order: int
    candidate_model: str
    source_config_hash: str
    source: str
    reference: str
    candidate: str
    user_text: str
    judge_hash: str

    @property
    def key(self) -> tuple:
        return (self.variant, self.sample_id, self.candidate_model, self.judge_hash)


def judgment_key(row: dict) -> tuple:
    return (row["variant"], row["sample_id"], row["candidate_model"], row["judge_hash"])


def candidate_text(row: dict | None) -> str:
    return clean_translation(row.get("content")) if row and row.get("status") == "ok" else ""


def judgment_is_current(judgment: dict, response: dict | None) -> bool:
    return (
        response is not None
        and judgment.get("source_config_hash") == response["config_hash"]
        and judgment.get("candidate") == candidate_text(response)
    )


SPAN_TRIM = " \t\n\"'“”‘’`.…,;:!?()[]"
SPAN_FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalise_span(text: str) -> str:
    return " ".join(text.translate(SPAN_FOLD).casefold().split())


def ungrounded_spans(evidence: list[str], candidate: str) -> list[str]:
    """Quoted spans that do not occur in the candidate (after case, quote and whitespace folding)."""
    haystack = normalise_span(candidate)
    missing = []
    for span in evidence:
        pieces = [normalise_span(p).strip(SPAN_TRIM) for p in re.split(r"\.\.\.|…", span)]
        if any(piece and piece not in haystack for piece in pieces):
            missing.append(span)
    return missing


def validate_grade(value) -> dict:
    if not isinstance(value, dict) or set(value) != set(JUDGE_ALL):
        raise ValueError(f"Expected keys {list(JUDGE_ALL)}; got {sorted(value) if isinstance(value, dict) else type(value).__name__}.")
    for name in JUDGE_DIMENSIONS:
        item = value[name]
        if not isinstance(item, dict) or set(item) != {"evidence", "reasoning", "score"}:
            raise ValueError(f"{name} must have evidence, reasoning and score.")
        if not isinstance(item["evidence"], list) or not all(isinstance(s, str) for s in item["evidence"]):
            raise ValueError(f"{name}.evidence must be a list of strings.")
        if not isinstance(item["reasoning"], str):
            raise ValueError(f"{name}.reasoning must be a string.")
        if type(item["score"]) is not int or not 1 <= item["score"] <= 5:
            raise ValueError(f"{name}.score must be an integer from 1 to 5.")
    if not isinstance(value["offensive_caricature"], bool):
        raise ValueError("offensive_caricature must be a boolean.")
    return value


def response_text(response) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str):
        return text
    parts = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            if getattr(content, "type", None) == "output_text":
                parts.append(getattr(content, "text", "") or "")
    return "".join(parts)


def usage_dump(usage):
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, SimpleNamespace):
        return {k: usage_dump(v) if isinstance(v, SimpleNamespace) else v for k, v in vars(usage).items()}
    return usage


def parse_judgment(response, settings: JudgeSettings, candidate: str) -> dict:
    usage = getattr(response, "usage", None)
    in_details = getattr(usage, "input_tokens_details", None)
    out_details = getattr(usage, "output_tokens_details", None)
    input_tokens = getattr(usage, "input_tokens", None)
    cached = getattr(in_details, "cached_tokens", None)
    # Only the explicit cache-write usage field is priced as writes; raw usage is retained.
    written = getattr(in_details, "cache_write_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    text = response_text(response)
    out = {
        "raw_text": text,
        "response_model": getattr(response, "model", None),
        "response_status": getattr(response, "status", None),
        "input_tokens": input_tokens,
        "cached_tokens": cached,
        "cache_write_tokens": written,
        "output_tokens": output_tokens,
        "reasoning_tokens": getattr(out_details, "reasoning_tokens", None),
        "usage_raw": usage_dump(usage),
        "cost_usd": None,
        "grade": None,
        "scores": None,
        "offensive_caricature": None,
        "evidence_grounded": None,
        "ungrounded_spans": None,
    }
    known = (type(input_tokens) is int and input_tokens >= 0
             and type(output_tokens) is int and output_tokens >= 0
             and (cached is None or type(cached) is int and 0 <= cached <= input_tokens)
             and (written is None or type(written) is int and 0 <= written <= input_tokens - (cached or 0)))
    out["cost_usd"] = settings.cost(input_tokens, cached, output_tokens, written) if known else None
    out["cost_policy"] = COST_POLICY
    out["cache_write_usage"] = "unspecified" if written is None else "reported"
    out["cost_basis"] = "reported usage; unspecified cache writes priced as ordinary input"
    out["billing_status"] = "estimated" if known else "unknown"
    out["standard_equivalent_usd"] = out["cost_usd"] * (2 if settings.execution == "batch" else 1) if known else None
    incomplete = getattr(getattr(response, "incomplete_details", None), "reason", None)
    if out["response_status"] == "incomplete" or incomplete:
        return {**out, "status": "truncated", "error": f"incomplete: {incomplete}"}
    if out["response_status"] != "completed":
        return {**out, "status": "error", "error": f"Response status: {out['response_status']}"}
    if any(getattr(c, "type", None) == "refusal" for item in getattr(response, "output", None) or []
           for c in getattr(item, "content", None) or []):
        return {**out, "status": "refusal", "error": "Judge refused to grade the candidate."}
    try:
        grade = validate_grade(json.loads(text))
    except (ValueError, TypeError) as exc:
        return {**out, "status": "invalid", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    missing = {name: ungrounded_spans(grade[name]["evidence"], candidate) for name in JUDGE_DIMENSIONS}
    return {
        **out,
        "status": "ok",
        "error": None,
        "grade": grade,
        "scores": {name: grade[name]["score"] for name in JUDGE_DIMENSIONS},
        "offensive_caricature": grade["offensive_caricature"],
        "evidence_grounded": {name: not missing[name] for name in JUDGE_DIMENSIONS},
        "ungrounded_spans": {name: spans for name, spans in missing.items() if spans},
    }


class JudgeEngine:
    """Item-major dispatch: one warm-up call first, then workers that each grade one item's
    candidates back to back, so the shared prefix is written before the fan-out."""

    def __init__(self, settings: JudgeSettings, client, writer: JsonlWriter, budget: Budget, retry: dict,
                 run_id: str, judge_id: str, *, concurrency: int | None = None, sleep: Callable = asyncio.sleep,
                 rng: random.Random | None = None, clock: Callable = time.perf_counter, progress_every: int = 50, journal=None):
        self.journal = journal
        self.settings = settings
        self.client = client
        self.writer = writer
        self.budget = budget
        self.retry = retry
        self.run_id = run_id
        self.judge_id = judge_id
        self.concurrency = max(1, int(concurrency or settings.concurrency))
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.clock = clock
        self.progress_every = progress_every
        self.counts = Counter()
        self.tokens = Counter()
        self.done = 0
        self.total = 0

    async def run(self, jobs: list[JudgeJob]) -> Counter:
        self.total = len(jobs)
        items: list[list[JudgeJob]] = []
        for job in jobs:
            if items and items[-1][0].sample_id == job.sample_id and items[-1][0].variant == job.variant:
                items[-1].append(job)
            else:
                items.append([job])
        if not items:
            return self.counts
        first = items[0].pop(0)
        row = await self._dispatch(first)
        if row is not None:
            log(f"warm-up: input {row.get('input_tokens')} tokens, cached {row.get('cached_tokens')}, status {row['status']}")
        queue = iter([item for item in items if item])

        async def worker():
            for item in queue:  # a shared iterator: each item goes to exactly one worker
                for job in item:
                    await self._dispatch(job)

        await asyncio.gather(*(worker() for _ in range(self.concurrency)))
        return self.counts

    async def _dispatch(self, job: JudgeJob) -> dict | None:
        if self.journal is not None:
            row = await self.journal.dispatch(self, job)
            if row is None:
                status = "fatal_skipped" if self.journal.fatal else "budget_skipped"
                self.counts[(job.candidate_model, status)] += 1
                return None
        else:
            reserved = self.settings.reservation(job.user_text)
            if not self.budget.reserve(job.candidate_model, reserved):
                self.counts[(job.candidate_model, "budget_skipped")] += 1
                return None
            row = await self.call(job)
            self.budget.settle(job.candidate_model, reserved, row["cost_usd"] if row.get("cost_usd") is not None else reserved)
            row["reservation_usd"] = reserved
        self.writer.write(row)
        self.counts[(job.candidate_model, row["status"])] += 1
        self.tokens["input"] += row.get("input_tokens") or 0
        self.tokens["cached"] += row.get("cached_tokens") or 0
        self.done += 1
        if self.total <= 20:  # small spikes log every call's cache behaviour
            log(f"judge {job.sample_id} {job.candidate_model}: {row['status']} cached {row.get('cached_tokens')}/"
                f"{row.get('input_tokens')} ${row.get('cost_usd') or 0:.5f}")
        if self.progress_every and self.done % self.progress_every == 0:
            share = self.tokens["cached"] / self.tokens["input"] if self.tokens["input"] else 0.0
            log(f"judge {self.done}/{self.total} | ${sum(self.budget.spent.values()):.4f} | cached input {share:.0%}")
        return row

    async def call(self, job: JudgeJob) -> dict:
        max_attempts = int(self.retry.get("max_attempts", 6))
        base = float(self.retry.get("base_delay_s", 2))
        cap = float(self.retry.get("max_delay_s", 60))
        request = self.settings.request(job.user_text)
        started_at, started = utc_now(), self.clock()
        result: dict = {}
        attempt = 0
        for attempt in range(1, max_attempts + 1):
            attempt_start = self.clock()
            try:
                response = await self.client.responses.create(**request)
                result = parse_judgment(response, self.settings, job.candidate)
                result["latency_s"] = round(self.clock() - attempt_start, 3)
                break
            except Exception as exc:  # noqa: BLE001 - every failure is recorded or retried
                status, retryable, retry_after = error_info(exc)
                result = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                          "error_status": status, "cost_usd": None, "billing_status": "unknown"}
                if not retryable or attempt == max_attempts:
                    break
                await self.sleep(backoff_delay(attempt, base, cap, retry_after, self.rng))
        return {
            **judge_row_base(job, self.run_id, self.judge_id, self.settings),
            **result,
            "attempts": attempt,
            "elapsed_s": round(self.clock() - started, 3),
            "started_at": started_at,
            "finished_at": utc_now(),
        }


def judge_row_base(job: JudgeJob, run_id: str, judge_id: str, settings: JudgeSettings) -> dict:
    return {
        "run_id": run_id,
        "judge_id": judge_id,
        "judge_hash": job.judge_hash,
        "task": "seat",
        "variant": job.variant,
        "sample_id": job.sample_id,
        "order": job.order,
        "candidate_model": job.candidate_model,
        "source_config_hash": job.source_config_hash,
        "source": job.source,
        "reference": job.reference,
        "candidate": job.candidate,
        "user_prompt": job.user_text,
        "judge_model": settings.model_id,
        "reasoning_effort": settings.reasoning_effort,
        "prompt_cache_key": settings.prompt_cache_key,
    }


def response_index(run_dir: Path) -> dict[tuple, dict]:
    """(variant, sample_id, model) -> latest SEAT response row."""
    return {
        (row["variant"], row["sample_id"], row["model_key"]): row
        for row in latest_rows(run_dir / "responses.jsonl").values()
        if row["task"] == "seat"
    }


def plan_judge_jobs(ctx: RunContext, settings: JudgeSettings, models=None, limit=None):
    responses = response_index(ctx.run_dir)
    chosen = models or list(ctx.specs)
    unknown = sorted(set(chosen) - set(ctx.specs))
    if unknown:
        raise ValueError(f"Unknown models {unknown}; run has {sorted(ctx.specs)}.")
    jobs, skipped = [], []
    for variant in settings.variants:
        samples = ctx.samples.get(("seat", variant))
        if samples is None:
            raise ValueError(f"Run {ctx.run_id} has no SEAT {variant} samples.")
        answered = [s for s in samples if any((variant, s.sample_id, m) in responses for m in chosen)]
        for sample in answered[:limit] if limit else answered:
            for model in chosen:  # item-major: every model's candidate for this item, then the next item
                row = responses.get((variant, sample.sample_id, model))
                if row is None:
                    continue
                candidate = candidate_text(row)
                source = sample.meta["source_text"]
                job = JudgeJob(variant, sample.sample_id, sample.order, model, row["config_hash"], source,
                               sample.reference, candidate, settings.render_user(source, sample.reference, candidate),
                               settings.judge_hash)
                (jobs if candidate else skipped).append(job)
    return jobs, skipped


def needs_judgment(existing: dict | None, job: JudgeJob, retry_failed: bool) -> bool:
    if existing is None or existing["status"] in {"error", "skipped_no_candidate"}:
        return True
    if existing.get("candidate") != job.candidate or existing.get("source_config_hash") != job.source_config_hash:
        return True
    return retry_failed and existing["status"] != "ok"


def judge_dir(run_dir: Path, judge_id: str) -> Path:
    return run_dir / "judge" / judge_id


def latest_judgments(path: Path) -> dict[tuple, dict]:
    rows = {}
    if path.exists():
        for row in read_jsonl(path):
            rows[judgment_key(row)] = row
    return rows


def compatible_judge(directory: Path) -> bool:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("schema") != GRADE_FORMAT:
        log(f"Skipping unsupported judge schema in {directory} (missing or incompatible rubric).")
        return False
    return True


def validate_judgment_row(row: dict, path: Path, line: int) -> None:
    try:
        for key in ("variant", "sample_id", "candidate_model", "judge_hash", "status", "source_config_hash",
                    "candidate", "source", "reference", "order"):
            if key not in row:
                raise ValueError(f"missing {key}")
        for key in ("variant", "sample_id", "candidate_model", "judge_hash", "status", "source_config_hash", "candidate", "source", "reference"):
            if not isinstance(row[key], str):
                raise ValueError(f"{key} must be a string")
        if type(row["order"]) is not int:
            raise ValueError("order must be an integer")
        if row["status"] == "ok":
            grade = validate_grade(row["grade"])
            if not isinstance(row["scores"], dict):
                raise ValueError("scores must be an object")
            if type(row["offensive_caricature"]) is not bool:
                raise ValueError("offensive_caricature must be a boolean")
            if any(type(row["scores"].get(name)) is not int for name in JUDGE_DIMENSIONS):
                raise ValueError("scores must be integers")
            if row["scores"] != {name: grade[name]["score"] for name in JUDGE_DIMENSIONS}:
                raise ValueError("scores disagree with grade")
            if row["offensive_caricature"] != grade["offensive_caricature"]:
                raise ValueError("offensive_caricature disagrees with grade")
            spans = row["ungrounded_spans"]
            if not isinstance(spans, dict) or set(spans) - set(JUDGE_DIMENSIONS) or any(
                    not isinstance(v, list) or any(not isinstance(text, str) for text in v) for v in spans.values()):
                raise ValueError("invalid ungrounded_spans")
            grounded = row["evidence_grounded"]
            if set(grounded) != set(JUDGE_DIMENSIONS) or any(type(v) is not bool for v in grounded.values()):
                raise ValueError("invalid evidence_grounded")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid supported judgment at {path}:{line}: {exc}") from exc


def current_judgments(run_dir: Path) -> dict[str, dict[tuple, dict]]:
    """judge_id -> (variant, sample_id, model) -> latest judgment whose candidate is still current."""
    responses = response_index(run_dir)
    out = {}
    root = run_dir / "judge"
    for path in sorted(root.glob("*/judgments.jsonl")) if root.exists() else []:
        if not compatible_judge(path.parent):
            continue
        for line, row in enumerate(read_jsonl(path), 1):
            validate_judgment_row(row, path, line)
        rows = {}
        for row in latest_judgments(path).values():
            key = (row["variant"], row["sample_id"], row["candidate_model"])
            if judgment_is_current(row, responses.get(key)):
                rows[key] = row
        if rows:
            out[path.parent.name] = rows
    from singlish.eval.sync_judge import combined_rows
    consumed = set()
    for path in sorted(root.glob("*/manifest.json")) if root.exists() else []:
        manifest = json.loads(path.read_text())
        if manifest.get("batch_sources"):
            out[path.parent.name] = combined_rows(run_dir, path.parent, out.get(path.parent.name, {}), manifest)
            consumed.update(source["source_judge_id"] for source in manifest["batch_sources"])
    for source_id in consumed:
        out.pop(source_id, None)
    return out


def project_judge_cost(pending: list[JudgeJob], history: Iterable[dict], settings: JudgeSettings) -> tuple[float, str]:
    observed = [r["cost_usd"] for r in history if r.get("status") == "ok" and r.get("cost_usd")]
    if observed:
        return len(pending) * sum(observed) / len(observed), f"observed mean of {len(observed)} judgments"
    # About 4 characters per token; system prefix cached after the first call; ~700 output tokens.
    per = settings.cost((len(settings.system) + 600) // 4, len(settings.system) // 4, 700)
    return len(pending) * per, "estimate (no judgments yet)"


def run_judge(args, cfg: dict, *, client=None, sleep=asyncio.sleep) -> dict:
    settings = judge_settings(cfg)
    from singlish.eval.sync_judge import run_sync_judge
    return run_sync_judge(args, cfg, settings, client=client, sleep=sleep)


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = rankdata(x), rankdata(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else None


def bootstrap_mean_ci(values: list[float], resamples: int, seed: int) -> tuple[float, float]:
    import numpy as np

    data = np.asarray(values, dtype=float)
    means = data[bootstrap_indices(len(data), resamples, seed)].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cost_totals(rows) -> dict:
    rows = [r for r in rows if r.get("status") != "skipped_no_candidate"]
    unknown = sum(r.get("cost_usd") is None for r in rows)
    standard_unknown = sum(r.get("standard_equivalent_usd") is None for r in rows)
    unrecorded = sum(max(r.get("attempts", 1) - 1, 0) for r in rows)
    return {"attempts": len(rows), "estimated_spend_usd": sum(r["cost_usd"] for r in rows if r.get("cost_usd") is not None),
            "unknown_billing_attempts": unknown, "unrecorded_retry_attempts": unrecorded,
            "estimate_complete": unknown == 0 and unrecorded == 0,
            "standard_equivalent_usd": sum(r["standard_equivalent_usd"] for r in rows if r.get("standard_equivalent_usd") is not None),
            "standard_estimate_complete": standard_unknown == 0 and unrecorded == 0,
            "cost_policies": sorted({r.get("cost_policy", "historical-recorded-estimate") for r in rows})}


def attach_judge_accounting(run_dir: Path, summary: dict) -> None:
    from singlish.eval import batch_judge as bj
    from singlish.eval.sync_judge import combined_accounting, normal_attempts

    manifests = {p.parent.name: json.loads(p.read_text()) for p in (run_dir / "judge").glob("*/manifest.json")}
    consumed = {source["source_judge_id"] for manifest in manifests.values() for source in manifest.get("batch_sources", [])}
    views = current_judgments(run_dir)
    for directory in sorted((run_dir / "judge").glob("*")):
        if not directory.is_dir() or directory.name in consumed:
            continue
        manifest = manifests.get(directory.name, {})
        is_batch = (directory / "batch").exists()
        path = directory / "attempts.jsonl"
        attempts = list(read_jsonl(path)) if is_batch and path.exists() else normal_attempts(directory) if not is_batch else []
        if not is_batch and not attempts and not manifest.get("batch_sources"):
            continue
        result = summary.setdefault("judge", {}).setdefault(directory.name, {"judge_id": directory.name, "variants": {}})
        result["accounting"] = bj.accounting(directory) if is_batch else combined_accounting(run_dir, directory, manifest)
        if is_batch:
            result["batch"] = result["accounting"]
        groups = {(r["variant"], r["candidate_model"]) for r in attempts}
        if is_batch:
            groups.update((i["row"]["variant"], i["row"]["candidate_model"]) for _, _, mapping in bj.states(directory) for i in mapping.values())
        for source in manifest.get("batch_sources", []):
            groups.update((m["variant"], m["candidate_model"]) for m in source["members"])
        result["attempt_cost_by_variant_model"] = {}
        for variant, model in sorted(groups):
            totals = bj.accounting(directory, variant, model) if is_batch else combined_accounting(run_dir, directory, manifest, variant, model)
            result["attempt_cost_by_variant_model"].setdefault(variant, {})[model] = totals
        if manifest.get("batch_sources"):
            rows = list(views.get(directory.name, {}).values())
            batch_ok = sum(r["status"] == "ok" and r["execution"] == "batch" for r in rows)
            sync_ok = sum(r["status"] == "ok" and r["execution"] == "sync" for r in rows)
            result["combined_coverage"] = {**manifest["selection"], "batch_graded": batch_ok,
                "normal_graded": sync_ok, "batch_unresolved": manifest["selection"]["batch_reserved"] - batch_ok,
                "normal_unresolved": manifest["selection"]["normal_candidates"] - sync_ok}


def score_judge(judge_id: str, judgments: dict[tuple, dict], responses: dict[tuple, dict], models: list[str],
                chrf: dict[tuple, float], seed: int, resamples: int) -> tuple[dict, list[dict]]:
    result = {"judge_id": judge_id, "variants": {}}
    per_sample = []
    for variant in sorted({key[0] for key in judgments}):
        rows = {key: row for key, row in judgments.items() if key[0] == variant}
        by_model = defaultdict(dict)
        for (_, sid, model), row in rows.items():
            by_model[model][sid] = row
        entry = {"models": {}, "comparisons": []}
        ok = {}
        for model in [m for m in models if m in by_model]:
            mine = by_model[model]
            good = {sid: r for sid, r in sorted(mine.items(), key=lambda kv: kv[1]["order"]) if r["status"] == "ok"}
            ok[model] = good
            expected = sum(1 for (v, _, m) in responses if v == variant and m == model)
            no_candidate = sum(r["status"] == "skipped_no_candidate" for r in mine.values())
            ids = list(good)
            dims = {}
            for k, name in enumerate(JUDGE_DIMENSIONS):
                values = [good[s]["scores"][name] for s in ids]
                pairs = [(v, chrf[(variant, s, model)]) for v, s in zip(values, ids) if (variant, s, model) in chrf]
                dims[name] = {
                    "mean": sum(values) / len(values) if values else None,
                    "ci95": bootstrap_mean_ci(values, resamples, seed + k) if values else (None, None),
                    "distribution": {str(s): values.count(s) for s in range(1, 6)},
                    "mean_no_candidate_as_1": (sum(values) + no_candidate) / (len(values) + no_candidate)
                    if values or no_candidate else None,
                    "evidence_grounded_rate": sum(good[s]["evidence_grounded"][name] for s in ids) / len(ids) if ids else None,
                    "spearman_vs_chrf": spearman([p[0] for p in pairs], [p[1] for p in pairs]),
                }
            judged = [r for r in mine.values() if r["status"] != "skipped_no_candidate"]
            entry["models"][model] = {
                "n": len(ids),
                "expected": expected,
                "no_candidate": no_candidate,
                "judge_failed": sum(r["status"] not in {"ok", "skipped_no_candidate", "pending_batch"} for r in mine.values()),
                "judge_pending": sum(r["status"] == "pending_batch" for r in mine.values()),
                "dimensions": dims,
                "offensive_caricature_rate": sum(good[s]["offensive_caricature"] for s in ids) / len(ids) if ids else None,
                "perf": perf_stats(judged) if judged else perf_stats([]),
                "latest_judgment_cost": cost_totals(judged),
            }
            for sid, row in mine.items():
                scores = row.get("scores") or {}
                missing = row.get("ungrounded_spans") or {}
                grade = row.get("grade") or {}
                per_sample.append({
                    "task": "judge",
                    "judge_id": judge_id,
                    "source_judge_id": row.get("source_judge_id", row.get("judge_id")),
                    "execution": row.get("execution", "sync"),
                    "batch_id": row.get("batch_id"),
                    "provider_request_id": row.get("provider_request_id"),
                    "variant": variant,
                    "sample_id": sid,
                    "model_key": model,
                    "status": row["status"],
                    **{name: scores.get(name) for name in JUDGE_DIMENSIONS},
                    "judge_mean": sum(scores.values()) / len(scores) if scores else None,
                    "offensive_caricature": row.get("offensive_caricature"),
                    "ungrounded": "; ".join(f"{d}: {s}" for d, spans in missing.items() for s in spans),
                    "chrf": chrf.get((variant, sid, model)),
                    "source_text": row["source"],
                    "reference": row["reference"],
                    "hypothesis": row["candidate"],
                    "meaning_reasoning": (grade.get("meaning_fidelity") or {}).get("reasoning", ""),
                    "naturalness_reasoning": (grade.get("naturalness") or {}).get("reasoning", ""),
                })
        for first, second in itertools.combinations([m for m in models if m in ok], 2):
            shared = [s for s in ok[first] if s in ok[second]]
            if not shared:
                continue
            comparison = {"a": first, "b": second, "n": len(shared), "dimensions": {}}
            for k, name in enumerate(JUDGE_DIMENSIONS):
                diffs = [ok[second][s]["scores"][name] - ok[first][s]["scores"][name] for s in shared]
                wins_b, wins_a = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
                comparison["dimensions"][name] = {
                    "diff_b_minus_a": sum(diffs) / len(diffs),
                    "ci95": bootstrap_mean_ci(diffs, resamples, seed + 100 + k),
                    "wins_a": wins_a,
                    "wins_b": wins_b,
                    "ties": len(diffs) - wins_a - wins_b,
                    "p_sign": mcnemar_exact(wins_a, wins_b),
                }
            entry["comparisons"].append(comparison)
        judged_rows = [r for r in rows.values() if r["status"] != "skipped_no_candidate"]
        input_tokens = sum(r.get("input_tokens") or 0 for r in judged_rows)
        entry["latest_judgment_cost"] = cost_totals(judged_rows)
        entry["cached_input_share"] = (
            round(sum(r.get("cached_tokens") or 0 for r in judged_rows) / input_tokens, 4) if input_tokens else None
        )
        entry["judge_models"] = sorted({str(r.get("response_model")) for r in judged_rows if r.get("response_model")})
        result["variants"][variant] = entry
    return result, per_sample


# --------------------------------------------------------------------------- report

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def run_report(args, cfg: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    run_dir = PROJECT_ROOT / cfg["output_root"] / args.run_id
    summary_path = run_dir / "scores" / SCORING_VERSION / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"No scores at {summary_path}; run score first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    per = pd.DataFrame(list(read_jsonl(run_dir / "scores" / SCORING_VERSION / "per_sample.jsonl")))
    models = summary["models"]
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    fig_dir = summary_path.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", rc={"grid.color": "#e6e6e6", "axes.edgecolor": "#bdbdbd"})
    figures = []

    def save(fig, name, caption):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=150)
        plt.close(fig)
        figures.append((name, caption))

    def label_bars(ax, fmt="{:.1f}"):
        for container in ax.containers:
            if hasattr(container, "patches"):
                ax.bar_label(container, fmt=fmt, padding=3, fontsize=8, color="#333333")

    translation_label = summary.get("dataset_label", "SEAT")
    seat = per[per.task == "seat"] if not per.empty else per
    mmlu = per[per.task == "global_mmlu"].copy() if not per.empty else per
    if len(mmlu):
        mmlu["correct"] = mmlu["correct"].astype(bool)
    if len(seat):
        variants = list(summary["seat"])
        fig, axes = plt.subplots(1, len(variants), figsize=(6 * len(variants), 4), squeeze=False)
        for ax, variant in zip(axes[0], variants):
            sns.histplot(
                data=seat[seat.variant == variant], x="chrf", hue="model_key", hue_order=models, palette=colors,
                bins=20, binrange=(0, 100), element="step", fill=False, linewidth=2, ax=ax,
            )
            ax.set(title=f"{translation_label} {variant}: sentence chrF++", xlabel="sentence chrF++", ylabel="samples")
            retitle_legend(ax)
        save(fig, "seat_chrf_hist.png", "Distribution of sentence-level chrF++ per model (headline is corpus-level).")

        pairs = [(v, c) for v in variants for c in summary["seat"][v]["comparisons"]]
        if pairs:
            fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 4), squeeze=False)
            for ax, (variant, comp) in zip(axes[0], pairs):
                sub = seat[seat.variant == variant].pivot_table(index="sample_id", columns="model_key", values="chrf")
                diff = (sub[comp["b"]] - sub[comp["a"]]).dropna()
                sns.histplot(diff, bins=30, color="#8c8c8c", ax=ax)
                ax.axvline(0, color="#333333", linewidth=1)
                ax.set(title=f"{translation_label} {variant}: {comp['b']} − {comp['a']}", xlabel="sentence chrF++ difference", ylabel="samples")
            save(fig, "seat_chrf_diff_hist.png", "Per-sample chrF++ difference; mass right of zero favours the second model.")

        bars = []
        for variant, result in summary["seat"].items():
            for model, entry in result["models"].items():
                for metric, label in (("chrf", "cased"), ("chrf_lower", "lowercased")):
                    lo, hi = entry[f"{metric}_ci95"]
                    bars.append({"variant": variant, "model": model, "metric": label, "value": entry[metric], "lo": lo, "hi": hi})
        frame = pd.DataFrame(bars)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, label in zip(axes, ("cased", "lowercased")):
            sub = frame[frame.metric == label]
            sns.barplot(data=sub, x="variant", y="value", hue="model", hue_order=models, palette=colors, ax=ax, errorbar=None)
            ax.set(title=f"Corpus chrF++ ({label}) with 95% bootstrap CI", xlabel="", ylabel="chrF++")
            grouped_error_bars(ax, sub, models, list(summary["seat"]))
            sns.move_legend(ax, "upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(models), title=None, frameon=False)
        save(fig, "seat_corpus_chrf.png", "Headline corpus chrF++ per direction.")

    judge_figures(summary, models, colors, save)

    mmlu_summary = summary["global_mmlu"]
    if len(mmlu):
        rows = []
        for variant, entries in mmlu_summary["languages"].items():
            for model, entry in entries.items():
                lo, hi = entry["accuracy_ci95"]
                rows.append({"variant": variant, "model": model, "value": 100 * entry["accuracy"], "lo": 100 * lo, "hi": 100 * hi})
        frame = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=frame, x="variant", y="value", hue="model", hue_order=models, palette=colors, ax=ax, errorbar=None)
        ax.set(title="Global-MMLU accuracy with 95% Wilson CI", xlabel="language", ylabel="accuracy (%)")
        grouped_error_bars(ax, frame, models, list(mmlu_summary["languages"]))
        sns.move_legend(ax, "upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(models), title=None, frameon=False)
        save(fig, "mmlu_accuracy.png", "Accuracy per language on identical questions.")

        heat = mmlu.groupby(["subject_category", "model_key", "variant"])["correct"].mean().mul(100).unstack(["model_key", "variant"])
        fig, ax = plt.subplots(figsize=(1.4 * heat.shape[1] + 3, 0.6 * heat.shape[0] + 2))
        sns.heatmap(heat, annot=True, fmt=".0f", cmap=sns.light_palette("#1757ac", as_cmap=True), vmin=0, vmax=100,
                    linewidths=2, linecolor="white", cbar_kws={"label": "accuracy (%)"}, ax=ax)
        ax.set(title="Global-MMLU accuracy by subject category", xlabel="model / language", ylabel="")
        ax.tick_params(axis="y", rotation=0)
        save(fig, "mmlu_category_heatmap.png", "Small cells (few questions) are noisy; see counts in the table.")

        cross = mmlu_summary.get("cross_lingual", {})
        if cross:
            frame = pd.DataFrame(
                [{"model": m, "measure": k, "value": 100 * e[k]} for m, e in cross.items() for k in ("consistency", "all_correct")]
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=frame, x="measure", y="value", hue="model", hue_order=[m for m in models if m in cross],
                        palette=colors, ax=ax, errorbar=None)
            label_bars(ax)
            retitle_legend(ax)
            ax.set(title="Cross-lingual agreement on the same questions", xlabel="", ylabel="% of questions", ylim=(0, 112))
            save(fig, "mmlu_consistency.png", "Consistency: same answer in every language. All correct: right in every language.")

    if not per.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        for ax, column, label in zip(
            axes, ("latency_s", "completion_tokens", "reasoning_tokens"), ("latency (s)", "completion tokens", "reasoning tokens")
        ):
            data = per.dropna(subset=[column])
            if len(data):
                sns.histplot(data=data, x=column, hue="model_key", hue_order=models, palette=colors, bins=30,
                             element="step", fill=False, linewidth=2, ax=ax)
            ax.set(title=label, xlabel=label, ylabel="calls")
            retitle_legend(ax)
        save(fig, "cost_latency_hist.png", "Per-call latency and token usage across all tasks.")

        # chrF++ and accuracy are different measures, so each gets its own panel and axis.
        panels = [(task, metric, label) for task, metric, label in
                  (("seat", "chrf", "corpus chrF++"), ("global_mmlu", "accuracy", "accuracy (%)"))
                  if any(r["task"] == task for r in summary_rows(summary))]
        if panels:
            fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.5), squeeze=False)
            for ax, (task, metric, label) in zip(axes[0], panels):
                frame = pd.DataFrame([
                    {"model": r["model"], "variant": r["variant"], "cost": r["cost_per_1k_usd"], "score": r["value"]}
                    for r in summary_rows(summary) if r["task"] == task and r["metric"] == metric and r["cost_per_1k_usd"]
                ])
                if frame.empty:
                    continue
                sns.scatterplot(data=frame, x="cost", y="score", hue="model", hue_order=models, palette=colors, s=90,
                                edgecolor="white", linewidth=2, ax=ax)
                for k, (_, p) in enumerate(frame.sort_values(["model", "score"]).iterrows()):
                    ax.annotate(p["variant"], (p["cost"], p["score"]), textcoords="offset points",
                                xytext=(7, -12 + 12 * (k % 3)), fontsize=8, color="#333333")
                ax.set(xscale="log", title=f"{task}: {label} vs cost", xlabel="USD per 1k calls (log)", ylabel=label)
                ax.margins(x=0.25, y=0.15)
                sns.move_legend(ax, "lower right", title="model", frameon=False)
            save(fig, "cost_vs_score.png", "Each point is one model on one task variant.")

    report = render_report(summary, per, figures)
    path = summary_path.parent / "report.md"
    path.write_text(report, encoding="utf-8")
    log(f"Wrote {path} and {len(figures)} figures")
    return path


def grouped_error_bars(ax, frame, models, order, fmt: str = "{:.1f}", top: float | None = None) -> None:
    present = [m for m in models if m in set(frame["model"])]
    width = 0.8 / max(len(present), 1)
    for i, model in enumerate(present):
        for _, row in frame[frame.model == model].iterrows():
            x = order.index(row["variant"]) - 0.4 + width * (i + 0.5)
            ax.errorbar(x, row["value"], yerr=[[row["value"] - row["lo"]], [row["hi"] - row["value"]]],
                        fmt="none", ecolor="#333333", elinewidth=1, capsize=3)
            # Value label sits above the CI cap so it never collides with the error bar.
            ax.annotate(fmt.format(row["value"]), (x, row["hi"]), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8, color="#333333")
    ax.set_ylim(0, top if top is not None else max(105, float(frame["hi"].max()) + 8))


SCORE_RAMP = ["#d6e6f9", "#9ec4ef", "#5f9fe3", "#2f6fc2", "#173f7a"]  # one hue, light (1) to dark (5)


def judge_figures(summary: dict, models: list[str], colors: dict, save) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    for judge_id, result in summary.get("judge", {}).items():
        for variant, entry in result["variants"].items():
            present = [m for m in models if m in entry["models"]]
            frame = pd.DataFrame([
                {"variant": name, "model": m, "value": d["mean"], "lo": d["ci95"][0], "hi": d["ci95"][1]}
                for m in present for name, d in entry["models"][m]["dimensions"].items() if d["mean"] is not None
            ])
            if frame.empty:
                continue
            fig, ax = plt.subplots(figsize=(9, 4.2))
            sns.barplot(data=frame, x="variant", y="value", hue="model", hue_order=present, palette=colors,
                        order=list(JUDGE_DIMENSIONS), ax=ax, errorbar=None)
            grouped_error_bars(ax, frame, present, list(JUDGE_DIMENSIONS), fmt="{:.2f}", top=5.6)
            ax.set(title=f"Judge {judge_id}: mean score with 95% bootstrap CI ({variant})", xlabel="", ylabel="score (1–5)")
            sns.move_legend(ax, "upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(present), title=None, frameon=False)
            save(fig, f"judge_{judge_id}_{variant}_means.png", f"Judge {judge_id}: mean rubric score per dimension.")

            fig, axes = plt.subplots(len(JUDGE_DIMENSIONS), 1, figsize=(9, 1.0 + 0.55 * len(present) * len(JUDGE_DIMENSIONS)),
                                     sharex=True, squeeze=False)
            for ax, name in zip(axes[:, 0], JUDGE_DIMENSIONS):
                for y, model in enumerate(present):
                    dist = entry["models"][model]["dimensions"][name]["distribution"]
                    total = sum(dist.values()) or 1
                    left = 0.0
                    for score in range(1, 6):
                        share = 100 * dist[str(score)] / total
                        if share:
                            ax.barh(y, share, left=left, color=SCORE_RAMP[score - 1], edgecolor="white", linewidth=2,
                                    height=0.7)
                            if share >= 8:
                                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=7,
                                        color="#ffffff" if score >= 4 else "#1a1a1a")
                        left += share
                ax.set_yticks(range(len(present)), present)
                ax.invert_yaxis()  # first model on top, matching the legend order elsewhere
                ax.set_title(name, fontsize=10, loc="left")
                ax.set_xlim(0, 100)
                ax.grid(False)
            from matplotlib.patches import Patch

            axes[-1, 0].set_xlabel("% of judged candidates")
            # A fixed 1–5 key, attached to the last axes so tight_layout reserves room below the label.
            axes[-1, 0].legend([Patch(facecolor=c, edgecolor="white") for c in SCORE_RAMP],
                               [f"score {s}" for s in range(1, 6)], loc="upper center", bbox_to_anchor=(0.5, -0.55),
                               ncol=5, frameon=False)
            save(fig, f"judge_{judge_id}_{variant}_distribution.png",
                 f"Judge {judge_id}: share of candidates at each score (darker is better).")


def retitle_legend(ax, title: str = "model") -> None:
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title(title)


def md_table(headers: list[str], rows: list[list]) -> str:
    def cell(value):
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value).replace("|", "\\|").replace("\n", " ⏎ ")

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def render_report(summary: dict, per, figures: list) -> str:
    out = [f"# Multilingual benchmark report: `{summary['run_id']}`", ""]
    out += ["## Headline", "", md_table(
        ["task", "variant", "model", "metric", "value", "95% CI", "n", "$ known estimate", "cost scope", "complete estimate", "$ / 1k", "p50 latency s"],
        [
            [r["task"], r["variant"], r["model"], r["metric"], r["value"],
             "" if r["ci95_low"] is None else f"{r['ci95_low']:.2f}–{r['ci95_high']:.2f}",
             r["n"], f"{r['cost_usd']:.4f}", r["cost_scope"], r["cost_estimate_complete"], "" if r["cost_per_1k_usd"] is None else f"{r['cost_per_1k_usd']:.3f}",
             r["latency_p50_s"]]
            for r in summary_rows(summary)
        ],
    ), ""]
    comparisons = []
    for variant, result in summary["seat"].items():
        for c in result["comparisons"]:
            for metric in ("chrf", "chrf_lower"):
                d = c[metric]
                comparisons.append(["seat", variant, f"{c['b']} − {c['a']}", metric, d["diff_b_minus_a"],
                                    f"{d['ci95'][0]:.2f}–{d['ci95'][1]:.2f}", f"{d['p_bootstrap']:.3f} (bootstrap)", c["n"]])
    for variant, items in summary["global_mmlu"].get("comparisons", {}).items():
        for c in items:
            if c["diff_b_minus_a"] is not None:
                comparisons.append(["global_mmlu", variant, f"{c['b']} − {c['a']}", "accuracy (pp)", 100 * c["diff_b_minus_a"],
                                    f"only {c['a']}: {c['only_a_correct']}, only {c['b']}: {c['only_b_correct']}",
                                    f"{c['p_mcnemar']:.3f} (McNemar)", c["n"]])
    for judge_id, result in summary.get("judge", {}).items():
        for variant, entry in result["variants"].items():
            for c in entry["comparisons"]:
                for name, d in c["dimensions"].items():
                    comparisons.append([f"judge {judge_id}", variant, f"{c['b']} − {c['a']}", name, d["diff_b_minus_a"],
                                        f"{d['ci95'][0]:.2f}–{d['ci95'][1]:.2f}; wins {c['a']} {d['wins_a']}, "
                                        f"{c['b']} {d['wins_b']}, ties {d['ties']}", f"{d['p_sign']:.3f} (sign)", c["n"]])
    if comparisons:
        out += ["## Paired comparisons", "", md_table(["task", "variant", "difference", "metric", "value", "interval / discordant", "p", "n"], comparisons), ""]
    out += judge_tables(summary)
    cross = summary["global_mmlu"].get("cross_lingual", {})
    if cross:
        rows = []
        for model, e in cross.items():
            gaps = ", ".join(f"{v}: {100 * g:+.1f}pp" for v, g in e.get("gap_vs_en", {}).items())
            lost = ", ".join(f"{v}: {n}" for v, n in e.get("en_correct_other_wrong", {}).items())
            rows.append([model, e["n"], 100 * e["consistency"], 100 * e["all_correct"], gaps, lost])
        out += ["## Cross-lingual (Global-MMLU)", "", md_table(
            ["model", "n", "consistency %", "all correct %", "gap vs en", "right in en, wrong in"], rows), ""]
    groups = []
    for variant, entries in summary["global_mmlu"].get("languages", {}).items():
        for model, e in entries.items():
            for name, g in e["groups"].items():
                groups.append([variant, model, name, 100 * g["accuracy"], g["n"]])
    if groups:
        out += ["### Accuracy by group", "", md_table(["language", "model", "group", "accuracy %", "n"], groups), ""]
    bins = [[variant, model, name, b["chrf"], b["n"]]
            for variant, result in summary["seat"].items()
            for model, e in result["models"].items()
            for name, b in e.get("by_length_bin", {}).items()]
    if bins:
        out += ["### SEAT chrF++ by English length bin", "", md_table(["variant", "model", "length bin", "chrF++", "n"], bins), ""]
    perf = []
    for task in ("seat", "global_mmlu"):
        section = summary[task] if task == "seat" else summary[task].get("languages", {})
        for variant, result in section.items():
            entries = result["models"] if task == "seat" else result
            for model, e in entries.items():
                p = e["perf"]
                perf.append([task, variant, model, p["calls"], json.dumps(p["status"]), p["completion_tokens_mean"] or 0.0,
                             p["reasoning_tokens_mean"] or 0.0, p["latency_mean_s"] or 0.0, p["latency_p95_s"] or 0.0,
                             f"{p['reported_cost_coverage']:.0%}", json.dumps(p["providers"])])
    if perf:
        out += ["## Calls, tokens, latency", "", md_table(
            ["task", "variant", "model", "calls", "status", "completion tok", "reasoning tok", "latency mean s", "latency p95 s", "reported cost", "x-inference-provider"],
            perf), ""]
    coverage = [[k, v["expected"], v["scored"]] for k, v in summary.get("coverage", {}).items() if v["scored"] < v["expected"]]
    if coverage:
        out += ["## Coverage shortfall", "", "These cells were not fully run (pilot limit, budget cap, or errors):", "",
                md_table(["task/variant/model", "expected", "scored"], coverage), ""]
    if figures:
        out += ["## Figures", ""]
        for name, caption in figures:
            out += [f"![{caption}](figures/{name})", "", f"*{caption}*", ""]
    out += qualitative_section(summary, per)
    out += [
        "## Caveats",
        "",
        "- SEAT references are often literal or lowercase (for example \"sia\" → \"goodness\"), so fluent, correctly "
        "capitalised output can score lower; the lowercased column isolates the casing effect.",
        "- en2sg chrF++ compares against a single informal reference while many Singlish renderings are valid; treat it as a weak signal.",
        "- Data and prompts come from the published external_eval set (see the run manifest for its release, path and "
        "checksums): SEAT en2sg is a length-stratified sample with duplicate English rows dropped, and Global-MMLU zh/ms "
        "share one subject-stratified question sample with misaligned IDs excluded. Rows line up with the offline vLLM checkpoint evals.",
        "- Reasoning effort follows the eval set per dataset (see `reasoning_effort` in the run manifest) unless overridden.",
        "- SEAT rows flagged `ref_equals_src` (reference identical to the English source) are kept; `chrf_unflagged` drops them.",
        "- Global-MMLU primary accuracy uses lenient extraction, including complete repeated-letter answers (DD → D). Strict accuracy requires a single bare letter.",
        "- Global-MMLU categories with few questions are noisy; there is no English control, so cross-lingual results are zh-vs-ms consistency only.",
        "- Temperature is 0 but providers may not be deterministic (Fireworks lists no seed).",
        *([
            "- Judge scores come from one LLM judge call per candidate (k=1, five in-prompt calibration examples) with a fixed "
            "casual context for every SEAT row; read paired differences, not absolute levels. Candidates with no usable "
            "output are not judged (`mean_no_candidate_as_1` scores them 1). On `seat_judge` rows the cost columns are "
            "known estimates for latest current judgments; cumulative attempt spend and uncertainty are reported separately.",
        ] if summary.get("judge") else []),
        "",
    ]
    text = "\n".join(out)
    if summary.get("dataset_label"):
        start = text.index("## Caveats")
        text = text[:start].replace("SEAT", summary["dataset_label"]) + (
            "## Caveats\n\n"
            "- References are synthetic distillation answers, including Kimi-generated targets; they are not human SEAT references.\n"
            "- Original requested registers and feature instructions are audit metadata; the frozen prompt asks for generic colloquial Singlish.\n"
            "- Only exact normalized source overlaps were screened; this is not semantic decontamination.\n"
            "- A single reference and one judge assessment per candidate are imperfect measures; consult coverage and failures.\n"
        )
    return text


def judge_tables(summary: dict) -> list[str]:
    out = []
    for judge_id, result in summary.get("judge", {}).items():
        if coverage := result.get("combined_coverage"):
            out += [f"## Combined Sol coverage `{judge_id}`", "",
                    f"Batch grades {coverage['batch_graded']}/{coverage['batch_reserved']}; "
                    f"normal API grades {coverage['normal_graded']}/{coverage['normal_candidates']}; "
                    f"unresolved {coverage['batch_unresolved'] + coverage['normal_unresolved']}.", ""]
        if totals := result.get("accounting"):
            heading = "Batch execution and accounting" if "batch" in result else "Judge accounting"
            out += [f"## {heading} `{judge_id}`", "", accounting_text(totals), "",
                    totals.get("history_note", "Batch rates are 50% lower than Standard for identical usage."), ""]
            if breakdown := totals.get("by_execution"):
                out += [md_table(["execution", "attempts", "estimated USD", "unknown billing"],
                    [[mode, t["attempts"], t["estimated_spend_usd"], t["unknown_billing_attempts"]] for mode, t in breakdown.items()]), ""]
            if "batch" in result:
                out += [f"Completed grades {totals['completed_grades']}/{totals['requests']}; "
                        f"unresolved requests {totals['unresolved_requests']}; active {totals['active_requests']}.", ""]
            cost_rows = [[v, m, t["attempts"], t["estimated_spend_usd"], t["unknown_billing_attempts"], t["estimate_complete"]]
                         for v, models in result["attempt_cost_by_variant_model"].items() for m, t in models.items()]
            out += [md_table(["variant", "model", "all attempts", "known estimated USD", "unknown billing", "complete estimate"], cost_rows), ""]
        for variant, entry in result["variants"].items():
            rows = []
            for model, e in entry["models"].items():
                for name, d in e["dimensions"].items():
                    rows.append([
                        model, name, "" if d["mean"] is None else d["mean"],
                        "" if d["ci95"][0] is None else f"{d['ci95'][0]:.2f}–{d['ci95'][1]:.2f}",
                        "" if d["mean_no_candidate_as_1"] is None else d["mean_no_candidate_as_1"],
                        " ".join(f"{s}:{n}" for s, n in d["distribution"].items()),
                        "" if d["evidence_grounded_rate"] is None else f"{d['evidence_grounded_rate']:.0%}",
                        "" if d["spearman_vs_chrf"] is None else d["spearman_vs_chrf"],
                    ])
            out += [f"## LLM judge `{judge_id}` (SEAT {variant})", "",
                    f"Judge model: {', '.join(entry['judge_models']) or 'n/a'}; judge latest-judgment known estimate ${entry['latest_judgment_cost']['estimated_spend_usd']:.4f}; "
                    f"unknown billing {entry['latest_judgment_cost']['unknown_billing_attempts']}; cached input share {entry['cached_input_share'] if entry['cached_input_share'] is not None else 'n/a'}.", "",
                    md_table(["model", "dimension", "mean", "95% CI", "mean (no candidate = 1)", "distribution 1–5",
                              "evidence grounded", "Spearman ρ vs chrF++"], rows), "",
                    md_table(["model", "judged", "expected", "no candidate", "judge failed", "offensive caricature"],
                             [[m, e["n"], e["expected"], e["no_candidate"], e["judge_failed"],
                               "" if e["offensive_caricature_rate"] is None else f"{e['offensive_caricature_rate']:.1%}"]
                              for m, e in entry["models"].items()]), ""]
    return out


def judge_qualitative(per) -> list[str]:
    if per.empty or "judge_id" not in per or not (per.task == "judge").any():
        return []
    out = []
    judged = per[per.task == "judge"]
    for (judge_id, variant), sub in judged.groupby(["judge_id", "variant"]):
        ok = sub[sub.status == "ok"].copy()
        out += [f"### Judge `{judge_id}` ({variant}): lowest meaning fidelity", ""]
        rows = []
        for model, mine in ok.groupby("model_key"):
            for r in mine.nsmallest(5, ["meaning_fidelity", "judge_mean"]).itertuples():
                rows.append([model, r.sample_id, r.source_text, r.reference, r.hypothesis,
                             f"{r.meaning_fidelity:.0f}/{r.naturalness:.0f}/{r.register:.0f}/{r.fluency:.0f}",
                             r.meaning_reasoning[:200]])
        out += [md_table(["model", "sample", "source", "reference", "candidate", "M/A/R/F", "meaning reasoning"], rows), ""]
        scored = ok.dropna(subset=["chrf"]).copy()
        if len(scored):
            scored["gap"] = (scored.judge_mean - 1) / 4 - scored.chrf / 100
            rows = [[r.model_key, r.sample_id, r.reference, r.hypothesis, r.judge_mean, r.chrf, r.naturalness_reasoning[:160]]
                    for r in pd_order(scored, "gap").itertuples()]
            out += [f"### Judge `{judge_id}` ({variant}): judge and chrF++ disagree most", "",
                    "Top rows: the judge rates highly what chrF++ scores low (valid alternatives to the reference); "
                    "bottom rows: the reverse.", "",
                    md_table(["model", "sample", "reference", "candidate", "judge mean", "chrF++", "naturalness reasoning"], rows), ""]
        flagged = ok[ok.offensive_caricature == True]  # noqa: E712
        if len(flagged):
            out += [f"### Judge `{judge_id}` ({variant}): offensive caricature flags", "", md_table(
                ["model", "sample", "source", "candidate"],
                [[r.model_key, r.sample_id, r.source_text, r.hypothesis] for r in flagged.head(20).itertuples()]), ""]
        ungrounded = ok[ok.ungrounded.astype(str).str.len() > 0]
        if len(ungrounded):
            out += [f"### Judge `{judge_id}` ({variant}): evidence not found in the candidate", "", md_table(
                ["model", "sample", "candidate", "ungrounded spans"],
                [[r.model_key, r.sample_id, r.hypothesis, r.ungrounded[:200]] for r in ungrounded.head(10).itertuples()]), ""]
    return out


def pd_order(frame, column: str, top: int = 8, bottom: int = 4):
    import pandas as pd

    ranked = frame.sort_values(column, ascending=False)
    if len(ranked) <= top + bottom:
        return ranked
    return pd.concat([ranked.head(top), ranked.tail(bottom)])


def qualitative_section(summary: dict, per) -> list[str]:
    out = ["## Qualitative analysis", ""]
    if per.empty:
        return out
    seat = per[per.task == "seat"]
    for variant in summary["seat"]:
        sub = seat[seat.variant == variant]
        tags = Counter((m, t) for m, ts in zip(sub.model_key, sub.tags) for t in ts)
        if tags:
            out += [f"### SEAT {variant}: failure tags", "", md_table(
                ["model", "tag", "count"], [[m, t, n] for (m, t), n in sorted(tags.items())]), ""]
        for model in summary["seat"][variant]["models"]:
            worst = sub[sub.model_key == model].nsmallest(10, "chrf")
            out += [f"#### Worst 10: {model} ({variant})", "", md_table(
                ["sample", "source", "reference", "output", "chrF++", "tags", "reasoning excerpt"],
                [[r.sample_id, r.source_text, r.reference, r.hypothesis, r.chrf, ", ".join(r.tags), r.reasoning_excerpt[:160]]
                 for r in worst.itertuples()]), ""]
        for comp in summary["seat"][variant]["comparisons"]:
            wide = sub.pivot_table(index="sample_id", columns="model_key", values="chrf").dropna()
            if comp["a"] not in wide or comp["b"] not in wide:
                continue
            gap = (wide[comp["b"]] - wide[comp["a"]]).abs().nlargest(10)
            text = sub.set_index(["sample_id", "model_key"])
            rows = []
            for sid in gap.index:
                a, b = text.loc[(sid, comp["a"])], text.loc[(sid, comp["b"])]
                rows.append([sid, a.source_text, a.reference, a.hypothesis, a.chrf, b.hypothesis, b.chrf])
            out += [f"#### Largest disagreements ({variant})", "", md_table(
                ["sample", "source", "reference", comp["a"], "chrF++", comp["b"], "chrF++"], rows), ""]
    mmlu = per[per.task == "global_mmlu"].copy()
    if len(mmlu):
        mmlu["correct"] = mmlu["correct"].astype(bool)
    for variant in summary["global_mmlu"].get("languages", {}):
        sub = mmlu[mmlu.variant == variant]
        invalid = sub[sub.prediction.isna()]
        if len(invalid):
            out += [f"### Global-MMLU {variant}: unparseable answers", "", md_table(
                ["model", "sample", "raw output"], [[r.model_key, r.sample_id, r.raw_content[:160]] for r in invalid.head(10).itertuples()]), ""]
        wide = sub.pivot_table(index="sample_id", columns="model_key", values="correct", aggfunc="first")
        if wide.shape[1] >= 2:
            disagree = wide[wide.nunique(axis=1) > 1].index[:8]
            text = sub.set_index(["sample_id", "model_key"])
            rows = []
            for sid in disagree:
                first = text.loc[sid].iloc[0]
                answers = ", ".join(f"{m}: {text.loc[(sid, m)].prediction}" for m in wide.columns if (sid, m) in text.index)
                rows.append([sid, first.subject, first.question[:160], first.reference, answers])
            if rows:
                out += [f"### Global-MMLU {variant}: model disagreements", "", md_table(
                    ["sample", "subject", "question", "gold", "answers"], rows), ""]
    cross = summary["global_mmlu"].get("cross_lingual", {})
    if cross and len(mmlu):
        wide = mmlu.pivot_table(index=["model_key", "sample_id"], columns="variant", values="correct", aggfunc="first")
        if "en" in wide.columns:
            others = [c for c in wide.columns if c != "en"]
            lost = wide[(wide["en"] == True) & (wide[others] == False).any(axis=1)]  # noqa: E712
            rows = [[m, s, ", ".join(o for o in others if wide.loc[(m, s), o] == False)] for m, s in lost.index[:15]]  # noqa: E712
            if rows:
                out += ["### Right in English, wrong in another language", "", md_table(["model", "sample", "wrong in"], rows), ""]
    return out + judge_qualitative(per)


# --------------------------------------------------------------------------- CLI


def parse_list(value: str | None) -> list[str] | None:
    return [item.strip() for item in value.split(",") if item.strip()] if value else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="multilingual_bench", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--eval-split", choices=("dev", "test"), help="Select immutable split for new runs (default dev); scoring uses the recorded split.")

    check = sub.add_parser("check", help="Validate the config (no network, no data read)")
    common(check)
    prepare = sub.add_parser("prepare", help="Verify the external_eval set (checksums, identity); no downloads")
    common(prepare)
    for name in ("infer", "pilot"):
        p = sub.add_parser(name, help="Run inference" if name == "infer" else "Run the pilot slice, then project full cost")
        common(p)
        p.add_argument("--run-id", required=True)
        p.add_argument("--tasks", type=parse_list)
        p.add_argument("--variants", type=parse_list, help="e.g. en2sg,zh,ms")
        p.add_argument("--models", type=parse_list)
        p.add_argument("--limit", type=int, help="First N samples per variant in seeded run order (zh and ms share it)")
        p.add_argument("--dry-run", action="store_true", help="Print the pending calls and projected cost only")
        p.add_argument("--retry-failed", action="store_true", help="Also re-run empty and truncated rows")
        p.add_argument("--reuse-from", help="Copy finished rows with identical config hashes from another run")
        p.add_argument("--estimate-from", help="Use another run's observed costs for --dry-run projections")
        p.add_argument("--reasoning-effort", help="Override the eval set's per-dataset effort for every model (none/low/...; 'default' omits it)")
        p.add_argument("--budget-usd", type=float, help="Override the total budget cap for this invocation")
        p.add_argument("--concurrency", type=int)
    judge = sub.add_parser("judge", help="Grade SEAT en2sg candidates of a run with the LLM judge")
    common(judge)
    judge.add_argument("--run-id", required=True, help="Benchmark run whose responses are graded")
    judge.add_argument("--judge-id", help="Judgment set name under <run>/judge/ (default: judge.prompt_cache_key)")
    judge.add_argument("--models", type=parse_list, help="Candidate models to grade (default: all in the run)")
    judge.add_argument("--limit", type=int, help="First N items per variant in frozen order")
    judge.add_argument("--dry-run", action="store_true", help="Print pending judgments and projected cost only")
    judge.add_argument("--retry-failed", action="store_true", help="Also re-run invalid and truncated judgments")
    judge.add_argument("--budget-usd", type=float, help="Override judge.budget_usd for this invocation")
    judge.add_argument("--concurrency", type=int)
    for name in ("score", "report"):
        p = sub.add_parser(name, help="Score responses offline" if name == "score" else "Render figures and report.md")
        common(p)
        p.add_argument("--run-id", required=True)
        if name == "score":
            p.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples")
    combine = sub.add_parser("combine", help="Combine scored baseline and holdout runs offline")
    common(combine)
    combine.add_argument("--base-run", required=True)
    combine.add_argument("--supplement-run", required=True)
    combine.add_argument("--report-id", required=True)
    return parser


def load_env() -> None:
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        try:
            from dotenv import load_dotenv
        except ImportError:
            return
        load_dotenv(env_file, override=False)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.eval_split:
        cfg["eval_set"] = {**cfg["eval_set"], "split": args.eval_split}
    load_env()
    if args.command == "combine":
        from singlish.eval.bench_combine import combine_runs

        print(combine_runs(args, cfg))
        return 0
    if args.command == "check":
        eval_set = benchmark_set(cfg)
        print(f"multilingual_bench — validated {cfg['experiment']}: models {list(cfg['models'])}, "
              f"eval set {eval_set.config['release']} at {eval_set.directory}, "
              f"variants {[f'{t}/{v}' for t, v in EVAL_SET_VARIANTS.values() if t in eval_set.efforts]}, efforts {eval_set.efforts}"
              + (f", judge on seat/{','.join(cfg['judge']['variants'])}" if cfg.get("judge") else ""))
        return 0
    if args.command == "prepare":
        eval_set = benchmark_set(cfg)
        manifest = eval_set.verify()
        samples = eval_set.load(manifest)
        print(json.dumps({**eval_set.describe(manifest), "variants": {f"{t}/{v}": len(items) for (t, v), items in samples.items()}},
                         indent=2, ensure_ascii=False))
        return 0
    if args.command == "pilot":
        if args.limit is None:
            args.limit = int(cfg.get("pilot", {}).get("limit_per_variant", 20))
        run_infer(args, cfg, args.config)
        print("\nProjected cost for the remaining full benchmark (from this pilot's observed costs):")
        follow = argparse.Namespace(**{**vars(args), "limit": None, "dry_run": True, "estimate_from": None, "reuse_from": None})
        run_infer(follow, cfg, args.config)
        return 0
    if args.command == "infer":
        run_infer(args, cfg, args.config)
        return 0
    if args.command == "judge":
        run_judge(args, cfg)
        return 0
    if args.command == "score":
        run_score(args, cfg)
        return 0
    if args.command == "report":
        run_report(args, cfg)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
