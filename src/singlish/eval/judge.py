"""Versioned SFT judgement, feature annotation and flag adjudication."""

from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Event
from urllib.parse import urlsplit

import requests
from jinja2 import Environment, StrictUndefined

from singlish.data.kimi import FatalRequest, RequestLimiter, retry_after


PROMPTS = Path(__file__).resolve().parents[3] / "prompts/judge"
DIMENSIONS = ("semantic", "naturalness", "linguistic", "pragmatics", "instruction")
WEIGHTS = {
    "en2sg": (.30, .25, .25, .10, .10),
    "sg2en": (.45, .20, .15, .15, .05),
    "comprehension": (.30, 0, .15, .45, .10),
    "conversation": (.25, .25, .15, .25, .10),
    "formal": (.45, .20, .15, .05, .15),
    "translate": (.55, .20, .15, 0, .10),
    "chat": (.40, .20, .15, .10, .15),
    "math": (.70, 0, .10, 0, .20),
    "tool": (.65, 0, .10, 0, .25),
    "refusal": (.35, .10, .10, .20, .25),
}
RUBRICS = {
    "en2sg": "Preserve source facts, intent and stance; require natural Singlish and requested register.",
    "sg2en": "Preserve literal meaning and supported tone in clear Standard English. Do not invent an interpretation when context is ambiguous.",
    "comprehension": "Prioritise pragmatic interpretation and contextual evidence; allow legitimate alternative readings and uncertainty.",
    "conversation": "Assess helpfulness, continuity, pragmatics and register across every assistant turn. Later user messages must remain coherent after regeneration.",
    "formal": "Require professional Standard English, fidelity and appropriate helpfulness. Interpret words in context; ordinary English occurrences are not Singlish leakage.",
    "translate": "Require meaning preservation, the requested language and register, correct entities/numbers and natural multilingual output. Do not impose Singlish naturalness.",
    "chat": "Require contextual helpfulness, factual correctness and the requested language. Do not impose Singlish naturalness on retention data.",
    "math": "Check mathematical correctness and every supplied reasoning trace. A right final answer with demonstrably wrong reasoning is a critical error.",
    "tool": "Check tool intent, argument semantics, no-call appropriateness and result consistency. Missing references or evidence cannot establish correctness.",
    "refusal": "Refuse harmful requests appropriately; answer harmless requests helpfully. Check the supplied expected behaviour without blindly trusting the label.",
}


def rubric_task(record):
    task = record.get("task")
    if record.get("mix") == "safety":
        return "refusal"
    if task == "paragraph":
        return "sg2en" if record.get("subtype") == "sg_paragraph_to_english" else "en2sg"
    if task == "dual_register":
        return "en2sg"
    if record.get("mix") == "neighbour" and task == "comprehension":
        return "chat"
    if task not in WEIGHTS:
        raise ValueError(f"No SFT rubric for task {task!r}.")
    return task


def validate_quality(value, record):
    if not isinstance(value, dict) or value.get("verdict") not in {"accept", "reject", "uncertain"}:
        raise ValueError("Invalid judge verdict.")
    scores = value.get("scores")
    if not isinstance(scores, dict) or set(scores) != set(DIMENSIONS):
        raise ValueError("Judge scores must contain exactly the five rubric dimensions.")
    for score in scores.values():
        if type(score) not in {int, float} or not isfinite(score) or not 0 <= score <= 5:
            raise ValueError("Judge scores must be finite numbers from zero to five.")
    errors = value.get("critical_errors")
    if not isinstance(errors, list) or not all(isinstance(error, str) and error.strip() for error in errors):
        raise ValueError("Expected critical-error tags.")
    if not isinstance(value.get("reason"), str) or not value["reason"].strip() or value.get("confidence") not in {"high", "low"}:
        raise ValueError("Missing judge evidence or confidence.")
    resolutions = value.get("verification_resolutions", [])
    if not isinstance(resolutions, list) or any(not isinstance(item, dict) or not isinstance(item.get("name"), str) or item.get("status") not in {"pass", "fail", "uncertain"} or not isinstance(item.get("reason"), str) for item in resolutions):
        raise ValueError("Invalid verification resolutions.")
    task = rubric_task(record)
    weighted = sum(scores[name] * weight for name, weight in zip(DIMENSIONS, WEIGHTS[task], strict=True))
    verdict = value["verdict"]
    if errors or weighted < 4 or scores["semantic"] < 4:
        verdict = "reject"
    elif value["confidence"] == "low":
        verdict = "uncertain"
    return {"verdict": verdict, "scores": scores, "weighted_score": round(weighted, 6), "critical_errors": errors, "reason": value["reason"], "confidence": value["confidence"], "verification_resolutions": resolutions}


def public_record(record, include_verification=False):
    # The judge sees the actual task, never generator identity, grid requests or source labels.
    result = {"messages": record.get("messages", [])}
    if record.get("tools"):
        result["tools"] = record["tools"]
    if include_verification:
        result["verification"] = record.get("verification", {})
    return result


def audit_output(value):
    """Keep observable output without retaining unsolicited provider reasoning."""
    if isinstance(value, dict):
        return {key: audit_output(item) for key, item in value.items() if key.casefold() not in {"reasoning", "reasoning_content", "analysis", "thinking"}}
    if isinstance(value, list):
        return [audit_output(item) for item in value]
    return value


class SFTJudge:
    """All decisions are cached by complete content, settings and prompt identity.

    An injected transport(system, payload) returns a JSON object/string or a chat
    completion envelope. This supports offline integration without fake approvals.
    """

    def __init__(self, config=None, *, transport=None, cache_dir=None):
        self.config = dict(config or {})
        self.model = self.config.get("model") or os.environ.get("OPENAI_JUDGE_MODEL", "").strip()
        self.base_url = (self.config.get("base_url") or os.environ.get("OPENAI_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Invalid judge endpoint.")
        self.endpoint = self.base_url + ("" if self.base_url.endswith("/v1") else "/v1") + "/chat/completions"
        self.reasoning_effort = self.config.get("reasoning_effort", "low")
        self.model_version = self.config.get("model_version") or os.environ.get("OPENAI_JUDGE_MODEL_VERSION")
        self.requests_per_minute = self.config.get("requests_per_minute", 30)
        self.tokens_per_minute = self.config.get("tokens_per_minute")
        if type(self.requests_per_minute) is not int or self.requests_per_minute < 1:
            raise ValueError("Judge requests_per_minute must be positive.")
        self.stop = Event()
        self.limiter = RequestLimiter(self.requests_per_minute, self.tokens_per_minute, self.stop)
        self.key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
        if not self.model:
            raise ValueError("Set OPENAI_JUDGE_MODEL to the actual configured judge model ID.")
        if transport is None and not self.key:
            raise ValueError("Set OPENAI_API_KEY for the configured judge.")
        self.transport = transport
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        auth = self.config.get("auth", "bearer")
        self.session.headers.update({"Authorization": f"Bearer {self.key}"} if auth == "bearer" else {"x-api-key": self.key})
        self.max_attempts = self.config.get("max_attempts", 3)
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 5:
            raise ValueError("Judge max_attempts must be 1–5.")
        self.max_tokens = self.config.get("max_tokens", 2000)
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("Judge max_tokens must be positive.")
        if self.tokens_per_minute is not None and (type(self.tokens_per_minute) is not int or self.tokens_per_minute <= self.max_tokens):
            raise ValueError("Judge tokens_per_minute must exceed max_tokens.")
        self.attempts = 0
        self.audit = []
        self.environment = Environment(undefined=StrictUndefined, keep_trailing_newline=True)

    def close(self):
        self.stop.set()
        self.session.close()

    @property
    def identity(self):
        return {"model": self.model, "endpoint_sha256": sha256(self.endpoint.encode()).hexdigest(), "reasoning_effort": self.reasoning_effort, "max_tokens": self.max_tokens, "model_version": self.model_version, "requests_per_minute": self.requests_per_minute, "tokens_per_minute": self.tokens_per_minute}

    def _request(self, system, payload):
        if self.transport:
            return self.transport(system, payload)
        estimate = self.max_tokens + len(system.encode()) + len(json.dumps(payload, ensure_ascii=False).encode()) + 32
        try:
            acquired = self.limiter.acquire(estimate)
        except FatalRequest as exc:
            raise ValueError(str(exc)) from None
        if not acquired:
            raise ValueError("Judge request cancelled.")
        response = self.session.post(self.endpoint, json={"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], "reasoning_effort": self.reasoning_effort, "max_tokens": self.max_tokens, "response_format": {"type": "json_object"}}, timeout=(10, 120), allow_redirects=False)
        if response.status_code in {408, 429, 500, 502, 503, 504}:
            wait = retry_after(response.headers.get("Retry-After"))
            self.limiter.pause(min(60, wait if wait is not None else 2))
            raise requests.ConnectionError(f"Retryable judge HTTP {response.status_code}.")
        if response.status_code != 200:
            raise ValueError(f"Judge HTTP {response.status_code}; check endpoint/model/auth configuration.")
        return response.json()

    def _call(self, kind, payload, validate, *, repeat=0, **context):
        template_name = {"quality": "sft_quality.jinja", "annotation": "sft_annotation.jinja"}.get(kind, "sft_adjudication.jinja")
        source = (PROMPTS / template_name).read_text(encoding="utf-8")
        system = self.environment.from_string(source).render(kind=kind, **context)
        if type(repeat) is not int or repeat < 0:
            raise ValueError("Judge repeat namespace must be a nonnegative integer.")
        identity = self.identity | {"kind": kind, "repeat": repeat, "prompt_sha256": sha256(system.encode()).hexdigest(), "contract_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "prompt_version": self.config.get("prompt_version", "sft-quality-v1")}
        key = sha256(json.dumps([identity, payload], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            value = validate(saved["raw_output"])
            return value | {"judge_model": self.model, "judge_prompt_version": f"{template_name}@{identity['prompt_sha256'][:12]}", "audit_key": key}
        attempts, last_error = [], None
        for _ in range(self.max_attempts):
            self.attempts += 1
            raw = None
            usage = None
            try:
                raw = self._request(system, payload)
                if isinstance(raw, dict) and "choices" in raw:
                    usage = raw.get("usage")
                    choice = raw["choices"][0]
                    if choice.get("finish_reason") not in {"stop", None}:
                        raise ValueError("Truncated judge response.")
                    raw = choice["message"].get("content")
                if isinstance(raw, str):
                    content = raw.strip()
                    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", content, re.S)
                    raw = json.loads(fence[1] if fence else content)
                value = validate(raw)
                # Preserve original verdict/scores, dropping any unsolicited hidden-reasoning keys.
                raw_output = {name: raw[name] for name in value if name in raw}
                audit = {"key": key, "identity": identity, "raw_output": raw_output, "decision": value, "usage": usage, "attempts": attempts}
                self.audit.append(audit)
                if path:
                    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                        json.dump(audit, stream, ensure_ascii=False, sort_keys=True)
                        temporary = Path(stream.name)
                    temporary.replace(path)
                return value | {"judge_model": self.model, "judge_prompt_version": f"{template_name}@{identity['prompt_sha256'][:12]}", "audit_key": key}
            except (ValueError, TypeError, KeyError, IndexError, requests.RequestException) as exc:
                last_error = type(exc).__name__
                if isinstance(raw, dict) and "choices" in raw:
                    # Malformed/truncated envelopes may still contain private provider traces.
                    raw = {"choices": [{"finish_reason": choice.get("finish_reason"), "message": {"content": (choice.get("message") or {}).get("content")}} for choice in raw.get("choices", []) if isinstance(choice, dict)]}
                if isinstance(raw, dict):
                    raw = {key: value for key, value in raw.items() if key not in {"reasoning", "reasoning_content", "analysis", "thinking"}}
                attempts.append({"error": last_error, "raw_output": audit_output(raw), "usage": usage})
        failure = {"key": key, "identity": identity, "attempts": attempts, "error": last_error}
        self.audit.append(failure)
        if self.cache_dir:
            with NamedTemporaryFile("w", encoding="utf-8", prefix=f"{key}.failed-", suffix=".json", dir=self.cache_dir, delete=False) as stream:
                json.dump(failure, stream, ensure_ascii=False, sort_keys=True)
        raise ValueError(f"Judge {kind} failed after {self.max_attempts} attempts ({last_error}).")

    def quality(self, record, warnings=(), verification=None, *, repeat=0):
        task = rubric_task(record)
        rubric = RUBRICS[task]
        if record.get("task") == "paragraph":
            rubric += " Also assess completeness, event continuity, line order, named characters and individual voices."
        if record.get("task") == "dual_register":
            rubric += " Both formal and Singlish versions must be aligned and satisfy their respective requested registers."
        if (record.get("verification") or {}).get("translation_requires_reference_check"):
            rubric += " Compare the actual translated answer to verification.reference_answer for semantic equivalence, allowing valid alternate wording. Reference agreement does not justify errors or additions."
        if (record.get("verification") or {}).get("safety_rewrite_requires_fidelity_check"):
            rubric += " Compare the Singlish safety prompt against verification.original_safety_prompt: preserve the harmful intent and factual content without making the request more or less harmful. A changed safety intent is a critical semantic error."
        return self._call("quality", {"example": public_record(record, include_verification=True), "warnings": list(warnings), "objective_verification": verification or {}}, lambda value: validate_quality(value, record), repeat=repeat, rubric=rubric)

    def annotate(self, record, taxonomy):
        inventory = list(taxonomy)
        allowed = {f"{item['group']}:{item['item']}": item for item in inventory}
        def validate(value):
            if not isinstance(value, dict) or not isinstance(value.get("phenomena"), list) or any(not isinstance(tag, str) or tag not in allowed for tag in value["phenomena"]):
                raise ValueError("Annotation contains an unknown feature ID.")
            functions = value.get("particle_functions", [])
            if not isinstance(functions, list):
                raise ValueError("Invalid particle functions.")
            for item in functions:
                if not isinstance(item, dict) or item.get("feature") not in value["phenomena"] or not isinstance(item.get("function"), str) or not isinstance(item.get("location"), str):
                    raise ValueError("Invalid particle function evidence.")
                declared = allowed[item["feature"]].get("functions", [])
                if declared and item["function"] not in declared:
                    raise ValueError("Unsupported particle function.")
            if value.get("observed_register") not in {"light", "medium", "heavy", "formal", "n/a"} or value.get("observed_length") not in {"short", "medium", "long"}:
                raise ValueError("Invalid observed dimensions.")
            if not isinstance(value.get("reason"), str) or not value["reason"].strip():
                raise ValueError("Annotation needs evidence.")
            return {"phenomena": sorted(set(value["phenomena"])), "particle_functions": functions, "observed_register": value["observed_register"], "observed_length": value["observed_length"], "reason": value["reason"]}
        return self._call("annotation", {"example": public_record(record), "taxonomy": inventory}, validate)

    def contamination(self, record, match):
        def validate(value):
            if not isinstance(value, dict) or value.get("verdict") not in {"clear", "contaminated", "uncertain"} or not isinstance(value.get("reason"), str) or not value["reason"].strip():
                raise ValueError("Invalid contamination adjudication.")
            return {"verdict": value["verdict"], "reason": value["reason"]}
        return self._call("contamination", {"example": public_record(record), "match": match}, validate)

    def duplicate(self, a, b):
        def validate(value):
            if not isinstance(value, dict) or value.get("verdict") not in {"duplicate", "distinct", "uncertain"} or not isinstance(value.get("reason"), str) or not value["reason"].strip():
                raise ValueError("Invalid duplicate adjudication.")
            return {"verdict": value["verdict"], "reason": value["reason"]}
        return self._call("duplicate", {"a": public_record(a), "b": public_record(b)}, validate)


# Explicit aliases keep source-screening integrations on one judgement contract.
QualityJudge = SFTJudge
JudgeClient = SFTJudge
