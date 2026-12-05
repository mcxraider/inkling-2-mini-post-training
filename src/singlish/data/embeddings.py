from hashlib import sha256
import json
import math
import os
from pathlib import Path
from random import uniform
import sqlite3
from threading import Event

import requests

from singlish.data.decontaminate import E5Encoder, unit
from singlish.data.kimi import RequestLimiter, retry_after


class EmbeddingError(RuntimeError):
    pass


ENDPOINT = "https://api.openai.com/v1/embeddings"
DEFAULTS = {"provider": "openai", "model": "text-embedding-3-small", "dimensions": 1536,
            "cache_dir": "data/filtered/embedding_cache", "chunk_tokens": 8000, "batch_size": 128,
            "max_batch_tokens": 100000, "requests_per_minute": 60, "tokens_per_minute": 100000,
            "max_attempts": 5, "timeout_seconds": 60,
            "contamination_threshold": .90}


def validate_embedding_spec(spec):
    spec = {key: value for key, value in spec.items() if key != "dedup_threshold"}
    provider = spec.get("provider", "e5")
    if provider not in {"e5", "openai"}:
        raise ValueError("Unknown embedding provider.")
    result = {**(DEFAULTS if provider == "openai" else {}), **spec}
    for key, default in (("contamination_threshold", .90),):
        value = result.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ValueError(f"Invalid embedding {key}.")
        result[key] = value
    if provider == "e5":
        if not result.get("repo") or not result.get("revision"):
            raise ValueError("E5 requires a repository and immutable revision.")
        return result
    if result["model"] != "text-embedding-3-small" or type(result["dimensions"]) is not int or result["dimensions"] != 1536:
        raise ValueError("OpenAI screening requires text-embedding-3-small with 1536 dimensions.")
    for key, upper in (("chunk_tokens", 8192), ("batch_size", 2048), ("max_batch_tokens", 300000),
                       ("requests_per_minute", None), ("tokens_per_minute", None), ("max_attempts", 5)):
        value = result[key]
        if type(value) is not int or value < 1 or (upper and value > upper):
            raise ValueError(f"Invalid embedding {key}.")
    if min(result["max_batch_tokens"], result["tokens_per_minute"]) < result["chunk_tokens"]:
        raise ValueError("Embedding token budgets must accommodate a complete chunk.")
    timeout = result["timeout_seconds"]
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid embedding timeout_seconds.")
    if not isinstance(result["cache_dir"], str) or not result["cache_dir"].strip():
        raise ValueError("Embedding cache_dir must be nonempty.")
    if any(key in result for key in ("api_key", "base_url", "endpoint")):
        raise ValueError("Embedding credentials use OPENAI_API_KEY and the official endpoint.")
    return result


def make_encoder(spec, root):
    spec = validate_embedding_spec(spec)
    if spec.get("provider", "e5") == "e5":
        return E5Encoder(spec)
    return OpenAIEmbeddingEncoder(spec, root=root)


class OpenAIEmbeddingEncoder:
    def __init__(self, spec, *, root=Path("."), transport=None, tokenizer=None, limiter=None):
        self.spec = validate_embedding_spec(spec)
        self.key = os.environ.get("OPENAI_API_KEY", "").strip()
        if transport is None and not self.key:
            raise ValueError("Set OPENAI_API_KEY for embedding screening.")
        if tokenizer is None:
            import tiktoken
            tokenizer = tiktoken.get_encoding("cl100k_base")
        self.tokenizer = tokenizer
        self.transport = transport
        self.stop = Event()
        self.limiter = limiter or RequestLimiter(self.spec["requests_per_minute"], self.spec["tokens_per_minute"], self.stop)
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {self.key}"})
        self.identity = {"provider": "openai", "endpoint": ENDPOINT, "model": self.spec["model"],
                         "dimensions": self.spec["dimensions"], "tokenizer": "cl100k_base",
                         "chunk_tokens": self.spec["chunk_tokens"], "policy": "token-chunks-weighted-unit-v1"}
        directory = Path(root) / self.spec["cache_dir"]
        directory.mkdir(parents=True, exist_ok=True)
        self.cache = sqlite3.connect(directory / "embeddings.sqlite3")
        self.cache.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL, checksum TEXT NOT NULL, model TEXT NOT NULL)")
        self.stats = {key: 0 for key in ("requests", "retries", "prompt_tokens", "total_tokens", "unknown_usage_requests",
                                        "cache_hits", "cache_misses", "texts", "long_inputs", "chunks")}
        self.used = {}
        self.requests = []

    def close(self):
        self.stop.set()
        self.session.close()
        self.cache.close()

    def _vector(self, values):
        if not isinstance(values, list) or len(values) != self.spec["dimensions"] or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in values
        ):
            raise ValueError("Invalid embedding vector dimensions or values.")
        unit(values)
        return values

    def _key(self, tokens):
        return sha256(json.dumps([self.identity, tokens], sort_keys=True).encode()).hexdigest()

    def _request(self, batch):
        payload = {"model": self.spec["model"], "dimensions": self.spec["dimensions"],
                   "encoding_format": "float", "input": [tokens for _, tokens in batch]}
        for attempt in range(self.spec["max_attempts"]):
            if not self.limiter.acquire(sum(map(len, payload["input"]))):
                raise ValueError("Embedding requests cancelled.")
            self.stats["requests"] += 1
            self.stats["retries"] += int(attempt > 0)
            log = {"attempt": attempt + 1, "inputs": len(batch), "estimated_tokens": sum(map(len, payload["input"]))}
            self.requests.append(log)
            delay = None
            try:
                response = self.transport(payload) if self.transport else self.session.post(
                    ENDPOINT, json=payload, timeout=self.spec["timeout_seconds"])
            except (requests.Timeout, requests.ConnectionError):
                log["status"] = "transport_error"
                self.stats["unknown_usage_requests"] += 1
            else:
                status = response.status_code
                log["status"] = status
                if status == 200:
                    try:
                        body = response.json()
                    except ValueError:
                        self.stats["unknown_usage_requests"] += 1
                        raise ValueError("Invalid embedding JSON response.") from None
                    usage = body.get("usage") if isinstance(body, dict) else None
                    if isinstance(usage, dict) and all(type(usage.get(key)) is int and usage[key] >= 0 for key in ("prompt_tokens", "total_tokens")):
                        for key in ("prompt_tokens", "total_tokens"):
                            self.stats[key] += usage[key]
                        log["usage"] = usage
                    else:
                        self.stats["unknown_usage_requests"] += 1
                    return self._parse(body, len(batch))
                self.stats["unknown_usage_requests"] += 1
                if status != 429 and not 500 <= status < 600:
                    raise ValueError(f"Embedding request failed with HTTP {status}.")
                delay = retry_after(response.headers.get("Retry-After"))
            if attempt + 1 < self.spec["max_attempts"]:
                self.limiter.pause(delay if delay is not None else min(30, 2 ** attempt) + uniform(0, 1))
        raise ValueError("Embedding requests exhausted; semantic screening cannot continue.")

    def _parse(self, body, count):
        if not isinstance(body, dict) or not isinstance(body.get("data"), list) or len(body["data"]) != count:
            raise ValueError("Embedding response must contain one result per input.")
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("Embedding response is missing its model identity.")
        vectors = [None] * count
        for item in body["data"]:
            if not isinstance(item, dict) or type(item.get("index")) is not int or not 0 <= item["index"] < count or vectors[item["index"]] is not None:
                raise ValueError("Invalid or duplicate embedding response index.")
            vectors[item["index"]] = self._vector(item.get("embedding"))
        return vectors, model

    def encode(self, texts):
        try:
            return self._encode(texts)
        except (ValueError, TypeError, KeyError, sqlite3.Error) as exc:
            raise EmbeddingError(str(exc)) from None

    def _encode(self, texts):
        import numpy as np
        all_chunks, unique = [], {}
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty embedding input at position {index}.")
            tokens = self.tokenizer.encode(text, disallowed_special=())
            if not tokens:
                raise ValueError(f"Empty tokenized embedding input at position {index}.")
            chunks = [tokens[start:start + self.spec["chunk_tokens"]] for start in range(0, len(tokens), self.spec["chunk_tokens"])]
            self.stats["texts"] += 1
            self.stats["long_inputs"] += int(len(chunks) > 1)
            self.stats["chunks"] += len(chunks)
            all_chunks.append([(self._key(chunk), len(chunk)) for chunk in chunks])
            unique.update((self._key(chunk), chunk) for chunk in chunks)
        vectors, missing = {}, []
        for key, tokens in unique.items():
            row = self.cache.execute("SELECT vector, checksum, model FROM embeddings WHERE key = ?", (key,)).fetchone()
            if row is None:
                missing.append((key, tokens))
                self.stats["cache_misses"] += 1
            else:
                raw, checksum, model = row
                if sha256(json.dumps([raw, model]).encode()).hexdigest() != checksum:
                    raise ValueError(f"Corrupt embedding cache entry: {key}")
                try:
                    vectors[key] = np.asarray(self._vector(json.loads(raw)), dtype=np.float32)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid embedding cache entry: {key}") from None
                self.used[key] = {"checksum": checksum, "model": model}
                self.stats["cache_hits"] += 1
        start = 0
        cap = min(self.spec["max_batch_tokens"], self.spec["tokens_per_minute"])
        while start < len(missing):
            end, tokens = start, 0
            while end < len(missing) and end - start < self.spec["batch_size"] and tokens + len(missing[end][1]) <= cap:
                tokens += len(missing[end][1])
                end += 1
            batch = missing[start:end]
            values, model = self._request(batch)
            with self.cache:
                for (key, _), vector in zip(batch, values, strict=True):
                    raw = json.dumps(vector, separators=(",", ":"), allow_nan=False)
                    checksum = sha256(json.dumps([raw, model]).encode()).hexdigest()
                    self.cache.execute("INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?, ?)", (key, raw, checksum, model))
            for key, _ in batch:
                raw, checksum, saved_model = self.cache.execute("SELECT vector, checksum, model FROM embeddings WHERE key = ?", (key,)).fetchone()
                if sha256(json.dumps([raw, saved_model]).encode()).hexdigest() != checksum:
                    raise ValueError(f"Corrupt embedding cache entry: {key}")
                vectors[key] = np.asarray(self._vector(json.loads(raw)), dtype=np.float32)
                self.used[key] = {"checksum": checksum, "model": saved_model}
            start = end
        result = np.empty((len(all_chunks), self.spec["dimensions"]), dtype=np.float32)
        for index, chunks in enumerate(all_chunks):
            total = sum(count for _, count in chunks)
            mean = sum((vectors[key].astype(np.float64) * count for key, count in chunks), np.zeros(self.spec["dimensions"])) / total
            result[index] = unit(mean)
        return result

    def report(self):
        return {"identity": self.identity, "usage": dict(self.stats), "requests": list(self.requests),
                "returned_models": sorted({entry["model"] for entry in self.used.values()}),
                "vectors": dict(sorted(self.used.items()))}
