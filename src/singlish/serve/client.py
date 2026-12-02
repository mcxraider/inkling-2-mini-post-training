"""Small OpenAI-compatible SGLang client; model IDs are explicitly configured."""

import os
from time import monotonic, sleep
from urllib.parse import urlsplit

import requests


class BaseRequestError(RuntimeError):
    """Transport/provider failure; keep the job pending for resume."""


class BaseClient:
    def __init__(self, config, *, session=None, wait=sleep, clock=monotonic):
        self.model = os.environ.get(config.get("model_env", "INKLING_BASE_MODEL"), "").strip()
        base = os.environ.get(config.get("base_url_env", "SGLANG_BASE_URL"), "").strip()
        if not self.model or not base:
            raise ValueError("Set INKLING_BASE_MODEL and SGLANG_BASE_URL before generating replay.")
        parsed = urlsplit(base)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or (
            parsed.username or parsed.password or parsed.query or parsed.fragment
        ):
            raise ValueError("SGLang base URL must be HTTP(S), without credentials, query, or fragment.")
        self.endpoint = base.rstrip("/") + ("" if base.rstrip("/").endswith("/v1") else "/v1") + "/chat/completions"
        self.session = session or requests.Session()
        key = os.environ.get("SGLANG_API_KEY", "").strip()
        if key:
            self.session.headers["Authorization"] = f"Bearer {key}"
        self.key = key
        self.max_tokens = config.get("max_tokens", 4096)
        self.temperature = config.get("temperature", 0)
        self.attempts = 0
        self.wait = wait
        self.clock = clock
        rpm = config.get("requests_per_minute", 30)
        if not isinstance(rpm, (int, float)) or isinstance(rpm, bool) or rpm <= 0:
            raise ValueError("Expected positive base-model requests_per_minute.")
        self.interval = 60 / rpm
        self.next_start = 0

    def complete(self, messages, *, tools=None, reasoning_effort="none"):
        payload = {
            "model": self.model, "messages": messages, "max_tokens": self.max_tokens,
            "temperature": self.temperature, "reasoning_effort": reasoning_effort,
        }
        if tools:
            payload["tools"] = [tool if "function" in tool else {"type": "function", "function": tool} for tool in tools]
        for attempt in range(4):
            delay = max(0, self.next_start - self.clock())
            while delay:
                interval = min(delay, 60)
                self.wait(interval)
                delay -= interval
            self.next_start = self.clock() + self.interval
            self.attempts += 1
            try:
                response = self.session.post(self.endpoint, json=payload, timeout=(10, 180), allow_redirects=False)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise BaseRequestError("Base-model request exhausted transport retries.") from None
                self.wait(2 ** attempt)
                continue
            if response.status_code == 200:
                try:
                    value = response.json()
                except ValueError:
                    raise BaseRequestError("Base-model endpoint returned malformed JSON.") from None
                if not isinstance(value, dict):
                    raise BaseRequestError("Base-model endpoint returned a non-object response.")
                # Do not persist provider credentials even if an upstream error echoes them.
                if self.key:
                    import json
                    value = json.loads(json.dumps(value).replace(self.key, "[redacted]"))
                return value
            if response.status_code not in {408, 429, 500, 502, 503, 504}:
                raise BaseRequestError(f"Base-model endpoint returned HTTP {response.status_code}.")
            if attempt == 3:
                raise BaseRequestError(f"Base-model endpoint exhausted retries (HTTP {response.status_code}).")
            from singlish.data.kimi import retry_after
            delay = max(2 ** attempt, retry_after(response.headers.get("Retry-After", "")) or 0)
            # Keep individual waits bounded while honoring the server cooldown.
            while delay:
                interval = min(delay, 60)
                self.wait(interval)
                delay -= interval
        raise AssertionError("Unreachable request state")

    def close(self):
        self.session.close()
