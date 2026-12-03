"""Gateway chat requests (Kimi distillation and author calls) with a shared gateway limit."""

from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
from random import uniform
from threading import Event, Lock, local
from time import monotonic
from urllib.parse import urlsplit

import requests


RETRYABLE = {408, 429, 500, 502, 503, 504}


class FatalRequest(Exception):
    """A gateway configuration problem requires the run to stop."""


class RequestsExhausted(Exception):
    """A job used all of its transport attempts."""


class RequestLimiter:
    def __init__(self, rpm, tpm, stop):
        self.interval = 60 / rpm
        self.tpm = tpm
        self.stop = stop
        self.lock = Lock()
        self.next_start = 0.0
        self.cooldown_until = 0.0
        self.reservations = deque()
        self.reserved = 0

    def acquire(self, tokens):
        if self.tpm and tokens > self.tpm:
            raise FatalRequest(f"Estimated request size ({tokens}) exceeds tokens_per_minute.")
        while not self.stop.is_set():
            with self.lock:
                now = monotonic()
                while self.reservations and now - self.reservations[0][0] >= 60:
                    _, expired = self.reservations.popleft()
                    self.reserved -= expired
                due = max(self.next_start, self.cooldown_until)
                if self.tpm and self.reserved + tokens > self.tpm:
                    due = max(due, self.reservations[0][0] + 60)
                if due <= now:
                    self.next_start = now + self.interval
                    if self.tpm:
                        self.reservations.append((now, tokens))
                        self.reserved += tokens
                    return True
            self.stop.wait(min(1.0, due - now))
        return False

    def pause(self, seconds):
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, monotonic() + seconds)


def retry_after(value):
    if not value:
        return None
    if value.isascii() and value.isdigit():
        return int(value)
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


ROLES = {"author", "distill"}


# Model IDs live only in the environment (.env), never in committed config.
ROLE_MODEL_ENV = {"distill": ("AI_PLATFORM_MODEL", "KIMI_MODEL"), "author": ("AUTHOR_MODEL",)}


def role_spec(config, role):
    """Settings for one call role; legacy flat configs describe the distill role."""
    if role not in ROLES:
        raise ValueError(f"Unknown client role: {role}.")
    models = config.get("models")
    if models is None:
        if role != "distill":
            raise ValueError("Configure models.author to run author calls.")
        return {"reasoning_effort": config.get("reasoning_effort", "medium")}
    spec = models.get(role)
    if not isinstance(spec, dict):
        raise ValueError(f"Configure models.{role}.")
    if "model" in spec:
        raise ValueError(f"Set the {role} model ID in .env ({' or '.join(ROLE_MODEL_ENV[role])}), not in models.{role}.")
    return spec


def role_model(role):
    """The model ID for a role, from the environment."""
    names = ROLE_MODEL_ENV[role]
    model = next((os.environ[name].strip() for name in names if os.environ.get(name, "").strip()), None)
    if model is None:
        raise ValueError(f"Set {' or '.join(names)} in .env to the {role} model ID.")
    return model


def gateway_limiter(config, stop=None):
    """One limiter for every role: requests_per_minute is the total gateway budget."""
    return RequestLimiter(config["requests_per_minute"], config.get("tokens_per_minute"), stop or Event())


class ChatClient:
    """One gateway model at one reasoning effort.

    Both roles share the gateway credentials and, when given one, a gateway_limiter, so
    request spacing and 429 back-off apply across roles. Each role reads its model ID from
    its own environment variable (ROLE_MODEL_ENV), so one can never silently change the other.
    """

    def __init__(self, config, role="distill", stop=None, limiter=None):
        spec = role_spec(config, role)
        if limiter is not None:
            overrides = [key for key in ("requests_per_minute", "tokens_per_minute") if key in spec]
            if overrides:
                raise ValueError(
                    f"models.{role} sets {', '.join(overrides)}; the top-level value is the shared gateway limit."
                )
            stop = stop or limiter.stop
            if stop is not limiter.stop:
                raise ValueError("A shared limiter must use the client's stop event.")
        self.role = role
        if os.environ.get("AI_PLATFORM_BASE_URL") or os.environ.get("AI_PLATFORM_API_KEY"):
            names = ("AI_PLATFORM_BASE_URL", "AI_PLATFORM_API_KEY")
        else:
            names = ("KIMI_BASE_URL", "KIMI_API_KEY")
        base, self.key = (os.environ.get(name, "").strip() for name in names)
        if not base or not self.key:
            raise ValueError(f"Set {names[0]} and {names[1]}.")
        parsed = urlsplit(base)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or (
            parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment
        ):
            raise ValueError("Kimi base URL must be an HTTP(S) URL without credentials, a query, or a fragment.")
        base = base.rstrip("/")
        self.endpoint = f"{base}{'' if base.endswith('/v1') else '/v1'}/chat/completions"
        self.model = role_model(role)
        self.max_tokens = spec.get("max_tokens", config["max_tokens"])
        self.reasoning_effort = spec.get("reasoning_effort", "medium")
        self.stop = stop or Event()
        self.limiter = limiter or RequestLimiter(
            spec.get("requests_per_minute", config["requests_per_minute"]),
            spec.get("tokens_per_minute", config.get("tokens_per_minute")), self.stop,
        )
        self.thread = local()
        self.sessions = []
        self.attempts = 0
        self.retries = 0
        self.rate_limits = 0
        self.lock = Lock()

    def close(self):
        for session in self.sessions:
            session.close()

    def complete(self, system, user):
        return self.complete_messages([
            {"role": "system", "content": system}, {"role": "user", "content": user},
        ])

    def complete_messages(self, messages):
        if not hasattr(self.thread, "session"):
            self.thread.session = requests.Session()
            self.thread.session.headers["x-api-key"] = self.key
            with self.lock:
                self.sessions.append(self.thread.session)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "reasoning_effort": self.reasoning_effort,
        }
        tokens = self.max_tokens + sum(len(str(message.get("content", "")).encode()) for message in messages) + 32
        for attempt in range(1, 5):
            if not self.limiter.acquire(tokens):
                return None
            with self.lock:
                self.attempts += 1
                self.retries += attempt > 1
            response = None
            try:
                response = self.thread.session.post(
                    self.endpoint, json=payload, timeout=(10, 120), allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                reason = type(exc).__name__
            except requests.RequestException as exc:
                raise FatalRequest(f"Gateway request failed: {type(exc).__name__}.") from None

            if response is not None:
                status = response.status_code
                if status == 200:
                    return response.text.replace(self.key, "[redacted]")
                reason = f"HTTP {status}"
                if status not in RETRYABLE:
                    detail = ""
                    try:
                        error = response.json().get("error")
                        if isinstance(error, dict) and isinstance(error.get("message"), str):
                            detail = f" {error['message'].replace(self.key, '[redacted]')[:350]}"
                    except (ValueError, AttributeError):
                        pass
                    raise FatalRequest(f"Gateway returned {reason}.{detail}")
                if status == 429:
                    with self.lock:
                        self.rate_limits += 1
            backoff = uniform(0.5, 1) * min(60, 2 ** attempt)
            header = retry_after(response.headers.get("Retry-After")) if response is not None else None
            if response is not None and (response.status_code == 429 or header is not None):
                self.limiter.pause(max(backoff, header or 0))
            if attempt == 4:
                raise RequestsExhausted(f"{reason} after 4 attempts")
            if self.stop.wait(backoff):
                return None
        raise AssertionError("Unexpected retry state.")


KimiClient = ChatClient
