"""Live progress for long generation runs: a status line on stderr and a progress.json snapshot."""

from collections import Counter
from datetime import datetime, timezone
import json
import sys
import time


def duration(seconds):
    if seconds is None:
        return "?"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


class Progress:
    """Tracks resolved jobs; renders at most every `interval` seconds (TTY) or `log_interval` (logs)."""

    def __init__(self, label, total, prior, clients=(), path=None, stream=None, clock=time.monotonic,
                 interval=1.0, log_interval=30.0):
        self.label, self.total, self.clients, self.path = label, total, [c for c in clients if c is not None], path
        self.stream = stream or sys.stderr
        self.tty = getattr(self.stream, "isatty", lambda: False)()
        self.clock, self.interval = clock, interval if self.tty else log_interval
        self.status = Counter(prior)
        self.resolved_before = self.status["ok"] + self.status["rejected"]
        self.session = Counter()
        self.started = clock()
        self.last_render = None
        self.active = 0

    @property
    def resolved(self):
        return self.status["ok"] + self.status["rejected"]

    def record(self, previous, status):
        """Count a finished job; `previous` is its stored status from an earlier invocation, if any."""
        if previous is not None:
            self.status[previous] -= 1
        self.status[status] += 1
        self.session[status] += 1

    def snapshot(self):
        elapsed = self.clock() - self.started
        newly = self.resolved - self.resolved_before
        rate = newly / elapsed * 60 if elapsed > 0 and newly else None
        remaining = self.total - self.resolved
        calls = {key: sum(getattr(c, key, 0) for c in self.clients) for key in ("attempts", "retries", "rate_limits")}
        return {
            "label": self.label, "total": self.total, "resolved": self.resolved, "remaining": remaining,
            "status": {key: value for key, value in self.status.items() if value},
            "this_invocation": dict(self.session), "active_jobs": self.active,
            "elapsed_seconds": round(elapsed), "jobs_per_minute": round(rate, 2) if rate else None,
            "eta_seconds": round(remaining / rate * 60) if rate else None,
            "api_calls_this_invocation": calls,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def line(self, value):
        status = value["status"]
        percent = value["resolved"] / value["total"] * 100 if value["total"] else 100
        other = sum(n for key, n in status.items() if key not in {"ok", "rejected"})
        calls = value["api_calls_this_invocation"]
        rate = f"{value['jobs_per_minute']:.1f}/min" if value["jobs_per_minute"] else "-/min"
        return (
            f"[{self.label}] {value['resolved']}/{value['total']} ({percent:.1f}%) "
            f"ok {status.get('ok', 0)} · rejected {status.get('rejected', 0)}"
            + (f" · retry-later {other}" if other else "")
            + f" | {value['active_jobs']} active | {rate} | elapsed {duration(value['elapsed_seconds'])}"
            f" · ETA {duration(value['eta_seconds'])} | API {calls['attempts']} calls"
            + (f", {calls['retries']} retries" if calls["retries"] else "")
            + (f", {calls['rate_limits']} rate-limited" if calls["rate_limits"] else "")
        )

    def render(self, force=False):
        now = self.clock()
        if not force and self.last_render is not None and now - self.last_render < self.interval:
            return
        self.last_render = now
        value = self.snapshot()
        text = self.line(value)
        if self.tty:
            self.stream.write("\r\033[K" + text)
        else:
            self.stream.write(text + "\n")
        self.stream.flush()
        if self.path is not None:
            from singlish.data.generate import write_json
            write_json(self.path, value)

    def note(self, message):
        """Print a message on its own line without garbling the status line."""
        self.stream.write(("\r\033[K" if self.tty else "") + message + "\n")
        self.stream.flush()

    def close(self):
        self.render(force=True)
        if self.tty:
            self.stream.write("\n")
            self.stream.flush()
