import io
import json
import sqlite3
from threading import Event
from types import SimpleNamespace

from singlish.data.generate import run_pending
from singlish.data.progress import Progress


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_progress_counts_resumed_and_new_jobs(tmp_path):
    clock, stream = Clock(), io.StringIO()
    client = SimpleNamespace(attempts=7, retries=1, rate_limits=0)
    progress = Progress("run", 10, {"ok": 2, "exhausted": 1}, [client], tmp_path / "progress.json", stream, clock)
    clock.now = 60
    progress.record("exhausted", "ok")
    progress.record(None, "rejected")
    progress.render(force=True)
    value = json.loads((tmp_path / "progress.json").read_text())
    assert value["resolved"] == 4 and value["remaining"] == 6
    assert value["status"] == {"ok": 3, "rejected": 1}
    assert value["jobs_per_minute"] == 2.0 and value["eta_seconds"] == 180
    assert value["api_calls_this_invocation"]["attempts"] == 7
    assert "4/10 (40.0%)" in stream.getvalue() and "ETA 3m00s" in stream.getvalue()


def test_run_pending_reports_progress(tmp_path):
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE outcomes (id TEXT PRIMARY KEY, status TEXT NOT NULL, raw TEXT, candidate TEXT, reason TEXT)")
    connection.execute("INSERT INTO outcomes VALUES ('a', 'ok', NULL, NULL, NULL)")
    jobs = [{"id": key} for key in "abc"]
    client = SimpleNamespace(stop=Event(), attempts=0, retries=0, rate_limits=0)
    progress = Progress("run", 3, {"ok": 1}, [client], tmp_path / "progress.json", io.StringIO())

    def work(job):
        return ("ok" if job["id"] == "b" else "rejected"), None, None, "bad" if job["id"] == "c" else None

    assert run_pending(connection, jobs, client, 2, work, progress) is None
    value = json.loads((tmp_path / "progress.json").read_text())
    assert value["status"] == {"ok": 2, "rejected": 1} and value["remaining"] == 0
