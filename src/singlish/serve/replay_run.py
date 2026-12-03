"""Run orchestration for offline replay, independent of Modal so it can be tested.

`infra/modal/replay.py` supplies Modal stores, volumes and images; everything that
decides identity, leases, supervision, publication and file safety lives here.
"""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from singlish.data.replay import atomic_json, digest
from singlish.serve.offline_replay import START_FILE, append_attempt, merge


class LeaseLost(RuntimeError):
    pass


class Lease:
    """Exclusive run lease in a shared dict store, kept alive by a heartbeat thread.

    A lease whose heartbeat is older than `expiry_seconds` is stale (its holder
    crashed or was pre-empted) and may be taken over. The store offers no
    compare-and-swap, so two simultaneous takeovers of one stale lease can race;
    the confirmation re-read and the heartbeat ownership check make the loser fail.
    """

    def __init__(self, store, key, *, heartbeat_seconds=60, expiry_seconds=600, confirm_seconds=2.0,
                 clock=time.time, sleep=time.sleep):
        if expiry_seconds <= 2 * heartbeat_seconds:
            raise ValueError("Lease expiry must exceed two heartbeat intervals.")
        self.store, self.key = store, key
        self.heartbeat_seconds, self.expiry_seconds, self.confirm_seconds = heartbeat_seconds, expiry_seconds, confirm_seconds
        self.clock, self.sleep = clock, sleep
        self.owner = uuid.uuid4().hex
        self.lost = False
        self._stop = threading.Event()
        self._thread = None

    def _record(self, acquired_at=None):
        now = self.clock()
        return {"owner": self.owner, "acquired_at": now if acquired_at is None else acquired_at, "heartbeat_at": now}

    def _owned(self):
        current = self.store.get(self.key)
        return isinstance(current, dict) and current.get("owner") == self.owner

    def acquire(self):
        record = self._record()
        if not self.store.put(self.key, record, skip_if_exists=True):
            current = self.store.get(self.key) or {}
            age = self.clock() - current.get("heartbeat_at", current.get("acquired_at", 0))
            if age <= self.expiry_seconds:
                raise RuntimeError(f"Run lease is occupied: {self.key} (holder {current.get('owner')}, heartbeat {age:.0f}s ago).")
            self.store.put(self.key, record)
            self.sleep(self.confirm_seconds)
            if not self._owned():
                raise RuntimeError(f"Lost the takeover race for stale lease {self.key}.")
        self._acquired_at = record["acquired_at"]
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def _beat(self):
        while not self._stop.wait(self.heartbeat_seconds):
            self.heartbeat()

    def heartbeat(self):
        if not self._owned():
            self.lost = True
            self._stop.set()
            return
        self.store.put(self.key, self._record(self._acquired_at))

    def check(self):
        if self.lost:
            raise LeaseLost(f"Run lease {self.key} was taken over; stopping to avoid concurrent writers.")

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._owned():
            self.store.pop(self.key)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


def release_lease(store, key, *, force=False):
    """Operator escape hatch; prefer waiting for expiry."""
    current = store.get(key)
    if current is None:
        return None
    if not force:
        raise ValueError(f"Lease {key} is held by {current}; pass --force only after confirming no run is active.")
    store.pop(key)
    return current


def init_run(run_dir, preparation_dir, manifest, run_id):
    """Create or verify the run manifest; a changed fingerprint needs a fresh run ID."""
    run_dir, preparation_dir = Path(run_dir), Path(preparation_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = {"preparation_sha256": digest(manifest), "config_sha256": digest(manifest["resolved"]),
                "jobs_sha256": manifest["jobs_sha256"], "run_id": run_id}
    run_manifest = {"identity": identity, "max_tool_steps": manifest["max_tool_steps"]}
    target = run_dir / "manifest.json"
    if target.exists():
        if json.loads(target.read_text()) != run_manifest:
            raise ValueError("Run fingerprint differs; use a fresh run ID.")
        return run_manifest
    shutil.copyfile(preparation_dir / "prepared_inputs.jsonl", run_dir / "prepared_inputs.jsonl")
    shutil.copyfile(preparation_dir / "resolved_vllm_config.yaml", run_dir / "resolved_vllm_config.yaml")
    atomic_json(target, run_manifest)
    return run_manifest


def run_status(run_dir):
    """`complete` once candidates.jsonl seals the run; otherwise `incomplete`."""
    run_dir = Path(run_dir)
    if not (run_dir / "candidates.jsonl").exists():
        return "incomplete"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    report = json.loads((run_dir / "report.json").read_text())
    if report.get("identity") != manifest["identity"]:
        raise ValueError("Sealed run report does not match its manifest; inspect the run before reuse.")
    return "complete"


def launch_worker(run_dir, shard, attempt):
    """Fresh child process restricted to one GPU before any CUDA import."""
    directory = Path(run_dir) / "shards" / str(shard)
    log = (directory / "engine.log").open("a")
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(shard),
        "VLLM_CACHE_ROOT": f"/compile-cache/{shard}", "TORCHINDUCTOR_CACHE_DIR": f"/compile-cache/{shard}/torch",
        "PYTHONUNBUFFERED": "1"}
    child = subprocess.Popen([sys.executable, "-m", "singlish.serve.offline_replay", "--run-dir", str(run_dir),
        "--shard", str(shard), "--attempt", attempt], env=environment, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True)
    return child, log


def stop_children(children, grace_seconds=30):
    # A private process group includes each replica's engine subprocesses.
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    for child in children:
        try:
            child.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def ready_attempt(directory):
    path = Path(directory) / "ready.json"
    return json.loads(path.read_text()).get("attempt") if path.exists() else None


def supervise(run_dir, config, *, attempt=None, lease=None, launch=launch_worker, stop=stop_children,
              clock=time.monotonic, sleep=time.sleep):
    """Start all workers, release the start barrier once every smoke test passed, then merge."""
    run_dir = Path(run_dir)
    attempt = attempt or uuid.uuid4().hex
    shards = run_dir / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    (shards / START_FILE).unlink(missing_ok=True)
    count, timeout = config["execution"]["num_workers"], config["runtime"]["startup_timeout_seconds"]
    children, logs = [], []
    started, recorded = clock(), False

    def record_attempt():
        nonlocal recorded
        if not recorded:
            append_attempt(run_dir / "attempts.json", {"attempt": attempt, "seconds": clock() - started})
            recorded = True

    try:
        for shard in range(count):
            directory = shards / str(shard)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "ready.json").unlink(missing_ok=True)
            child, log = launch(run_dir, shard, attempt)
            children.append(child)
            logs.append(log)
        released = False
        while any(child.poll() is None for child in children):
            if lease is not None:
                lease.check()
            for shard, child in enumerate(children):
                if child.poll() not in (None, 0):
                    raise RuntimeError(f"Offline worker {shard} failed; inspect shards/{shard}/engine.log and resume.")
            if not released:
                if all(ready_attempt(shards / str(shard)) == attempt for shard in range(count)):
                    atomic_json(shards / START_FILE, {"attempt": attempt})
                    released = True
                elif clock() - started > timeout:
                    raise TimeoutError("Workers did not all pass smoke probes before the startup timeout.")
            sleep(1)
        if any(child.returncode for child in children):
            raise RuntimeError("An offline worker failed.")
        if not released:
            raise RuntimeError("Workers exited before the start barrier was released.")
        record_attempt()
        merge(run_dir)
        return json.loads((run_dir / "report.json").read_text())
    finally:
        record_attempt()
        stop(children)
        for log in logs:
            log.close()


def safe_relative(relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe artifact path: {relative}")
    return path


def atomic_write_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def write_benchmarks(files, target_root, splits):
    """Write frozen references atomically; CHECKSUMS last so partial uploads stay unusable."""
    from singlish.data.decontaminate import load_benchmarks
    target_root = Path(target_root)
    ordered = sorted(files, key=lambda name: (Path(name).name == "CHECKSUMS", name))
    for relative in ordered:
        target = target_root / safe_relative(relative)
        payload = files[relative]
        if target.exists():
            if target.read_bytes() != payload:
                raise ValueError(f"Existing benchmark differs; do not mutate frozen references: {relative}")
            continue
        atomic_write_bytes(target, payload)
    return load_benchmarks(target_root, splits)[1]


def fetch(paths, read_file, prefix, destination):
    """Download run files below prefix into a new local directory."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    prefix = Path(prefix)
    for remote in paths:
        relative = safe_relative(Path(remote.lstrip("/")).relative_to(prefix))
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            for chunk in read_file(remote):
                stream.write(chunk)
