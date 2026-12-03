"""Write and read candidate exports as bounded JSONL shards.

A sharded export is `candidates/part-NNNNN.jsonl` plus `candidates/index.json`, which is
written last and lists every shard with its record count and checksum. Runs exported
before sharding keep a single `candidates.jsonl`; readers fall back to it.
"""

from hashlib import sha256
from itertools import chain, islice
import json
from pathlib import Path
import re

from singlish.utils.io import read_jsonl


SHARD_SIZE = 1000
INDEX = "index.json"
LEGACY = "candidates.jsonl"


def shard_name(number):
    return f"part-{number:05d}.jsonl"


def write_shards(directory, lines, shard_size=SHARD_SIZE):
    """Write `lines` (newline-terminated) into ceil(N / shard_size) shards; return the index."""
    from singlish.data.generate import atomic_write, write_json

    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be a positive integer.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lines = iter(lines)
    shards = []
    while chunk := list(islice(lines, shard_size)):
        name = shard_name(len(shards))
        atomic_write(directory / name, chunk)
        shards.append({"path": name, "records": len(chunk), "sha256": sha256("".join(chunk).encode()).hexdigest()})
    index = {"shard_size": shard_size, "records": sum(shard["records"] for shard in shards), "shards": shards}
    write_json(directory / INDEX, index)
    listed = {shard["path"] for shard in shards}
    for stale in directory.glob("part-*.jsonl"):
        if stale.name not in listed:
            stale.unlink()
    return index


def has_candidates(run_dir):
    run_dir = Path(run_dir)
    return (run_dir / "candidates" / INDEX).is_file() or (run_dir / LEGACY).is_file()


def candidate_files(run_dir):
    """Shard paths from the index, else the legacy single file, else []."""
    run_dir = Path(run_dir)
    index_path = run_dir / "candidates" / INDEX
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        paths = [index_path.parent / shard["path"] for shard in index["shards"]]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError(f"Candidate shards listed in {index_path} are missing: {', '.join(missing)}")
        for shard, path in zip(index["shards"], paths):
            expected = shard.get("sha256")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"Invalid checksum for candidate shard {path} in {index_path}")
            with path.open("rb") as source:
                actual = sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    actual.update(chunk)
            if actual.hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for candidate shard {path} in {index_path}")
        return paths
    legacy = run_dir / LEGACY
    return [legacy] if legacy.is_file() else []


def read_candidates(run_dir):
    return chain.from_iterable(read_jsonl(path) for path in candidate_files(run_dir))
