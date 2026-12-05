"""Export indexed Kimi candidate shards into a flat, checksummed directory."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

from singlish.data.shards import candidate_files, shard_name


def export_generated(root, output, exclude=()):
    """Copy indexed Kimi shards in run and index order to a new directory.

    Excluded names refer to immediate child directories of root. Source shard
    checksums are verified, and the output index records counts, checksums,
    source paths and source-index checksums. The completed export is published
    only after verification; an existing output directory is never replaced.
    """
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f"Export destination already exists: {output}")
    excluded = set(exclude)
    runs = [path for path in sorted(root.iterdir())
            if path.is_dir() and path.name not in excluded and path.resolve() != output.resolve()
            and (path / "kimi/candidates/index.json").is_file()]
    if not runs:
        raise ValueError(f"No indexed Kimi candidate runs found in {root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        shards = []
        source_indexes = []
        for run in runs:
            directory = run / "kimi"
            index_path = directory / "candidates/index.json"
            index_bytes = index_path.read_bytes()
            index = json.loads(index_bytes)
            files = candidate_files(directory)
            source_indexes.append({"run": run.name, "sha256": sha256(index_bytes).hexdigest()})
            for source, entry in zip(files, index["shards"], strict=True):
                name = shard_name(len(shards))
                target = staging / name
                shutil.copyfile(source, target)
                digest = sha256(target.read_bytes()).hexdigest()
                if digest != entry["sha256"]:
                    raise ValueError(f"Checksum mismatch while copying {source}")
                shards.append({"path": name, "records": entry["records"], "sha256": digest,
                               "source_run": run.name, "source_path": f"kimi/candidates/{entry['path']}"})
            if index_path.read_bytes() != index_bytes:
                raise ValueError(f"Source index changed during export: {index_path}")
        result = {"records": sum(shard["records"] for shard in shards), "shards": shards,
                  "source_indexes": source_indexes}
        (staging / "index.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Export destination already exists: {output}")
        os.rename(staging, output)
    return result


def main():
    """Parse export options and report the published shard and record counts."""
    parser = argparse.ArgumentParser(description="Export generated Kimi candidate shards into one folder.")
    parser.add_argument("--root", default="data/generated")
    parser.add_argument("--output", default="data/generated/combined")
    parser.add_argument("--exclude", action="append", default=[], metavar="RUN")
    args = parser.parse_args()
    result = export_generated(args.root, args.output, args.exclude)
    print(f"Exported {result['records']} records in {len(result['shards'])} shards to {args.output}")


if __name__ == "__main__":
    main()
