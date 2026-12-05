"""Run exact and fuzzy deduplication without model or provider dependencies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import yaml

from singlish.data.dedup import ALGORITHM, DATATROVE_VERSION, deduplicate, exact_deduplicate, fuzzy_deduplicate, validate_dedup_spec
from singlish.data.schema import validate_sft_example
from singlish.data.shards import candidate_files
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT, load_experiment


FILES = {"survivors.jsonl", "decisions.jsonl", "groups.jsonl"}
PRE = "pre-dedup-candidates.jsonl"
POST = "post-dedup-candidates.jsonl"
RELEASE_FILES = FILES | {PRE, POST}
EXCLUDED = RELEASE_FILES | {"manifest.json"}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_output(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "complete" or set(manifest.get("files", {})) not in (FILES, RELEASE_FILES):
        raise ValueError(f"Incomplete deduplication output: {directory}")
    for name, expected in manifest["files"].items():
        if checksum(directory / name) != expected:
            raise ValueError(f"Checksum mismatch: {directory / name}")
    for name, expected in manifest.get("intermediates", {}).items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or checksum(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")
    return manifest


def load_inputs(inputs):
    paths, identities, decisions, groups = [], {}, [], []
    for entry in inputs:
        path = Path(entry).resolve()
        if path.is_dir():
            manifest = verify_output(path)
            identities[str(path / "manifest.json")] = checksum(path / "manifest.json")
            identities.update({str(path / name): value for name, value in manifest["files"].items()})
            paths.append(path / "survivors.jsonl")
            decisions.extend(read_jsonl(path / "decisions.jsonl"))
            groups.extend(read_jsonl(path / "groups.jsonl"))
        else:
            if path.name.startswith("part-") and path.parent.name == "candidates":
                verified = candidate_files(path.parent.parent)
                if path not in verified:
                    raise ValueError(f"Shard is not in its checksummed index: {path}")
                identities[str(path.parent / "index.json")] = checksum(path.parent / "index.json")
            paths.append(path)
            identities[str(path)] = checksum(path)
    records, seen = [], {}
    for path in paths:
        for record in read_jsonl(path):
            validate_sft_example(record)
            key = record["id"]
            if key in seen:
                if seen[key] != record:
                    raise ValueError(f"Conflicting content for ID {key}")
                continue
            seen[key] = record
            records.append(record)
    return records, decisions, groups, identities


def folder_shards(folder, expected_shards):
    if type(expected_shards) is not int or expected_shards < 1:
        raise ValueError("expected_shards must be a positive integer.")
    if not folder.is_dir():
        raise ValueError(f"Input folder does not exist: {folder}")
    paths = sorted(path for path in folder.glob("*.jsonl") if path.is_file() and path.name not in EXCLUDED)
    if len(paths) != expected_shards:
        raise ValueError(f"Expected {expected_shards} JSONL shards in {folder}; found {len(paths)}.")
    return paths


def folder_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_sft_example(row)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield line_number, row


def scan_folder(folder, expected_shards):
    paths = folder_shards(folder, expected_shards)
    inventory, seen = [], {}
    for path in paths:
        original_checksum = checksum(path)
        count = 0
        for line_number, row in folder_rows(path):
            key = row["id"]
            if key in seen:
                raise ValueError(f"{path}:{line_number}: repeated record ID {key!r}; first seen at {seen[key]}.")
            seen[key] = f"{path}:{line_number}"
            count += 1
        if not count:
            raise ValueError(f"Empty input shard: {path}")
        if checksum(path) != original_checksum:
            raise ValueError(f"Input shard changed during validation: {path}")
        inventory.append({"path": str(path), "records": count, "sha256": original_checksum})
    index_path = folder / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if not isinstance(index, dict):
            raise ValueError(f"Invalid shard index: {index_path}")
        entries = index.get("shards", [])
        if not isinstance(entries, list) or any(not isinstance(item, dict) or not isinstance(item.get("path"), str) for item in entries):
            raise ValueError(f"Invalid shard index: {index_path}")
        indexed = {item.get("path"): item for item in entries}
        if len(indexed) != len(entries) or set(indexed) != {path.name for path in paths}:
            raise ValueError(f"Shard index inventory mismatch: {index_path}")
        for item in inventory:
            entry = indexed[Path(item["path"]).name]
            if entry.get("sha256") != item["sha256"] or entry.get("records") != item["records"]:
                raise ValueError(f"Shard index checksum/count mismatch: {item['path']}")
        if index.get("records") != sum(item["records"] for item in inventory):
            raise ValueError(f"Shard index total count mismatch: {index_path}")
    return paths, inventory


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def run(stage, inputs, output, spec, *, input_folder=None, expected_shards=16, check=False):
    if stage not in {"exact", "fuzzy", "all"}:
        raise ValueError(f"Unknown deduplication stage: {stage}")
    if inputs and input_folder is not None:
        raise ValueError("Use either --input or --input-folder, not both.")
    spec = validate_dedup_spec(spec)
    folder = Path(input_folder).resolve() if input_folder is not None else None
    if folder is not None:
        paths, inventory = scan_folder(folder, expected_shards)
        identities = {item["path"]: item["sha256"] for item in inventory}
        source = {"input_folder": str(folder), "expected_shards": expected_shards, "shards": inventory}
        index_path = folder / "index.json"
        index_checksum = checksum(index_path) if index_path.exists() else None
        source["index_sha256"] = index_checksum
        count = sum(item["records"] for item in inventory)
        previous_decisions, previous_groups = [], []
    else:
        if not inputs:
            raise ValueError("Provide --input-folder or --input.")
        records, previous_decisions, previous_groups, identities = load_inputs(inputs)
        source = {}
        count = len(records)
    identity = {"stage": stage, "inputs": identities, "source": source, "deduplication": spec,
                "algorithm": ALGORITHM, "datatrove": DATATROVE_VERSION,
                "implementation": {name: checksum(Path(__file__).with_name(name)) for name in (
                    "dedup.py", "datatrove_dedup.py", "dedup_cli.py", "answer_format.py", "decontaminate.py", "schema.py")}}
    output = Path(output).resolve()
    if any(path == output or output in path.parents for path in map(Path, identities)):
        raise ValueError("Output must not contain an input.")
    if folder is not None and (output == folder or folder in output.parents):
        raise ValueError("Output must be outside the input folder.")
    if output.exists():
        manifest = verify_output(output)
        if manifest.get("identity") != identity:
            raise ValueError("Output belongs to different inputs/settings; choose a fresh output directory.")
        return manifest
    if check:
        return {"status": "checked", "input_records": count, "identity": identity}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dedup-", dir=output.parent) as temporary:
        staged = Path(temporary) / "release"
        staged.mkdir()
        if folder is not None:
            write_rows(staged / PRE, (row for path in paths for _, row in folder_rows(path)))
            current_index = checksum(index_path) if index_path.exists() else None
            if (folder_shards(folder, expected_shards) != paths or current_index != index_checksum
                    or any(checksum(Path(item["path"])) != item["sha256"] for item in inventory)):
                raise ValueError("Input shards changed during assembly; retry with stable inputs.")
        else:
            write_rows(staged / PRE, records)
        records = list(read_jsonl(staged / PRE))
        if len(records) != count:
            raise ValueError("Merged input count differs from the source inventory.")
        if stage == "exact":
            kept, decisions, groups = exact_deduplicate(records, artifact_dir=staged / "intermediate" / "exact")
        elif stage == "fuzzy":
            kept, decisions, groups = fuzzy_deduplicate(records, **spec, artifact_dir=staged / "intermediate" / "fuzzy")
        else:
            kept, decisions, groups = deduplicate(records, **spec, artifact_dir=staged / "intermediate")
        decisions = [dict(item, run_id=output.name, round=0) for item in decisions]
        rows = {"survivors.jsonl": kept, "decisions.jsonl": previous_decisions + decisions,
                "groups.jsonl": previous_groups + [{"ids": link} for link in groups]}
        for name, values in rows.items():
            write_rows(staged / name, values)
        shutil.copyfile(staged / "survivors.jsonl", staged / POST)
        manifest = {"status": "complete", "identity": identity, "input_records": count,
                    "merged_input": {"path": PRE, "records": count, "sha256": checksum(staged / PRE)},
                    "retained": len(kept), "removed": count - len(kept),
                    "decisions": len(decisions), "cumulative_decisions": len(rows["decisions.jsonl"]),
                    "files": {name: checksum(staged / name) for name in sorted(RELEASE_FILES)},
                    "intermediates": {str(path.relative_to(staged)): checksum(path)
                        for path in sorted((staged / "intermediate").rglob("*")) if path.is_file()}}
        (staged / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        staged.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("exact", "fuzzy", "all"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", action="append")
    source.add_argument("--input-folder", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_experiment(args.config)
        folder = args.input_folder
        if folder is None and not args.input and config.get("input_folder"):
            folder = PROJECT_ROOT / config["input_folder"]
        output = args.output_dir or (PROJECT_ROOT / config["output_dir"] if config.get("output_dir") else None)
        if output is None:
            raise ValueError("Provide --output-dir or configure output_dir.")
        manifest = run(args.stage, args.input, output, config.get("deduplication"), input_folder=folder,
                       expected_shards=config.get("expected_shards", 16), check=args.check)
        print(json.dumps(manifest, ensure_ascii=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
