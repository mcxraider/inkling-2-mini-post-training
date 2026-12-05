import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import re
import tempfile

import yaml
from jinja2 import Environment, StrictUndefined

from singlish.data.decontaminate import load_benchmarks, normalize_prompt
from singlish.data.schema import validate_sft_example
from singlish.eval import multilingual_bench as mb
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT


LABEL = "SFT translation holdout"


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", config.get("release", "")):
        raise ValueError("Invalid holdout release.")
    if config.get("selection") != {"mix": "singlish", "task": "en2sg", "subtype": "rewrite"}:
        raise ValueError("Holdout selection must be singlish/en2sg/rewrite.")
    if config.get("reasoning_effort") != "none" or type(config.get("seed")) is not int:
        raise ValueError("Holdout requires reasoning_effort none and an integer seed.")
    return config


def identity(config, root=PROJECT_ROOT):
    return {"kind": "sft_holdout", "config": config,
            "template_sha256": mb.sha256_file(Path(root) / config["prompt"]),
            "user_pool_sha256": mb.sha256_file(Path(root) / config["user_pool"])}


def verify(directory, config, root=PROJECT_ROOT):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("identity") != identity(config, root):
        raise ValueError("Holdout identity changed or publication incomplete; use a fresh release.")
    mb.verify_files(directory, manifest["files"])
    return manifest


def translation(provenance):
    return all(provenance.get(k) == v for k, v in {"mix": "singlish", "task": "en2sg", "subtype": "rewrite"}.items())


def source_text(provenance):
    text = (provenance.get("source_generation") or {}).get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{provenance.get('id')}: missing original English source_generation.text.")
    return text


def validate_user(provenance, conversation, pool):
    text = source_text(provenance)
    index = (provenance.get("prompt_templates") or {}).get("user")
    if type(index) is not int or not 0 <= index < len(pool["user"]):
        raise ValueError(f"{provenance.get('id')}: invalid user-template index.")
    if provenance.get("register") not in {"light", "medium", "heavy"}:
        raise ValueError(f"{provenance.get('id')}: invalid Singlish register.")
    template = Environment(undefined=StrictUndefined).from_string(pool["user"][index])
    expected = template.render(content=text, register=provenance["register"]).strip()
    if conversation["messages"][0]["content"] != expected:
        raise ValueError(f"{provenance.get('id')}: user template does not reproduce the SFT prompt.")
    return text


def publish_screening(directory, benchmark_root, manifest):
    from singlish.data.mix import release_lock

    directory, benchmark_root = Path(directory), Path(benchmark_root)
    relative = (directory / "singlish/samples.jsonl").relative_to(benchmark_root).as_posix()
    checksum = manifest["files"]["seat_en2sg:samples"]["sha256"]
    with release_lock(benchmark_root / ".sft-holdout-checksums.lock"):
        index = benchmark_root / "CHECKSUMS"
        entries = {}
        if index.exists():
            load_benchmarks(benchmark_root)
            for line in index.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    digest, name = line.split(maxsplit=1)
                    name = name.lstrip(" *")
                    if name in entries:
                        raise ValueError(f"Duplicate CHECKSUMS entry: {name}")
                    entries[name] = digest.lower()
        if relative in entries and entries[relative] != checksum:
            raise ValueError(f"Conflicting CHECKSUMS entry: {relative}")
        entries[relative] = checksum
        payload = "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())).encode()
        if not index.exists() or index.read_bytes() != payload:
            with tempfile.NamedTemporaryFile(dir=benchmark_root, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            os.replace(temporary, index)


def prepare(config, root=PROJECT_ROOT):
    from singlish.data import eval_prepare as ep
    from singlish.data.mix import group_records, release_lock

    root = Path(root)
    processed = root / config["processed_dir"]
    source_manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete":
        raise ValueError("SFT preparation manifest is not complete.")
    inputs = {processed / "manifest.json": mb.sha256_file(processed / "manifest.json")}
    for name, checksum in source_manifest["files"].items():
        inputs[processed / name] = checksum
    for split in ("train", "test"):
        path = root / config[f"{split}_input"]
        expected = source_manifest["split_files"].get(config[f"{split}_input"])
        if expected is None:
            raise ValueError(f"{path}: not recorded in SFT preparation manifest.")
        inputs[path] = expected
    groups_path = root / source_manifest["config"]["input"]
    groups_path = groups_path.parent / "groups.jsonl"
    inputs[groups_path] = source_manifest["groups_sha256"]
    for path, checksum in inputs.items():
        if mb.sha256_file(path) != checksum:
            raise ValueError(f"SFT input checksum mismatch: {path}")
    assignments = list(read_jsonl(processed / "assignments.jsonl"))
    cleaned = list(read_jsonl(processed / "cleaned.jsonl"))
    if len(assignments) != len(cleaned) or len({a["id"] for a in assignments}) != len(assignments):
        raise ValueError("SFT assignments must align with cleaned rows and have unique IDs.")
    for index, assignment in enumerate(assignments, 1):
        if assignment["row"] != index or assignment.get("split") not in {"train", "test"}:
            raise ValueError("SFT assignment row indices or split names are invalid.")
        if assignment["provenance"].get("id") != assignment["id"]:
            raise ValueError("SFT assignment provenance ID mismatch.")
    for split in ("train", "test"):
        selected = [cleaned[a["row"] - 1] for a in assignments if a["split"] == split]
        rows = list(read_jsonl(root / config[f"{split}_input"]))
        if rows != selected or len(rows) != source_manifest["counts"][split]:
            raise ValueError(f"SFT {split} rows do not align with assignments and cleaned records.")
    splits = {a["id"]: a["split"] for a in assignments}
    records = [a["provenance"] for a in assignments]
    for group in group_records(records, list(read_jsonl(groups_path))).values():
        if len({splits[r["id"]] for r in group}) > 1:
            raise ValueError("Related source, contrast or duplicate group crosses SFT splits.")
    blocked = {}
    for assignment in assignments:
        if assignment["split"] == "train" and translation(assignment["provenance"]):
            blocked.setdefault(normalize_prompt(source_text(assignment["provenance"])), []).append("train")
    seat_config = ep.load_eval_config(root / config["seat_config"])
    edges = None
    for split in ("dev", "test"):
        selected = ep.select_eval_split(seat_config, split)
        directory = ep.eval_set_dir(selected, root / config["data_root"])
        manifest = ep.verify_eval_set(directory, ep.data_identity(selected, root))
        for entry in manifest["files"].values():
            inputs[directory / entry["path"]] = entry["sha256"]
        inputs[directory / "manifest.json"] = mb.sha256_file(directory / "manifest.json")
        for row in ep.load_eval_set(directory, manifest)["seat_en2sg"]:
            blocked.setdefault(normalize_prompt(row["source_text"]), []).append(f"seat_{split}")
        if split == "test":
            edges = manifest["seat"]["length_bin_edges"]
    pool = yaml.safe_load((root / config["user_pool"]).read_text(encoding="utf-8"))
    template = Environment(undefined=StrictUndefined, keep_trailing_newline=False, autoescape=False).from_string(
        (root / config["prompt"]).read_text(encoding="utf-8"))
    samples, prompts, audit, exclusions = [], [], [], []
    eligible = 0
    for assignment in assignments:
        provenance = assignment["provenance"]
        if assignment["split"] != "test" or not translation(provenance):
            continue
        eligible += 1
        conversation = cleaned[assignment["row"] - 1]
        validate_sft_example({"id": assignment["id"], **conversation})
        if [m["role"] for m in conversation["messages"]] != ["user", "assistant"]:
            raise ValueError(f"{assignment['id']}: expected one user/assistant pair.")
        text = validate_user(provenance, conversation, pool)
        key = normalize_prompt(text)
        if key in blocked:
            exclusions.append({"id": assignment["id"], "reasons": sorted(set(blocked[key])), "source_text": text})
            continue
        blocked[key] = ["supplement_duplicate"]
        sample_id = f"sft_holdout:{assignment['id']}"
        reference = conversation["messages"][-1]["content"]
        samples.append({"sample_id": sample_id, "row_index": assignment["row"] - 1, "source_text": text,
                        "reference": reference, "length_chars": len(text), "length_bin": bisect_right(edges, len(text))})
        prompts.append({"sample_id": sample_id, "prompt": template.render(text=text), "reference": reference})
        audit.append({"sample_id": sample_id, **assignment})
    if not samples:
        raise ValueError("No eligible non-overlapping translation test examples.")
    directory = root / config["eval_set_root"]
    payloads = {"seat_en2sg:samples": ("singlish/samples.jsonl", mb.encode_jsonl(samples)),
                "seat_en2sg:prompts": ("singlish/prompts.jsonl", mb.encode_jsonl(prompts)),
                "provenance": ("singlish/provenance.jsonl", mb.encode_jsonl(audit)),
                "exclusions": ("singlish/exclusions.jsonl", mb.encode_jsonl(exclusions))}
    manifest = {"status": "complete", "identity": identity(config, root), "release": config["release"],
                "label": LABEL, "reasoning_effort": "none", "folders": {"seat_en2sg": "singlish"},
                "counts": {"seat_en2sg": len(samples)}, "selection": {"test": source_manifest["counts"]["test"],
                "eligible": eligible, "excluded": len(exclusions), "accepted": len(samples)},
                "length_bin_edges": edges, "inputs": {str(p.relative_to(root)): h for p, h in inputs.items()},
                "files": {k: {"path": name, "sha256": mb.sha256_bytes(data)} for k, (name, data) in payloads.items()}}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with release_lock(directory.parent / f".{directory.name}.lock"):
        if directory.exists():
            old = verify(directory, config, root)
            if old != manifest:
                raise ValueError("Holdout inputs changed; use a fresh release.")
        else:
            with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".sft-holdout-") as temporary:
                stage = Path(temporary) / "release"
                stage.mkdir()
                for name, data in payloads.values():
                    path = stage / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                for path, checksum in inputs.items():
                    if mb.sha256_file(path) != checksum:
                        raise ValueError(f"Input changed during preparation: {path}")
                if identity(config, root) != manifest["identity"]:
                    raise ValueError("Prompt inputs changed during preparation.")
                mb.write_json(stage / "manifest.json", manifest)
                os.rename(stage, directory)
    publish_screening(directory, root / config["data_root"] / "benchmarks", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/eval/sft_holdout_v1.yaml")
    args = parser.parse_args(argv)
    manifest = prepare(load_config(args.config))
    print(json.dumps({"release": manifest["release"], **manifest["selection"]}, indent=2))


if __name__ == "__main__":
    main()
