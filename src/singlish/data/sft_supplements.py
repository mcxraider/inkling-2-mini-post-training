from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

from singlish.data import eval_prepare as ep
from singlish.data.decontaminate import load_benchmarks, normalize_prompt
from singlish.data.mix import group_records, release_lock
from singlish.data.schema import validate_sft_example
from singlish.eval import multilingual_bench as mb
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def checked_jsonl(path, checksum, inputs):
    path = Path(path)
    if file_hash(path) != checksum:
        raise ValueError(f"Input checksum mismatch: {path}")
    inputs[path] = checksum
    return list(read_jsonl(path))


def load_base(directory, inputs):
    directory = Path(directory)
    path = directory / "manifest.json"
    inputs[path] = file_hash(path)
    manifest = json.loads(path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Base SFT release is incomplete.")
    files = {name: checked_jsonl(directory / name, checksum, inputs) for name, checksum in manifest["files"].items()}
    cleaned, assignments, audits = (files[name] for name in ("cleaned.jsonl", "assignments.jsonl", "reasoning_audit.jsonl"))
    if not len(cleaned) == len(assignments) == len(audits) == manifest["records"]:
        raise ValueError("Base SFT rows, assignments and audits are not aligned.")
    ids = [a["id"] for a in assignments]
    if len(set(ids)) != len(ids) or ids != [a["id"] for a in audits]:
        raise ValueError("Base SFT IDs are duplicated or audits are misaligned.")
    for index, (row, assignment) in enumerate(zip(cleaned, assignments, strict=True), 1):
        if assignment["row"] != index or assignment["provenance"].get("id") != assignment["id"]:
            raise ValueError("Base SFT assignment row or provenance ID mismatch.")
        if assignment["split"] not in {"train", "test"} or set(row) != {"messages"}:
            raise ValueError("Invalid base SFT split or export format.")
        validate_sft_example({"id": assignment["id"], **row})
    for split in ("train", "test"):
        path = Path(manifest["config"][f"{split}_output"])
        rows = checked_jsonl(path, manifest["split_files"][str(path)], inputs)
        selected = [r for r, a in zip(cleaned, assignments, strict=True) if a["split"] == split]
        if rows != selected or len(rows) != manifest["counts"][split]:
            raise ValueError(f"Base SFT {split} rows do not match assignments.")
    groups_path = Path(manifest["config"]["input"]).parent / "groups.jsonl"
    groups = checked_jsonl(groups_path, manifest["groups_sha256"], inputs)
    splits = {a["id"]: a["split"] for a in assignments}
    for group in group_records([a["provenance"] for a in assignments], groups).values():
        if len({splits[r["id"]] for r in group}) != 1:
            raise ValueError("Base SFT related group crosses splits.")
    return manifest, cleaned, assignments, audits


def benchmark_inputs(config, inputs):
    eval_config = ep.load_eval_config(config["eval_config"])
    inputs[Path(config["eval_config"])] = file_hash(config["eval_config"])
    data_root = Path(config["data_root"])
    benchmark_root = data_root / "benchmarks"
    load_benchmarks(benchmark_root)
    index = benchmark_root / "CHECKSUMS"
    inputs[index] = file_hash(index)
    for line in index.read_text().splitlines():
        if line.strip():
            checksum, name = line.split(maxsplit=1)
            inputs[benchmark_root / name.lstrip(" *")] = checksum.lower()
    base = data_root / eval_config["eval_set_root"]
    release = ep.verify_eval_set(base, ep.data_identity({**eval_config, "eval_split": None}))
    inputs[base / "manifest.json"] = file_hash(base / "manifest.json")
    for entry in release["files"].values():
        inputs[base / entry["path"]] = entry["sha256"]
    inventory = json.loads((base / "exposure.json").read_text())
    excluded = set(inventory["mmlu_sample_ids"])
    blocked_texts, loaded = set(), {}
    for split in ("dev", "test"):
        selected = ep.select_eval_split(eval_config, split)
        directory = ep.eval_set_dir(selected, data_root)
        manifest = ep.verify_eval_set(directory, ep.data_identity(selected))
        inputs[directory / "manifest.json"] = file_hash(directory / "manifest.json")
        for entry in manifest["files"].values():
            inputs[directory / entry["path"]] = entry["sha256"]
        loaded[split] = ep.load_eval_set(directory, manifest)
        for code in ("ms", "zh"):
            for row in loaded[split][ep.mmlu_name(code)]:
                excluded.add(row["sample_id"])
                blocked_texts.add(question_key(row))
    for reference in inventory["references"]:
        prompt = reference.get("prompt", "")
        if prompt:
            blocked_texts.add(normalize_prompt(prompt))
    return eval_config, loaded, excluded, blocked_texts


def question_key(row):
    return normalize_prompt("\n".join(str(row[field]) for field in mb.MMLU_FIELDS if field != "answer"))


def conversation(prompt, reference):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": reference}]}


def freeze_mmlu(config, eval_config, excluded, blocked_texts, inputs, fetch=None):
    directory = Path(config["supplement_dir"])
    blocked_texts = set(blocked_texts)
    count = config["mmlu_per_language"]
    if type(count) is not int or count < 1:
        raise ValueError("mmlu_per_language must be a positive integer.")
    spec = deepcopy(eval_config["datasets"]["global_mmlu"])
    spec["n_samples"] = count
    if set(spec["languages"]) != {"ms", "zh"} or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
        raise ValueError("MMLU requires ms/zh and a full pinned revision.")
    template_hashes = {code: file_hash(PROJECT_ROOT / path) for code, path in spec["languages"].items()}
    for path in spec["languages"].values():
        inputs[PROJECT_ROOT / path] = file_hash(PROJECT_ROOT / path)
    identity = {"spec": spec, "seed": config["seed"], "templates": template_hashes,
                "excluded_ids": sorted(excluded), "blocked_texts_sha256": sha256(mb.encode_jsonl(sorted(blocked_texts))).hexdigest(),
                "benchmark_inputs": {str(p): h for p, h in sorted(inputs.items(), key=lambda item: str(item[0]))}}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with release_lock(directory.parent / f".{directory.name}.lock"):
        if directory.exists():
            manifest = json.loads((directory / "manifest.json").read_text())
            if manifest.get("status") != "complete" or manifest.get("identity") != identity:
                raise ValueError("Frozen MMLU identity changed; use a fresh supplement directory.")
            rows = checked_jsonl(directory / "rows.jsonl", manifest["files"]["rows.jsonl"], inputs)
        else:
            fetch = fetch or mb.hf_fetch
            tables, sources = {}, {}
            for code in sorted(spec["languages"]):
                path = fetch(spec["dataset_id"], spec["file_pattern"].format(code=code, split=spec["split"]), spec["revision"])
                source_rows = mb.read_table(path)
                table = {row["sample_id"]: row for row in source_rows}
                if len(table) != len(source_rows):
                    raise ValueError(f"Global-MMLU {code} has duplicate IDs.")
                sources[code] = file_hash(path)
                blocked_texts.update(question_key(row) for sid, row in table.items() if sid in excluded)
                tables[code] = table
            duplicate_ids = {sid for table in tables.values() for sid, row in table.items()
                             if question_key(row) in blocked_texts}
            eligible, seen = {}, {code: set() for code in tables}
            for sid in sorted(set.intersection(*(set(t) for t in tables.values()))):
                if sid in excluded or sid in duplicate_ids:
                    continue
                keys = {code: question_key(table[sid]) for code, table in tables.items()}
                if any(key in seen[code] for code, key in keys.items()):
                    continue
                eligible[sid] = keys
                for code, key in keys.items():
                    seen[code].add(key)
            filtered = {code: {sid: table[sid] for sid in eligible} for code, table in tables.items()}
            selected, selection = ep.select_mmlu(filtered, spec, config["seed"])
            rows = []
            for code in sorted(selected):
                prompts = ep.render_prompts(eval_config, ep.mmlu_name(code), selected[code])
                for sample, prompt in zip(selected[code], prompts, strict=True):
                    rows.append({"id": f"global_mmlu:{code}:{sample['sample_id']}", "source": f"global_mmlu_{code}",
                                 "split": "train", "provenance": {**sample, "dataset_id": spec["dataset_id"],
                                 "revision": spec["revision"], "dataset_split": spec["split"], "source_sha256": sources[code]},
                                 **conversation(prompt["prompt"], sample["reference"])})
            payload = mb.encode_jsonl(rows)
            manifest = {"status": "complete", "identity": identity, "source_sha256": sources, "selection": selection,
                        "duplicate_excluded_ids": sorted(duplicate_ids), "counts": {code: count for code in selected},
                        "files": {"rows.jsonl": sha256(payload).hexdigest()}}
            with tempfile.TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temporary:
                stage = Path(temporary) / "release"
                stage.mkdir()
                (stage / "rows.jsonl").write_bytes(payload)
                for path, checksum in inputs.items():
                    if file_hash(path) != checksum:
                        raise ValueError(f"Input changed during supplement selection: {path}")
                (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
                os.rename(stage, directory)
            rows = checked_jsonl(directory / "rows.jsonl", sha256(payload).hexdigest(), inputs)
    inputs[directory / "manifest.json"] = file_hash(directory / "manifest.json")
    ids_by_language = {code: {r["provenance"]["sample_id"] for r in rows if r["provenance"]["language"] == code} for code in ("ms", "zh")}
    if len(rows) != 2 * count or any(len(ids) != count or ids & excluded for ids in ids_by_language.values()) or ids_by_language["ms"] != ids_by_language["zh"]:
        raise ValueError("Frozen MMLU counts, alignment or exclusions are invalid.")
    return rows


def prepare_additive(config, tokenizer=None):
    from singlish.data import prepare_sft as ps

    for path in (config["processed_dir"], config["train_output"], config["test_output"]):
        if Path(path).exists():
            raise FileExistsError(f"Release destination already exists: {path}")
    inputs = {}
    base, cleaned, assignments, audits = load_base(config["base_processed_dir"], inputs)
    if config["tokenizer"] != base["config"]["tokenizer"] or config["reasoning_effort"] != "low":
        raise ValueError("Additive release must preserve the base tokenizer and low reasoning effort.")
    benchmark_hashes = {}
    eval_config, loaded, excluded, blocked_texts = benchmark_inputs(config, benchmark_hashes)
    inputs.update(benchmark_hashes)
    seats = loaded["test"][ep.SEAT_NAME]
    if len(seats) != config["seat_test_count"] or len({normalize_prompt(r['source_text']) for r in seats}) != len(seats):
        raise ValueError("SEAT test count or source uniqueness mismatch.")
    train_sources = set()
    for row, assignment in zip(cleaned, assignments, strict=True):
        if assignment["split"] == "train":
            train_sources.add(normalize_prompt(row["messages"][0]["content"]))
            source = (assignment["provenance"].get("source_generation") or {}).get("text")
            if source:
                train_sources.add(normalize_prompt(source))
    if any(normalize_prompt(r["source_text"]) in train_sources or normalize_prompt(r["prompt"]) in train_sources for r in seats):
        raise ValueError("SEAT test source overlaps base training data.")
    supplements = freeze_mmlu(config, eval_config, excluded, blocked_texts, benchmark_hashes)
    inputs.update(benchmark_hashes)
    supplements.extend({"id": f"seat:test:{r['sample_id']}", "source": "seat", "split": "test",
                        "provenance": {**r, "dataset_id": eval_config["datasets"]["seat"]["dataset_id"],
                        "revision": eval_config["datasets"]["seat"]["revision"]}, **conversation(r["prompt"], r["reference"])} for r in seats)
    if "mmlu_test_per_language" in config:
        benchmark_ids = []
        train_keys = {normalize_prompt(r["messages"][0]["content"]) for r, a in zip(cleaned, assignments, strict=True) if a["split"] == "train"}
        train_keys.update(question_key(r["provenance"]) for r in supplements if r["split"] == "train")
        for code in ("ms", "zh"):
            rows = loaded["test"][ep.mmlu_name(code)]
            ids = [r["sample_id"] for r in rows]
            if len(rows) != config["mmlu_test_per_language"] or len(set(ids)) != len(ids):
                raise ValueError("MMLU benchmark test count or uniqueness mismatch.")
            benchmark_ids.append(set(ids))
            for row in rows:
                if question_key(row) in train_keys or normalize_prompt(row["prompt"]) in train_keys:
                    raise ValueError("MMLU benchmark overlaps training data.")
                supplements.append({"id": f"global_mmlu:test:{code}:{row['sample_id']}",
                                    "source": f"global_mmlu_test_{code}", "split": "test",
                                    "provenance": {**row, "dataset_id": eval_config["datasets"]["global_mmlu"]["dataset_id"],
                                                   "revision": eval_config["datasets"]["global_mmlu"]["revision"]},
                                    **conversation(row["prompt"], row["reference"])})
        if benchmark_ids[0] != benchmark_ids[1]:
            raise ValueError("MMLU benchmark language IDs are not aligned.")
    ids = [a["id"] for a in assignments] + [r["id"] for r in supplements]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate SFT record IDs.")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"]["model"], revision=config["tokenizer"]["revision"], trust_remote_code=False)
    template_hash = sha256(str(tokenizer.chat_template).encode()).hexdigest()
    if template_hash != base["tokenizer"]["chat_template_sha256"]:
        raise ValueError("Native chat template differs from base release.")
    samples = []
    for record in supplements:
        output = conversation(record["messages"][0]["content"], record["messages"][-1]["content"])
        validate_sft_example({"id": record["id"], **output})
        rendered = ps.native_render(tokenizer, output["messages"], config["reasoning_effort"])
        length = len(tokenizer(output["messages"][-1]["content"], add_special_tokens=False)["input_ids"])
        sequence = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        cutoffs = base["length_cutoffs"]
        length_bin = "short" if length <= cutoffs["short_max"] else "medium" if length <= cutoffs["medium_max"] else "long"
        cleaned.append(output)
        assignments.append({"id": record["id"], "row": len(cleaned), "split": record["split"], "source": record["source"],
                            "length_bin": length_bin, "answer_tokens": length, "sequence_tokens": sequence,
                            "provenance": {"id": record["id"], **record["provenance"]}})
        audits.append({"id": record["id"], "original_reasoning": "", "sanitized_reasoning": "", "removed_sentences": [],
                       "answer_unwrapped": False, "warnings": ["missing_reasoning"] + (["sequence_exceeds_report_length"] if sequence > config["report_sequence_length"] else [])})
        if record["source"] not in {s["source"] for s in samples}:
            samples.append({"id": record["id"], "source": record["source"], "rendered": rendered})
    for audit, assignment in zip(audits, assignments, strict=True):
        warnings = [w for w in audit["warnings"] if w != "sequence_exceeds_report_length"]
        if assignment["sequence_tokens"] > config["report_sequence_length"]:
            warnings.append("sequence_exceeds_report_length")
        audit["warnings"] = warnings
    import transformers
    result = {"status": "complete", "config": config, "records": len(cleaned), "base_records": base["records"],
              "inputs": {str(p): h for p, h in inputs.items()}, "groups_sha256": base["groups_sha256"],
              "tokenizer": {**config["tokenizer"], "transformers_version": transformers.__version__, "chat_template_sha256": template_hash},
              "length_cutoffs": base["length_cutoffs"], "counts": dict(Counter(a["split"] for a in assignments)),
              "source_counts": {source: dict(Counter(a["split"] for a in assignments if a.get("source", "kimi") == source))
                                for source in sorted({a.get("source", "kimi") for a in assignments})},
              "length_bin_counts": dict(Counter(a["length_bin"] for a in assignments)),
              "split_bin_counts": {split: dict(Counter(a["length_bin"] for a in assignments if a["split"] == split)) for split in ("train", "test")},
              "sanitization": {"modified_traces": sum(bool(a["removed_sentences"]) for a in audits),
                               "removed_sentences": sum(len(a["removed_sentences"]) for a in audits),
                               "empty_reasoning": sum(not a["sanitized_reasoning"].strip() for a in audits),
                               "unwrapped_answers": sum(a["answer_unwrapped"] for a in audits)},
              "sequence_lengths": {"maximum": max(a["sequence_tokens"] for a in assignments),
                                   "above_report_length": sum(a["sequence_tokens"] > config["report_sequence_length"] for a in assignments)}}
    return ps.publish_prepared(config, cleaned, audits, assignments, samples, result, inputs)
