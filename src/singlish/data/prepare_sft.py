import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from random import Random
import re
import tempfile
import time

import pysbd
import yaml

from singlish.data.answer_format import OUTPUT_BLOCK, strip_output_block
from singlish.data.mix import group_records, release_lock
from singlish.data.schema import validate_sft_example


FORMAT_RULES = {
    "json": re.compile(r"\bjson\b", re.I),
    "quoted_answer_key": re.compile(r'''["'“‘]answer["'”’]''', re.I),
    "answer_wrapper": re.compile(r"\banswer\s+(?:key|value|string)\b|\bkey\s+(?:named\s+)?answer\b", re.I),
}
SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)


def sanitize_reasoning(text):
    removed = []
    for line in re.finditer(r"[^\r\n]+", text):
        for sentence in SEGMENTER.segment(line.group()):
            start = line.start() + sentence.start
            end = line.start() + sentence.end
            while end > start and text[end - 1].isspace():
                end -= 1
            value = text[start:end]
            rules = [name for name, pattern in FORMAT_RULES.items() if pattern.search(value)]
            if rules:
                removed.append({"start": start, "end": end, "text": value, "rules": rules})
    parts, position = [], 0
    for span in removed:
        parts.append(text[position:span["start"]])
        position = span["end"]
    parts.append(text[position:])
    return "".join(parts), removed


def convert_record(record):
    validate_sft_example(record)
    messages = deepcopy(record["messages"])
    if messages[0]["role"] == "system":
        messages.pop(0)
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("Expected a single user/assistant pair.")
    user, assistant = messages
    original_user = user["content"]
    if not original_user.endswith(OUTPUT_BLOCK):
        raise ValueError("Missing or unmatched trailing output-format instruction.")
    user["content"] = strip_output_block(original_user)
    answer = assistant["content"]
    unwrapped = False
    if answer.lstrip().startswith(("{", "```")) and re.search(r'json|["\']answer["\']', answer, re.I):
        try:
            parsed = json.loads(answer)
        except ValueError as exc:
            raise ValueError("Malformed apparent answer wrapper.") from exc
        if not isinstance(parsed, dict) or set(parsed) != {"answer"} or not isinstance(parsed["answer"], str):
            raise ValueError("Apparent answer wrapper must have exactly one string-valued answer key.")
        answer, unwrapped = parsed["answer"], True
    original = assistant.get("reasoning_content", "")
    sanitized, removed = sanitize_reasoning(original)
    output_assistant = {"role": "assistant", "content": answer}
    if sanitized.strip():
        output_assistant["reasoning_content"] = sanitized
    output = {"messages": [{"role": "user", "content": user["content"]}, output_assistant]}
    validate_sft_example({"id": record["id"], **output})
    audit = {"id": record["id"], "original_reasoning": original, "removed_sentences": removed,
             "sanitized_reasoning": sanitized, "answer_unwrapped": unwrapped,
             "warnings": [] if sanitized.strip() else ["empty_reasoning_after_sanitization" if original.strip() else "missing_reasoning"]}
    return output, audit


def length_bins(lengths):
    if not lengths:
        raise ValueError("No examples to split.")
    ordered = sorted(lengths)
    cutoffs = [ordered[math.ceil(len(ordered) * fraction / 3) - 1] for fraction in (1, 2)]
    if cutoffs[0] == cutoffs[1] or cutoffs[1] == ordered[-1]:
        raise ValueError("Token-length ties prevent three nonempty length bins.")
    return [0 if value <= cutoffs[0] else 1 if value <= cutoffs[1] else 2 for value in lengths], cutoffs


def stratified_split(records, bins, duplicate_groups=(), seed=42):
    if len(records) != len(bins) or len({r["id"] for r in records}) != len(records):
        raise ValueError("Split requires unique IDs and one bin per record.")
    counts = [bins.count(i) for i in range(3)]
    total = math.ceil(len(records) * .05)
    numerators = [total * count for count in counts]
    targets = [value // len(records) for value in numerators]
    for i in sorted(range(3), key=lambda i: (-(numerators[i] % len(records)), i))[:total - sum(targets)]:
        targets[i] += 1
    groups = list(group_records(records, duplicate_groups).values())
    rng = Random(seed)
    if all(len(group) == 1 for group in groups):
        test_ids = set()
        for i, target in enumerate(targets):
            ids = sorted(r["id"] for r, b in zip(records, bins, strict=True) if b == i)
            rng.shuffle(ids)
            test_ids.update(ids[:target])
    else:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        positions = {r["id"]: b for r, b in zip(records, bins, strict=True)}
        groups.sort(key=lambda members: min(r["id"] for r in members))
        matrix = np.array([[sum(positions[r["id"]] == b for r in members) for members in groups] for b in range(3)])
        result = milp(np.array([rng.random() for _ in groups]), integrality=np.ones(len(groups)),
                      bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, targets, targets),
                      options={"time_limit": 60})
        if not result.success:
            raise ValueError("Related groups prevent the requested stratified split or solver timed out.")
        test_ids = {r["id"] for members, selected in zip(groups, result.x, strict=True) if selected > .5 for r in members}
    actual = [sum(r["id"] in test_ids and b == i for r, b in zip(records, bins, strict=True)) for i in range(3)]
    if actual != targets:
        raise ValueError("Stratified split count verification failed.")
    return ["test" if r["id"] in test_ids else "train" for r in records], targets


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def native_render(tokenizer, messages, effort):
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, reasoning_effort=effort)
    assistant = messages[-1]
    if rendered.count("<|content_thinking|>") != int(bool(assistant.get("reasoning_content"))):
        raise ValueError("Unexpected thinking block count in native rendering.")
    if rendered.count("<|message_model|><|content_text|>") != 1:
        raise ValueError("Expected one native assistant answer block.")
    if not rendered.endswith("<|end_message|><|content_model_end_sampling|>"):
        raise ValueError("Unexpected native termination sequence.")
    if "Thinking effort level: 0.2<|end_message|>" not in rendered:
        raise ValueError("Expected native low-effort header.")
    for message in messages:
        for field in ("content", "reasoning_content"):
            if message.get(field) and message[field] not in rendered:
                raise ValueError(f"Native template omitted {field}.")
    return rendered


def prepare_sft(config, tokenizer=None):
    if "base_processed_dir" in config:
        from singlish.data.sft_supplements import prepare_additive
        return prepare_additive(config, tokenizer)
    source = Path(config["input"])
    processed = Path(config["processed_dir"])
    destinations = {name: Path(config[f"{name}_output"]) for name in ("train", "test")}
    for path in (processed, *destinations.values()):
        if path.exists():
            raise FileExistsError(f"Release destination already exists: {path}")
    source_bytes = source.read_bytes()
    manifest_path = source.parent / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    source_manifest = json.loads(manifest_bytes)
    if source_manifest.get("status") != "complete" or source_manifest["files"].get(source.name) != sha256(source_bytes).hexdigest():
        raise ValueError("Dedup manifest is incomplete or input checksum does not match.")
    groups_path = source.parent / "groups.jsonl"
    groups_bytes = groups_path.read_bytes()
    if source_manifest["files"].get(groups_path.name) != sha256(groups_bytes).hexdigest():
        raise ValueError("Dedup groups checksum does not match.")
    groups = [json.loads(line) for line in groups_bytes.splitlines()]
    records, cleaned, audits, errors = [], [], [], []
    for number, line in enumerate(source_bytes.splitlines(), 1):
        try:
            record = json.loads(line)
            output, audit = convert_record(record)
            records.append(record)
            cleaned.append(output)
            audits.append(audit)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"line": number, "error": str(exc)})
    if len({r["id"] for r in records}) != len(records):
        errors.append({"error": "Duplicate record IDs."})
    if errors:
        processed.parent.mkdir(parents=True, exist_ok=True)
        error_path = processed.parent / f"{processed.name}.errors-{time.time_ns()}.jsonl"
        write_jsonl(error_path, errors)
        raise ValueError(f"Conversion blocked by {len(errors)} errors; see {error_path}")
    spec = config["tokenizer"]
    if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
        raise ValueError("Tokenizer revision must be a full pinned commit SHA.")
    if config["reasoning_effort"] != "low":
        raise ValueError("This release requires low reasoning effort.")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], trust_remote_code=False)
    lengths, sequence_lengths, samples = [], [], []
    for index, (record, output, audit) in enumerate(zip(records, cleaned, audits, strict=True)):
        messages = output["messages"]
        lengths.append(len(tokenizer(messages[-1]["content"], add_special_tokens=False)["input_ids"]))
        rendered = native_render(tokenizer, messages, config["reasoning_effort"])
        sequence_lengths.append(len(tokenizer(rendered, add_special_tokens=False)["input_ids"]))
        if sequence_lengths[-1] > config["report_sequence_length"]:
            audit["warnings"].append("sequence_exceeds_report_length")
        if len(samples) < 6:
            samples.append({"id": record["id"], "rendered": rendered})
        if (index + 1) % 1000 == 0:
            print(f"Validated {index + 1}/{len(records)} native examples", flush=True)
    bins, cutoffs = length_bins(lengths)
    splits, targets = stratified_split(records, bins, groups, config["seed"])
    assignments = [{"id": r["id"], "row": i + 1, "split": split, "length_bin": ("short", "medium", "long")[b],
                    "answer_tokens": length, "sequence_tokens": sequence,
                    "provenance": {k: v for k, v in r.items() if k != "messages"}}
                   for i, (r, split, b, length, sequence) in enumerate(zip(records, splits, bins, lengths, sequence_lengths, strict=True))]
    import transformers
    result = {"status": "complete", "config": config, "records": len(records),
              "input_sha256": sha256(source_bytes).hexdigest(), "dedup_manifest_sha256": sha256(manifest_bytes).hexdigest(),
              "groups_sha256": sha256(groups_bytes).hexdigest(), "tokenizer": {**spec, "transformers_version": transformers.__version__,
              "chat_template_sha256": sha256(str(tokenizer.chat_template).encode()).hexdigest()},
              "length_cutoffs": {"short_max": cutoffs[0], "medium_max": cutoffs[1]},
              "counts": dict(Counter(splits)), "length_bin_counts": dict(Counter(a["length_bin"] for a in assignments)),
              "split_bin_counts": {s: dict(Counter(a["length_bin"] for a in assignments if a["split"] == s)) for s in destinations},
              "sanitization": {"modified_traces": sum(bool(a["removed_sentences"]) for a in audits),
              "removed_sentences": sum(len(a["removed_sentences"]) for a in audits),
              "empty_reasoning": sum(not a["sanitized_reasoning"].strip() for a in audits),
              "unwrapped_answers": sum(a["answer_unwrapped"] for a in audits)},
              "sequence_lengths": {"maximum": max(sequence_lengths), "above_report_length": sum(n > config["report_sequence_length"] for n in sequence_lengths)}}
    inputs = {source: sha256(source_bytes).hexdigest(), manifest_path: sha256(manifest_bytes).hexdigest(),
              groups_path: sha256(groups_bytes).hexdigest()}
    return publish_prepared(config, cleaned, audits, assignments, samples, result, inputs)


def publish_prepared(config, cleaned, audits, assignments, samples, result, inputs):
    processed = Path(config["processed_dir"])
    destinations = {name: Path(config[f"{name}_output"]) for name in ("train", "test")}
    splits = [a["split"] for a in assignments]
    processed.parent.mkdir(parents=True, exist_ok=True)
    with release_lock(processed.parent / f".{processed.name}.lock"):
        for path in (processed, *destinations.values()):
            if path.exists():
                raise FileExistsError(f"Release destination already exists: {path}")
        with tempfile.TemporaryDirectory(prefix=f".{processed.name}-", dir=processed.parent) as temporary:
            staged = Path(temporary) / "processed"
            staged.mkdir()
            write_jsonl(staged / "cleaned.jsonl", cleaned)
            write_jsonl(staged / "reasoning_audit.jsonl", audits)
            write_jsonl(staged / "assignments.jsonl", assignments)
            write_jsonl(staged / "warnings.jsonl", ({"id": a["id"], "warnings": a["warnings"]} for a in audits if a["warnings"]))
            write_jsonl(staged / "rendered_samples.jsonl", samples)
            staged_splits = {}
            for split in destinations:
                path = Path(temporary) / f"{split}.jsonl"
                write_jsonl(path, (row for row, name in zip(cleaned, splits, strict=True) if name == split))
                staged_splits[split] = path
            for path, checksum in inputs.items():
                if sha256(Path(path).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"Input changed during preparation: {path}")
            result["files"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in staged.iterdir()}
            result["split_files"] = {str(destinations[s]): sha256(p.read_bytes()).hexdigest() for s, p in staged_splits.items()}
            published = []
            try:
                for split, path in staged_splits.items():
                    destination = destinations[split]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.link(path, destination)
                    published.append(destination)
                (staged / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.rename(staged, processed)
            except BaseException:
                for path in published:
                    path.unlink()
                raise
    return result


def main():
    parser = argparse.ArgumentParser(description="Prepare a base SFT split or extend it with frozen SEAT and MMLU data.")
    parser.add_argument("--config", default="configs/data/prepare_sft_v3.yaml")
    args = parser.parse_args()
    result = prepare_sft(yaml.safe_load(Path(args.config).read_text()))
    print(json.dumps({k: result[k] for k in ("records", "counts", "length_cutoffs", "sanitization", "sequence_lengths")}, indent=2))


if __name__ == "__main__":
    main()
