"""Deterministic exact and MinHash/LSH fuzzy deduplication."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from unicodedata import normalize

import regex

from singlish.data.answer_format import strip_output_block
from singlish.data.decontaminate import normalize_prompt


def canonical_content(record):
    messages = []
    calls = {}
    for message in record.get("messages", []):
        item = deepcopy({key: value for key, value in message.items() if key in {"role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name"}})
        for call in item.get("tool_calls", []):
            label = call.get("id")
            calls.setdefault(label, f"call-{len(calls)}")
            call["id"] = calls[label]
            function = call.get("function", {})
            if isinstance(function.get("arguments"), str):
                try:
                    function["arguments"] = json.loads(function["arguments"])
                except ValueError:
                    pass
        if "tool_call_id" in item:
            item["tool_call_id"] = calls.get(item["tool_call_id"], item["tool_call_id"])
        messages.append(item)
    def cleaned(value):
        if isinstance(value, str):
            return normalize("NFKC", value).strip()
        if isinstance(value, list):
            return [cleaned(item) for item in value]
        if isinstance(value, dict):
            return {key: cleaned(item) for key, item in value.items()}
        return value
    return json.dumps(cleaned({"messages": messages, "tools": record.get("tools", [])}), ensure_ascii=False, sort_keys=True)


def content_hash(record):
    return sha256(canonical_content(record).encode()).hexdigest()


def lexical_text(record):
    parts = []
    for message in record.get("messages", []):
        if message.get("role") not in {"user", "assistant"}:
            continue
        text = message.get("content") or ""
        if message.get("role") == "user":
            text = strip_output_block(text)
        if text.strip():
            parts.append(f"{message.get('role')}: {text}")
    return "\n".join(parts)


DEFAULTS = {"fuzzy_threshold": .91, "n_grams": 5, "num_buckets": 14, "hashes_per_bucket": 8, "seed": 42}
ALGORITHM = "datatrove-verified-conversation-v1"
DATATROVE_VERSION = "0.10.1"


def shingles(record, n_grams=5):
    words = regex.findall(r"[\p{L}\p{N}\p{M}_]+", normalize_prompt(lexical_text(record)))
    return {" ".join(words[index:index + n_grams]) for index in range(len(words) - n_grams + 1)}


def minhash_signature(values):
    from singlish.data.datatrove_dedup import signature
    return signature(values, {key: value for key, value in DEFAULTS.items() if key != "fuzzy_threshold"})


def validate_dedup_spec(spec=None):
    spec = {} if spec is None else spec
    if not isinstance(spec, dict) or set(spec) - DEFAULTS.keys():
        raise ValueError("Deduplication accepts only " + ", ".join(DEFAULTS) + ".")
    spec = DEFAULTS | spec
    threshold = spec["fuzzy_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise ValueError("fuzzy_threshold must be a number in (0, 1].")
    for key in ("n_grams", "num_buckets", "hashes_per_bucket", "seed"):
        value = spec[key]
        if type(value) is not int or value < (0 if key == "seed" else 1):
            raise ValueError(f"{key} must be {'a nonnegative' if key == 'seed' else 'a positive'} integer.")
    if spec["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32.")
    return spec


def candidate_pairs(records, *, jaccard_threshold=.91, artifact_dir=None, **settings):
    from singlish.data.datatrove_dedup import fuzzy_candidates
    spec = validate_dedup_spec({"fuzzy_threshold": jaccard_threshold, **settings})
    threshold = spec.pop("fuzzy_threshold")
    values = [shingles(record, spec["n_grams"]) for record in records]
    candidates = fuzzy_candidates(records, [normalize_prompt(lexical_text(record)) for record in records],
                                  spec, artifact_dir)
    result = []
    for a, b in candidates:
        union = values[a] | values[b]
        score = len(values[a] & values[b]) / len(union) if union else 0
        if union and score >= threshold:
            result.append((a, b, {"jaccard": score}))
    return result


def ranked_records(records):
    records = list(records)
    ids = [record.get("id") for record in records]
    if any(not isinstance(key, str) or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("Deduplication requires distinct nonempty record IDs.")
    frequencies = Counter(tag for record in records for tag in set(record.get("phenomena", [])))
    def rank(record):
        score = record.get("judge_score", (record.get("judge") or {}).get("weighted_score", 0)) or 0
        coverage = sum(1 / frequencies[tag] for tag in set(record.get("phenomena", [])))
        return (-score, -coverage, record["id"])
    return sorted(records, key=rank)


def decision(left, right, stage, score, threshold, reason, *, remove=True, **extra):
    return {"id": right["id"], "related_id": left["id"],
            **({"kept_id": left["id"], "removed_id": right["id"]} if remove else {}),
            "stage": stage, "method": "canonical_sha256" if stage == "exact" else "minhash_lsh_jaccard",
            "score_name": "canonical_equality" if stage == "exact" else "jaccard",
            "score": score, "scores": {"exact" if stage == "exact" else "jaccard": score},
            "threshold": threshold, "action": "remove" if remove else "retain", "reason": reason,
            "left_record": deepcopy(left), "right_record": deepcopy(right), **extra}


def contrast_ids(record):
    values = record.get("contrast_group_ids", [])
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("contrast_group_ids must be a list of nonempty strings.")
    groups = set(values)
    if record.get("contrast_group_id"):
        groups.add(str(record["contrast_group_id"]))
    return groups


def inherit_contrasts(record, groups):
    if groups - contrast_ids(record):
        return dict(record, contrast_group_ids=sorted(groups | contrast_ids(record)))
    return record


def metadata_links(records):
    seen, links = {}, []
    for record in records:
        values = [(field, str(record[field])) for field in (
            "source_group_id", "semantic_group_id", "duplicate_group_id") if record.get(field)]
        values.extend(("contrast_group_id", group) for group in sorted(contrast_ids(record)))
        for key in values:
            if key in seen:
                links.append([seen[key], record["id"]])
            else:
                seen[key] = record["id"]
    return links


def exact_deduplicate(records, *, artifact_dir=None):
    from singlish.data.datatrove_dedup import exact_survivors
    records = ranked_records(records)
    contents = [canonical_content(record) for record in records]
    survivor_positions = exact_survivors(records, contents, artifact_dir)
    representatives, logs, links = {}, [], metadata_links(records)
    for position, (record, key) in enumerate(zip(records, contents)):
        if position not in survivor_positions:
            left = representatives[key]
            logs.append(decision(left, record, "exact", 1.0, 1.0, "exact_duplicate", content_hash=sha256(key.encode()).hexdigest()))
            links.append([left["id"], record["id"]])
            representatives[key] = inherit_contrasts(left, contrast_ids(record))
        else:
            representatives[key] = record
    return list(representatives.values()), logs, links


def fuzzy_structure(record):
    value = json.loads(canonical_content(record))
    for message in value["messages"]:
        message.pop("reasoning_content", None)
        if message.get("role") in {"user", "assistant"}:
            message.pop("content", None)
    return value


def fuzzy_deduplicate(records, *, fuzzy_threshold=.91, artifact_dir=None, **settings):
    spec = validate_dedup_spec({"fuzzy_threshold": fuzzy_threshold, **settings})
    spec.pop("fuzzy_threshold")
    records = ranked_records(records)
    pairs = defaultdict(list)
    for a, b, scores in candidate_pairs(records, jaccard_threshold=fuzzy_threshold, artifact_dir=artifact_dir, **spec):
        pairs[b].append((a, scores["jaccard"]))
    dropped, logs, links = set(), [], metadata_links(records)
    structures = [fuzzy_structure(record) for record in records]
    for b, right in enumerate(records):
        for a, score in pairs[b]:
            if a in dropped:
                continue
            left = records[a]
            if contrast_ids(left) & contrast_ids(right):
                logs.append(decision(left, right, "fuzzy", score, fuzzy_threshold, "protected_contrast", remove=False))
                links.append([left["id"], right["id"]])
            elif structures[a] != structures[b]:
                logs.append(decision(left, right, "fuzzy", score, fuzzy_threshold, "protected_system_or_tools", remove=False))
            else:
                dropped.add(b)
                logs.append(decision(left, right, "fuzzy", score, fuzzy_threshold, "fuzzy_duplicate"))
                links.append([left["id"], right["id"]])
                records[a] = inherit_contrasts(left, contrast_ids(right))
                break
    return [record for index, record in enumerate(records) if index not in dropped], logs, links


def deduplicate(records, *, fuzzy_threshold=.91, artifact_dir=None, **settings):
    from pathlib import Path
    spec = validate_dedup_spec({"fuzzy_threshold": fuzzy_threshold, **settings})
    directory = Path(artifact_dir) if artifact_dir is not None else None
    kept, exact_logs, exact_links = exact_deduplicate(records, artifact_dir=directory / "exact" if directory else None)
    kept, fuzzy_logs, fuzzy_links = fuzzy_deduplicate(kept, **spec,
        artifact_dir=directory / "fuzzy" if directory else None)
    return kept, exact_logs + fuzzy_logs, exact_links + fuzzy_links
