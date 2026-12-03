"""Retrieve possible duplicates, adjudicate meaning, and preserve contrast groups."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import re
from unicodedata import normalize

from singlish.data.answer_format import strip_output_block
from singlish.data.decontaminate import cosine, encode_texts, normalize_prompt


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
            # Case and internal whitespace can change code, entities and tool arguments.
            return normalize("NFKC", value).strip()
        if isinstance(value, list):
            return [cleaned(item) for item in value]
        if isinstance(value, dict):
            return {key: cleaned(item) for key, item in value.items()}
        return value
    return json.dumps(cleaned({"messages": messages, "tools": record.get("tools", [])}), ensure_ascii=False, sort_keys=True)


def content_hash(record):
    return sha256(canonical_content(record).encode()).hexdigest()


def semantic_text(record):
    # OUTPUT_BLOCK is identical in every saved user turn; it would make records look alike.
    return "\n".join(
        f"{item.get('role')}: {strip_output_block(item.get('content') or '') if item.get('role') == 'user' else item.get('content') or ''}"
        for item in record.get("messages", [])
    )


def shingles(record):
    words = re.findall(r"\w+", normalize_prompt(semantic_text(record)))
    return {" ".join(words[index:index + 3]) for index in range(max(1, len(words) - 2))}


def minhash_signature(values, permutations=64):
    encoded = [value.encode() for value in values] or [b""]
    return tuple(min(int.from_bytes(sha256(index.to_bytes(2, "big") + value).digest()[:8], "big") for value in encoded) for index in range(permutations))


def candidate_pairs(records, encoder=None, jaccard_threshold=.8, cosine_threshold=.92):
    """LSH retrieval plus bounded block cosine search; no NxN allocation."""
    values, buckets, candidates = [], defaultdict(list), set()
    for index, record in enumerate(records):
        grams = shingles(record)
        values.append(grams)
        signature = minhash_signature(grams)
        for band in range(16):
            key = (band, signature[band * 4:(band + 1) * 4])
            for other in buckets[key]:
                candidates.add((other, index))
            buckets[key].append(index)
    result = {}
    for a, b in candidates:
        union = values[a] | values[b]
        score = len(values[a] & values[b]) / max(1, len(union))
        if score > jaccard_threshold:
            result[(a, b)] = {"jaccard": score}
    if encoder and records:
        import numpy as np
        vectors = np.asarray(encode_texts(encoder, [semantic_text(record) for record in records]), dtype=np.float32)
        for start in range(0, len(vectors), 128):
            for previous in range(0, start + 1, 128):
                block = vectors[start:start + 128] @ vectors[previous:previous + 128].T
                for row, column in np.argwhere(block > cosine_threshold):
                    a, b = previous + int(column), start + int(row)
                    if a < b:
                        result.setdefault((a, b), {})["cosine"] = float(block[row, column])
    return [(a, b, scores) for (a, b), scores in sorted(result.items())]


def deduplicate(records, judge=None, encoder=None):
    """Return survivors, audit decisions, and related-ID groups for split isolation."""
    records = list(records)
    dropped, logs, links = set(), [], []
    frequencies = Counter(tag for record in records for tag in record.get("phenomena", []))
    def rank(index):
        record = records[index]
        score = record.get("judge_score", (record.get("judge") or {}).get("weighted_score", 0)) or 0
        coverage = sum(1 / frequencies[tag] for tag in set(record.get("phenomena", [])))
        return (-score, -coverage, str(record.get("id")))
    by_hash = {}
    for index, record in enumerate(records):
        key = content_hash(record)
        if key in by_hash:
            other = by_hash[key]
            keep, remove = sorted((other, index), key=rank)
            dropped.add(remove)
            by_hash[key] = keep
            links.append([records[other]["id"], record["id"]])
            logs.append({"id": records[remove]["id"], "kept_id": records[keep]["id"], "reason": "exact_duplicate"})
        else:
            by_hash[key] = index
    for a, b, scores in candidate_pairs(records, encoder):
        if a in dropped or b in dropped:
            continue
        left, right = records[a], records[b]
        # Any related variants remain in a single train/validation group.
        links.append([left["id"], right["id"]])
        if left.get("contrast_group_id") and left.get("contrast_group_id") == right.get("contrast_group_id"):
            logs.append({"id": right["id"], "related_id": left["id"], "reason": "protected_contrast", "scores": scores})
            continue
        try:
            resolution = judge.duplicate(left, right) if judge else {"verdict": "uncertain", "reason": "No adjudicator configured."}
        except (ValueError, TypeError, KeyError) as exc:
            resolution = {"verdict": "uncertain", "reason": type(exc).__name__}
        log = {"id": right["id"], "related_id": left["id"], "scores": scores, "resolution": resolution}
        if resolution["verdict"] == "duplicate":
            keep, remove = sorted((a, b), key=rank)
            dropped.add(remove)
            log.update(id=records[remove]["id"], kept_id=records[keep]["id"], reason="semantic_duplicate")
        elif resolution["verdict"] == "uncertain":
            # A suspicious unresolved pair is not automatically released.
            keep, remove = sorted((a, b), key=rank)
            dropped.add(remove)
            log.update(id=records[remove]["id"], kept_id=records[keep]["id"], reason="duplicate_unresolved")
        else:
            log["reason"] = "meaningful_variation"
        logs.append(log)
    return [record for index, record in enumerate(records) if index not in dropped], logs, links
