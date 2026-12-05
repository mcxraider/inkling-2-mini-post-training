"""Audited quality selection, coverage refill, and grouped SFT dataset releases."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import time_ns

import yaml

from singlish.data.generate import atomic_write, digest, usage_cost_summary, write_json
from singlish.data.grid import allocate, feature_inventory
from singlish.data.embeddings import EmbeddingError, make_encoder, validate_embedding_spec
from singlish.data.similarity import SimilarityDiagnostics
from singlish.data.dedup import ALGORITHM, DATATROVE_VERSION, deduplicate, exact_deduplicate, metadata_links, validate_dedup_spec
from singlish.data.shards import candidate_files, has_candidates
from singlish.data.tokenization import NativeTokenizer, token_summary
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT, load_experiment


PROFILES = {"main": 1, "pilot": 1 / 6, "scaling_half": .5, "scaling_double": 2, "singlish_only": 1}


def public_config(value):
    """Credentials affect transport, never the reproducible dataset identity."""
    if isinstance(value, dict):
        return {key: public_config(item) for key, item in value.items()
                if str(key).lower() not in {"api_key", "access_token", "auth_token", "secret", "secret_key", "password", "token"}
                and not str(key).lower().endswith("_api_key")}
    if isinstance(value, list):
        return [public_config(item) for item in value]
    return value


def quota_key(record):
    mix = record.get("mix")
    if mix == "singlish":
        return f"singlish/{record.get('task')}/{record.get('subtype')}"
    if mix == "neighbour":
        return f"neighbour/{record.get('language')}"
    return f"{mix}/{record.get('subtype')}"


def profile_quotas(config, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown dataset profile: {profile}")
    quotas = config["quotas"]
    if not isinstance(quotas, dict) or not quotas or any(type(v) is not int or v < 1 for v in quotas.values()):
        raise ValueError("quotas must contain positive integer retained counts.")
    result = dict(quotas)
    if profile == "pilot":
        sg = {k: v for k, v in quotas.items() if k.startswith("singlish/")}
        other = {k: v for k, v in quotas.items() if not k.startswith("singlish/")}
        result = {**allocate(round(sum(sg.values()) / 6), sg), **allocate(round(sum(other.values()) / 6), other)}
    elif profile == "singlish_only":
        result = {k: v for k, v in quotas.items() if k.startswith("singlish/")}
    elif profile in {"scaling_half", "scaling_double"}:
        result = {k: round(v * PROFILES[profile]) if k.startswith("singlish/") else v for k, v in quotas.items()}
    return {k: v for k, v in result.items() if v}


def _jsonl(path, rows):
    atomic_write(path, (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def _resolve(root, path):
    return (root / path).resolve()


def candidate_paths(config, root):
    paths = []
    for entry in config.get("generation_runs", []):
        run = _resolve(root, entry)
        if run.is_file():
            paths.append(run)
            continue
        if not run.is_dir():
            raise ValueError(f"Generation run not found: {entry}")
        for path in list(run.glob("manifest.json")) + list(run.glob("*/manifest.json")):
            manifest = json.loads(path.read_text())
            if manifest.get("mode") == "spike" or manifest.get("profile") == "spike":
                raise ValueError("Spike runs cannot be included in an SFT release.")
        sources = [directory for directory in [run, *sorted(path for path in run.iterdir() if path.is_dir())]
                   if has_candidates(directory)]
        if not sources:
            raise ValueError(f"No candidates in {entry}")
        for directory in sources:
            paths.extend(candidate_files(directory))
    paths.extend(_resolve(root, p) for p in config.get("input_files", []))
    if len(paths) != len(set(paths)):
        raise ValueError("Candidate input paths must be distinct.")
    return paths


def load_candidates(paths):
    records, by_id = [], {}
    for path in paths:
        for record in read_jsonl(path):
            if not isinstance(record.get("id"), str) or not record["id"]:
                raise ValueError(f"Missing candidate ID in {path}")
            if record.get("mode") == "spike" or "-spike-" in record["id"]:
                raise ValueError("Spike candidates cannot be included in an SFT release.")
            identity = digest(record)
            if record["id"] in by_id:
                if by_id[record["id"]] != identity:
                    raise ValueError(f"Conflicting content for ID {record['id']}; use a versioned input.")
                continue
            by_id[record["id"]] = identity
            records.append(record)
    return records


def attempted_source_ids(paths):
    """Manifests include failed jobs that never appeared in candidate exports."""
    result = set()
    for path in paths:
        manifest = path.parent / "manifest.json"
        if manifest.is_file():
            value = json.loads(manifest.read_text())
            result.update(str(job["source_id"]) for job in value.get("jobs", []) if job.get("source_id"))
    return result


def usage_report(paths, judge):
    reports = {}
    for path in paths:
        report_path = path.parent / "report.json"
        if report_path.is_file():
            source = json.loads(report_path.read_text())
            reports[str(report_path)] = {key: source.get(key) for key in (
                "usage", "usage_totals", "provider_calls", "completed_provider_calls", "requests_cached") if key in source}
    cache = getattr(judge, "cache_dir", None)
    if cache:
        events = [json.loads(path.read_text()) for path in sorted(Path(cache).glob("*.json"))]
    else:
        events = list(getattr(judge, "audit", []))
    totals = usage_cost_summary(events, getattr(judge, "config", {}).get("pricing"))
    return {"generation_runs": reports, "judge": totals,
            "cost_scope": "Source-run usage includes all generated candidates; judge usage includes this audit cache. Unknown billed failures are not an invoice total."}


def group_records(records, duplicate_groups=()):
    """Transitive source, contrast, and duplicate groups must share a split."""
    links = [group.get("ids", []) if isinstance(group, dict) else group for group in duplicate_groups]
    links.extend(metadata_links(records))
    parent = {key: key for group in links for key in group}
    parent.update({r["id"]: r["id"] for r in records})

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for ids in links:
        for key in ids[1:]:
            union(ids[0], key)
    groups = defaultdict(list)
    for record in records:
        groups[find(record["id"])].append(record)
    return dict(groups)


def coverage_report(records, inventory, singlish_target):
    counts, domains, functions = Counter(), defaultdict(set), Counter()
    grounded, excerpts = 0, set()
    for record in records:
        if record.get("mix") != "singlish":
            continue
        for tag in set(record.get("phenomena", [])):
            counts[tag] += 1
            if record.get("domain"):
                domains[tag].add(record["domain"])
        function_tags = {f"{tag['feature']}:{tag['function']}" if isinstance(tag, dict) else str(tag)
                         for tag in record.get("particle_functions", [])}
        functions.update(function_tags)
        if record.get("source") == "authentic_grounded":
            grounded += 1
            excerpts.add(record.get("source_id") or record.get("source_group_id") or record["id"])
    targets = {f["group"] + ":" + f["item"]: math.ceil(f["minimum"] * singlish_target / 7200) for f in inventory}
    return {
        "features": {key: {"target": goal, "retained": counts[key], "deficit": max(0, goal - counts[key]),
                            "domains": sorted(domains[key])} for key, goal in targets.items()},
        "particle_functions": dict(functions),
        "dimensions": {field: dict(Counter(str(r.get(field)) for r in records if r.get("mix") == "singlish"))
                       for field in ("task", "subtype", "domain", "register", "length", "tone", "speaker_relationship")},
        "authentic_grounded": {"target": round(singlish_target * .20), "retained": grounded,
                               "distinct_excerpts": len(excerpts), "deficit": max(0, round(singlish_target * .20) - grounded)},
    }


def select_grouped(records, quotas, validation_fraction=.05, seed=42, inventory=(), duplicate_groups=(), time_limit=60,
                   domain_weights=None):
    """Solve exact strata counts and group-safe splits; provisional feature minima are soft."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    if not 0 <= validation_fraction < 1 or not isinstance(time_limit, (int, float)) or time_limit <= 0:
        raise ValueError("Invalid validation fraction or selection time limit.")
    records = sorted((r for r in records if quota_key(r) in quotas), key=lambda r: digest([seed, r["id"]]))
    counts = Counter(map(quota_key, records))
    deficits = {key: goal - counts[key] for key, goal in quotas.items() if counts[key] < goal}
    neighbour_targets = {}
    for key, goal in quotas.items():
        if key.startswith("neighbour/"):
            for subtype, target in allocate(goal, {"en_to_target": 35, "target_to_en": 35, "chat": 15, "comprehension": 15}).items():
                neighbour_targets[key, subtype] = target
                available = sum(quota_key(r) == key and r.get("subtype") == subtype for r in records)
                if available < target:
                    deficits[f"{key}/{subtype}"] = target - available
    if deficits:
        return [], {"reason": "retained_quota_shortfall", "deficits": deficits}
    val_counts = allocate(round(sum(quotas.values()) * validation_fraction), quotas)
    groups = group_records(records, duplicate_groups)
    n = len(records)
    width = 2 * n + 2 * len(groups)
    objective = [-.01 * float(r.get("judge_score", 4)) + i / max(1, n) * 1e-6
                 for i, r in enumerate(records) for _ in (0, 1)] + [0.] * (2 * len(groups))
    lower, upper, entries = [], [], []

    def constraint(terms, low, high):
        index = len(lower)
        entries.extend((index, key, value) for key, value in terms)
        lower.append(low)
        upper.append(high)

    positions = {r["id"]: i for i, r in enumerate(records)}
    for i in range(n):
        constraint([(2 * i, 1), (2 * i + 1, 1)], 0, 1)
    for j, members in enumerate(groups.values()):
        for split in (0, 1):
            g = 2 * n + 2 * j + split
            for member in members:
                constraint([(2 * positions[member["id"]] + split, 1), (g, -1)], -np.inf, 0)
        constraint([(2 * n + 2 * j, 1), (2 * n + 2 * j + 1, 1)], 0, 1)
        hints = {r.get("split_group_hint") for r in members} - {None}
        if len(hints) > 1 or hints - {"train", "val"}:
            return [], {"reason": "conflicting_group_split_hints"}
        if hints:
            forbidden = 1 if hints == {"train"} else 0
            constraint([(2 * n + 2 * j + forbidden, 1)], 0, 0)
    for key, goal in quotas.items():
        for split, target in ((0, goal - val_counts[key]), (1, val_counts[key])):
            constraint([(2 * i + split, 1) for i, r in enumerate(records) if quota_key(r) == key], target, target)
    for (key, subtype), target in neighbour_targets.items():
        constraint([(2 * i + split, 1) for i, r in enumerate(records)
                    if quota_key(r) == key and r.get("subtype") == subtype for split in (0, 1)], target, target)
    integrality = [1] * width
    bound_upper = [1.] * width

    def soft_minimum(indices, target, weight):
        nonlocal width
        if not indices or target <= 0:
            return
        slack = width
        width += 1
        objective.append(weight)
        integrality.append(0)
        bound_upper.append(np.inf)
        constraint([(i, 1) for i in indices] + [(slack, 1)], target, np.inf)

    singlish_goal = sum(v for k, v in quotas.items() if k.startswith("singlish/"))
    for feature in inventory:
        tag = feature["group"] + ":" + feature["item"]
        soft_minimum([2 * i + s for i, r in enumerate(records) if r.get("mix") == "singlish"
                      and tag in r.get("phenomena", []) for s in (0, 1)],
                     math.ceil(feature["minimum"] * singlish_goal / 7200), 1.)
    from singlish.data.grid import singlish_output
    register_goal = sum(goal for key, goal in quotas.items() if key.startswith("singlish/")
                        and singlish_output(*key.split("/")[1:]))
    for field, weights in (("length", {"short": 55, "medium": 30, "long": 15}),
                           ("register", {"light": 30, "medium": 45, "heavy": 25}), ("domain", domain_weights or {})):
        if not weights:
            continue
        eligible = [i for i, r in enumerate(records) if r.get("mix") == "singlish" and r.get(field) in weights]
        goal = register_goal if field == "register" else singlish_goal
        for value, target in allocate(goal, weights).items():
            soft_minimum([2 * i + s for i in eligible if records[i].get(field) == value for s in (0, 1)], target, .05)
    soft_minimum([2 * i + s for i, r in enumerate(records) if r.get("source") == "authentic_grounded" for s in (0, 1)],
                 round(singlish_goal * .2), .1)
    if not entries:
        return [], {"reason": "empty_selection"}
    rows, cols, values = zip(*entries)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(lower), width)).tocsc()
    result = milp(np.asarray(objective), integrality=np.asarray(integrality),
                  bounds=Bounds(np.zeros(width), np.asarray(bound_upper)),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={"time_limit": time_limit, "mip_rel_gap": 0.001})
    if result.x is None:
        return [], {"reason": "grouped_selection_infeasible_or_timed_out", "solver_status": int(result.status)}
    chosen = [dict(record, split=("train", "val")[s]) for i, record in enumerate(records) for s in (0, 1)
              if result.x[2 * i + s] > .5]
    actual = Counter((quota_key(r), r["split"]) for r in chosen)
    if any(actual[key, "val"] != val_counts[key] or actual[key, "train"] != count - val_counts[key]
           for key, count in quotas.items()):
        return [], {"reason": "invalid_solver_selection"}
    components = {r["id"]: key for key, group in groups.items() for r in group}
    splits = defaultdict(set)
    for record in chosen:
        splits[components[record["id"]]].add(record["split"])
    if any(len(values) != 1 for values in splits.values()):
        raise ValueError("Related records leaked between splits.")
    return chosen, {"status": "complete", "solver_status": int(result.status), "groups": len(splits)}


def training_record(record):
    fields = {"id", "messages", "reasoning_effort", "mix", "task", "subtype", "domain", "register", "length",
              "phenomena", "particle_functions", "source", "input_source", "target_source", "source_id",
              "source_group_id", "contrast_group_id", "primary_feature", "speech_act", "tone", "speaker_relationship",
              "generator", "generation_prompt", "judge_model", "judge_prompt_version", "judge_verdict", "judge_score",
              "split", "language", "tools", "token_count", "assistant_tokens"}
    return {key: deepcopy(value) for key, value in record.items() if key in fields}


@contextmanager
def release_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A dataset builder already holds this run lock.") from None
        yield


def build_dataset(config, *, root=PROJECT_ROOT, profile="main", run_id, judge, screen, tokenizer,
                  encoder=None, refill=None, language_detector=None):
    from singlish.data.filters import evaluate_record

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
        raise ValueError("Provide a safe nonempty dataset --run-id.")
    if screen is None or tokenizer is None or judge is None:
        raise ValueError("Release requires benchmark screening, native tokenizer validation, and a judge.")
    dedup_spec = validate_dedup_spec(config.get("deduplication"))
    quotas = profile_quotas(config, profile)
    paths = candidate_paths(config, root)
    if not paths:
        raise ValueError("Configure generation_runs or input_files before building a dataset.")
    coverage = yaml.safe_load(_resolve(root, config["coverage"]).read_text())
    inventory = feature_inventory(coverage)
    identity = {"config": public_config(config), "profile": profile,
                "inputs": {str(p): sha256(p.read_bytes()).hexdigest() for p in paths},
                "taxonomy": digest(coverage), "judge": getattr(judge, "identity", {}),
                "tokenizer": getattr(tokenizer, "identity", {}), "benchmarks": getattr(screen, "identity", {}),
                "embedding": getattr(encoder, "identity", {}),
                "deduplication": {"algorithm": ALGORITHM, "datatrove": DATATROVE_VERSION, **dedup_spec}}
    identity["implementation"] = digest({str(p.relative_to(Path(__file__).parents[1])): sha256(p.read_bytes()).hexdigest()
                                         for directory in (Path(__file__).parent, Path(__file__).parents[1] / "eval")
                                         for p in sorted(directory.glob("*.py"))})
    identity["prompts"] = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                           for p in sorted((root / "prompts").rglob("*")) if p.is_file()}
    identity["vocabulary"] = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                              for p in sorted((root / "configs/data").glob("*vocab*")) if p.is_file()}
    audit_dir = _resolve(root, config.get("filtered_root", "data/filtered")) / run_id
    output = _resolve(root, config["output_dir"])
    if profile != "main":
        output = output.with_name(output.name + "_" + profile)
    with release_lock(audit_dir / ".lock"):
        existing = audit_dir / "identity.json"
        if existing.exists() and json.loads(existing.read_text()) != identity:
            raise ValueError("Saved dataset run differs; use a new --run-id after edits/settings changes.")
        write_json(existing, identity)
        if output.is_dir() and any(output.iterdir()):
            manifest_path = output / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError("Dataset output is incomplete or occupied; choose a new output_dir.")
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("identity_sha256") != digest(identity):
                raise ValueError("Dataset output contains a different release; choose a new output_dir.")
            for name, checksum in manifest.get("files", {}).items():
                if sha256((output / name).read_bytes()).hexdigest() != checksum:
                    raise ValueError("Existing released dataset checksum mismatch.")
            if set(manifest.get("files", {})) != {"train.jsonl", "val.jsonl"} or manifest.get("status") != "complete":
                raise ValueError("Existing release manifest is incomplete.")
            artifact_index = audit_dir / "deduplication-artifacts.json"
            if manifest.get("deduplication_artifacts_sha256"):
                if sha256(artifact_index.read_bytes()).hexdigest() != manifest["deduplication_artifacts_sha256"]:
                    raise ValueError("Deduplication artifact inventory checksum mismatch.")
                inventory = json.loads(artifact_index.read_text())
                for name, checksum in inventory["files"].items():
                    if sha256((audit_dir / "intermediate" / name).read_bytes()).hexdigest() != checksum:
                        raise ValueError("Deduplication artifact checksum mismatch.")
            return manifest
        records = load_candidates(paths)
        initial_count = len(records)
        from singlish.data.schema import validate_sft_example
        from singlish.data.provenance import validate_provenance
        preflight = []
        valid = []
        for record in records:
            try:
                validate_sft_example(record)
                validate_provenance(record)
            except (ValueError, TypeError, KeyError) as exc:
                preflight.append({"id": record["id"], "verdict": "reject", "hard_failures": [
                    {"code": "schema_or_provenance", "reason": str(exc)}]})
            else:
                valid.append(record)
        attempted_initial = attempted_source_ids(paths) | {str(r["source_id"]) for r in records if r.get("source_id")}
        records = valid
        records, exact_drops, exact_links = exact_deduplicate(records, artifact_dir=audit_dir / "intermediate" / "early-exact")
        components = group_records(valid, exact_links)
        for component, members in components.items():
            hints = {r.get("split_group_hint") for r in members} - {None}
            for record in members:
                record["duplicate_group_id"] = component
                if hints:
                    record["split_group_hint"] = next(iter(hints)) if len(hints) == 1 else "conflict"
        policy = config.get("refill", {})
        rounds, fraction = policy.get("max_rounds", 2), policy.get("candidate_fraction", .25)
        if type(rounds) is not int or not 0 <= rounds <= 2 or not 0 <= fraction <= .25:
            raise ValueError("Refill is bounded to two rounds and 25% of initial candidates.")
        budget = math.floor(initial_count * fraction)
        audit, approved, processed = list(preflight), {}, {r["id"] for r in preflight}
        refill_used, attempts, refill_paths = 0, [], []
        attempted_sources = attempted_initial
        stability = {}
        stability_policy = config.get("judge_stability", {"fraction": .01, "max_records": 20})
        stability_fraction, stability_max = stability_policy.get("fraction", .01), stability_policy.get("max_records", 20)
        if not 0 <= stability_fraction <= 1 or type(stability_max) is not int or not 0 <= stability_max <= 20:
            raise ValueError("Judge stability sample must be a fraction0–1 and at most20 records.")
        selected, selection, report_coverage = [], {}, {}
        similarity = getattr(screen, "diagnostics", None)
        for round_index in range(rounds + 1):
            for record in records:
                if record["id"] in processed:
                    continue
                processed.add(record["id"])
                outcome = evaluate_record(record, judge, screen=screen, tokenizer=tokenizer,
                                          language_detector=language_detector)
                if outcome["verdict"] == "accept":
                    try:
                        token_info = outcome["tokenization"]
                        annotation = judge.annotate(record, inventory) if record.get("mix") == "singlish" else {"phenomena": []}
                        valid_tags = {f["group"] + ":" + f["item"] for f in inventory}
                        if not isinstance(annotation, dict) or not isinstance(annotation.get("phenomena"), list) or any(
                            not isinstance(tag, str) or tag not in valid_tags for tag in annotation["phenomena"]
                        ):
                            raise ValueError("Invalid observed feature annotations.")
                        judged = outcome.get("judge") or {}
                        approved[record["id"]] = dict(record, **token_info, phenomena=sorted(set(annotation["phenomena"])),
                                                      particle_functions=annotation.get("particle_functions", []),
                                                      judge_score=judged.get("weighted_score", 0), judge_verdict="accept",
                                                      judge_model=judged.get("judge_model", getattr(judge, "model", "configured")),
                                                      judge_prompt_version=judged.get("judge_prompt_version", "quality-v2"))
                        outcome["annotation"] = annotation
                        outcome["tokenization"] = token_info
                    except ValueError as exc:
                        outcome["verdict"] = "reject"
                        outcome.setdefault("hard_failures", []).append(str(exc))
                audit.append(outcome)
            sample_size = min(stability_max, math.ceil(len(approved) * stability_fraction))
            decisions = {item["id"]: item for item in audit}
            sample = sorted(approved, key=lambda key: digest([config.get("seed", 42), "stability", key]))[:sample_size]
            for key in sample:
                if key not in stability and len(stability) < stability_max:
                    original = decisions[key]
                    try:
                        repeated = judge.quality(approved[key], original["warnings"], verification=original["verification"], repeat=1)
                    except ValueError as exc:
                        repeated = {"verdict": "uncertain", "reason": str(exc)}
                    stability[key] = {"id": key, "original_verdict": original["verdict"], "repeat": repeated,
                                      "agreement": repeated["verdict"] == original["verdict"]}
            for key, repeat in stability.items():
                if not repeat["agreement"]:
                    approved.pop(key, None)
            kept, drops, groups = deduplicate(list(approved.values()), **dedup_spec,
                artifact_dir=audit_dir / "intermediate" / f"round-{round_index}")
            groups = exact_links + groups
            grouping_records = {record["id"]: record for record in valid}
            grouping_records.update(approved)
            inherited_hints = {}
            for members in group_records(list(grouping_records.values()), groups).values():
                hints = {record.get("split_group_hint") for record in members} - {None}
                ids = sorted(record["id"] for record in members)
                groups.append(ids)
                if hints:
                    hint = next(iter(hints)) if len(hints) == 1 else "conflict"
                    inherited_hints.update({key: hint for key in ids})
            kept = [dict(record, split_group_hint=inherited_hints[record["id"]])
                    if record["id"] in inherited_hints else record for record in kept]
            for item in drops:
                item.update(run_id=run_id, round=round_index)
            round_drops = [dict(item, run_id=run_id, round=round_index) for item in exact_drops] + drops
            _jsonl(audit_dir / f"deduplication-round-{round_index}.jsonl", round_drops)
            _jsonl(audit_dir / "deduplication-groups.jsonl", ({"ids": link} for link in groups))
            selected, selection = select_grouped(kept, quotas, config.get("validation_fraction", .05),
                                                config.get("seed", 42), inventory, groups,
                                                config.get("selection_time_limit", 60), coverage.get("domains"))
            singlish_target = sum(v for k, v in quotas.items() if k.startswith("singlish/"))
            report_coverage = coverage_report(selected or kept, inventory, singlish_target)
            gaps = {k: v["deficit"] for k, v in report_coverage["features"].items() if v["deficit"]}
            _jsonl(audit_dir / "decisions.jsonl", audit)
            _jsonl(audit_dir / "accepted.jsonl", kept)
            _jsonl(audit_dir / "deduplication.jsonl", round_drops)
            from singlish.data.datatrove_dedup import checksums
            write_json(audit_dir / "deduplication-artifacts.json", {**identity["deduplication"],
                "files": checksums(audit_dir / "intermediate")})
            write_json(audit_dir / "coverage.json", report_coverage)
            if similarity is not None:
                write_json(audit_dir / "similarity.json", {"embedding": getattr(encoder, "identity", {}), **similarity.report()})
            _jsonl(audit_dir / "judge_stability.jsonl", stability.values())
            if round_index == rounds or refill_used >= budget or (selected and not gaps) or refill is None:
                break
            request = {"round": round_index + 1, "feature_deficits": gaps,
                       "quota_deficits": selection.get("deficits", {}), "max_candidates": budget - refill_used,
                       "profile": profile, "excluded_ids": sorted(processed),
                       "excluded_source_ids": sorted(attempted_sources)}
            fresh = refill(request)
            refill_paths.extend(Path(path) for path in getattr(refill, "last_report", {}).get("candidate_paths", []))
            if not isinstance(fresh, list) or len(fresh) > request["max_candidates"]:
                raise ValueError("Refill exceeded the candidate budget or returned invalid records.")
            planned = getattr(refill, "last_report", {}).get("planned", len(fresh))
            if type(planned) is not int or not len(fresh) <= planned <= request["max_candidates"]:
                raise ValueError("Refill planned count exceeded its budget.")
            refill_used += planned
            attempted_sources.update(str(key) for key in getattr(refill, "last_report", {}).get("attempted_source_ids", []))
            attempts.append({**request, "generated": len(fresh), "planned": planned,
                             "report": getattr(refill, "last_report", {})})
            write_json(audit_dir / f"refill-request-{round_index + 1}.json", attempts[-1])
            if not fresh:
                break
            ids = [r.get("id") for r in fresh]
            if any(not isinstance(key, str) or not key or key in processed for key in ids) or len(set(ids)) != len(ids):
                raise ValueError("Refill must return fresh distinct candidate IDs.")
            records.extend(fresh)
            _jsonl(audit_dir / f"refill-{round_index + 1}.jsonl", fresh)
        report = {"status": "complete" if selected else "incomplete", "profile": profile,
                  "quotas": quotas, "input_candidates": initial_count, "processed": len(processed),
                  "quality_accepted": len(approved), "retained": len(selected),
                  "selection": selection, "coverage": report_coverage, "refill": attempts,
                  "refill_candidates": refill_used, "refill_limit": budget,
                  "verdicts": dict(Counter(a["verdict"] for a in audit)),
                  "judge_stability": {"sampled": len(stability), "agreements": sum(s["agreement"] for s in stability.values())},
                  "tokens": token_summary(selected), "identity_sha256": digest(identity),
                  "deduplication_artifacts_sha256": sha256((audit_dir / "deduplication-artifacts.json").read_bytes()).hexdigest()}
        report["usage"] = usage_report(paths + refill_paths, judge)
        if hasattr(encoder, "report"):
            embedding_report = encoder.report()
            write_json(audit_dir / "embeddings.json", embedding_report)
            report["embedding"] = {key: value for key, value in embedding_report.items() if key not in {"requests", "vectors"}}
            report["embedding"]["vectors_sha256"] = digest(embedding_report["vectors"])
        write_json(audit_dir / "report.json", report)
        if not selected:
            return report
        def serialize(record):
            result = training_record(record)
            if hasattr(tokenizer, "training_messages"):
                result["messages"] = tokenizer.training_messages(record)
            if result.get("tools") and hasattr(tokenizer, "training_tools"):
                result["tools"] = tokenizer.training_tools(record)
            return result
        train = [serialize(r) for r in selected if r["split"] == "train"]
        val = [serialize(r) for r in selected if r["split"] == "val"]
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".sft-", dir=output.parent) as temporary:
            staged = Path(temporary) / "release"
            staged.mkdir()
            _jsonl(staged / "train.jsonl", train)
            _jsonl(staged / "val.jsonl", val)
            manifest = {**report, "train": len(train), "val": len(val), "audit_dir": str(audit_dir),
                        "identity": identity, "files": {name: sha256((staged / name).read_bytes()).hexdigest()
                                                          for name in ("train.jsonl", "val.jsonl")}}
            write_json(staged / "manifest.json", manifest)
            if output.exists() and any(output.iterdir()):
                old = json.loads((output / "manifest.json").read_text())
                if old.get("identity_sha256") != manifest["identity_sha256"] or old.get("files") != manifest["files"]:
                    raise ValueError("Dataset output contains a different release; choose a new output_dir.")
                for name, checksum in old["files"].items():
                    if sha256((output / name).read_bytes()).hexdigest() != checksum:
                        raise ValueError("Existing released dataset checksum mismatch.")
            else:
                staged.rename(output)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="main")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_experiment(args.config)
        quotas = profile_quotas(config, args.profile)
        validate_dedup_spec(config.get("deduplication"))
        embedding_spec = validate_embedding_spec(config["embedding"])
        paths = candidate_paths(config, PROJECT_ROOT)
        if args.check:
            feature_inventory(yaml.safe_load(_resolve(PROJECT_ROOT, config["coverage"]).read_text()))
            print(f"Build SFT mix — validated {config['experiment']}, {sum(quotas.values())} retained targets; {len(paths)} input files.")
            return 0
        from singlish.data.decontaminate import BenchmarkScreen, load_benchmarks
        from singlish.eval.judge import SFTJudge
        from singlish.data.filters import language_confidence
        from singlish.data.refill import RefillGenerator

        if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
            raise ValueError("Provide a safe --run-id for an audited dataset build.")
        references, checksums = load_benchmarks(_resolve(PROJECT_ROOT, config["benchmark_dir"]), config["benchmark_splits"])
        encoder = make_encoder(embedding_spec, PROJECT_ROOT)
        judge = None
        try:
            diagnostics = SimilarityDiagnostics(embedding_spec["contamination_threshold"])
            screen = BenchmarkScreen(references, encoder=encoder, threshold=embedding_spec["contamination_threshold"], diagnostics=diagnostics)
            screen.identity = {"checksums": checksums, "embedding": getattr(encoder, "identity", embedding_spec)}
            tokenizer_spec = dict(config["tokenizer"])
            tokenizer_spec["model"] = tokenizer_spec.get("model") or os.environ.get("INKLING_BASE_MODEL")
            tokenizer_spec["revision"] = tokenizer_spec.get("revision") or os.environ.get("INKLING_BASE_REVISION")
            tokenizer = NativeTokenizer(tokenizer_spec)
            judge = SFTJudge(config["judge"], cache_dir=_resolve(PROJECT_ROOT, config["filtered_root"]) / args.run_id / "judge")
            refill = RefillGenerator(config, root=PROJECT_ROOT, run_id=args.run_id) if config.get("refill", {}).get("enabled", True) else None
            report = build_dataset(config, profile=args.profile, run_id=args.run_id, judge=judge, screen=screen,
                                   tokenizer=tokenizer, encoder=encoder, refill=refill, language_detector=language_confidence)
        finally:
            try:
                if hasattr(encoder, "report"):
                    audit_dir = _resolve(PROJECT_ROOT, config["filtered_root"]) / args.run_id
                    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
                        write_json(audit_dir / f"embedding-invocation-{time_ns()}.json", encoder.report())
            finally:
                if judge is not None:
                    judge.close()
                if hasattr(encoder, "close"):
                    encoder.close()
        print(json.dumps({k: report[k] for k in ("status", "retained", "selection", "refill_candidates")}, indent=2))
        return 0 if report["status"] == "complete" else 1
    except (OSError, ValueError, KeyError, EmbeddingError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
