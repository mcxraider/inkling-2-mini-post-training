"""CPU preparation of the SEAT + Global-MMLU external eval for the offline vLLM queue.

Two steps, kept separate so every checkpoint sees identical samples:

1. ``build_eval_set`` (local only) pulls pinned Hugging Face files, applies stratified sampling,
   renders the zero-shot prompts and publishes the immutable, model-independent eval set to
   ``data/benchmarks/external_eval/{singlish,mandarin,malay}/``. That folder is the single source of
   truth: Modal receives an uploaded copy and never re-samples.
2. ``prepare`` reads that set, pins the checkpoint and writes
   ``prepared_inputs.jsonl`` + ``resolved_vllm_config.yaml`` + ``manifest.json``.

This module never talks to vLLM. The job file is streamed into the engine by the
unchanged offline worker (``singlish.serve.offline_replay``) on Modal
(``infra/modal/eval.py``). Loaders, prompts and frozen-write helpers are shared with
the API benchmark in ``singlish.eval.multilingual_bench``.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random

import yaml
from jinja2 import Environment, StrictUndefined

from singlish.data.grid import allocate
from singlish.data.replay import atomic_json, digest
from singlish.data.replay_prepare import file_hash, load_config, resolve_model, shard_for, valid_id
from singlish.eval.multilingual_bench import MMLU_FIELDS, MMLU_META, encode_jsonl, hf_fetch, read_table, verify_files, write_frozen
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT

EVAL_CONFIG = "configs/eval/external_eval_v2.yaml"
DEFAULT_VLLM = PROJECT_ROOT / "configs/serve/vllm_eval.yaml"
PROFILES = {"main", "spike"}
EFFORTS = {"none", "low", "medium", "high"}
SEAT_NAME = "seat_en2sg"
# One folder per evaluated language below the eval-set root.
LANGUAGE_DIRS = {SEAT_NAME: "singlish", "gmmlu_zh": "mandarin", "gmmlu_ms": "malay"}
# Reasoning effort shapes jobs, not the frozen eval set (whose prompts are part of it).
JOB_ONLY_KEYS = {"reasoning_effort"}
IMPLEMENTATION = ["src/singlish/data/eval_release.py", "src/singlish/data/eval_prepare.py", "src/singlish/eval/multilingual_bench.py", "src/singlish/data/replay.py",
    "src/singlish/data/replay_prepare.py", "src/singlish/serve/offline_replay.py", "src/singlish/serve/replay_run.py",
    "src/singlish/data/grid.py", "src/singlish/data/schema.py", "infra/modal/eval.py", "uv.lock"]


def mmlu_name(code):
    return f"gmmlu_{code}"


# --------------------------------------------------------------------------- config


def load_eval_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("release", "eval_set_root"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"Expected {key}.")
    valid_id(config["release"])
    if type(config.get("seed")) is not int or type(config.get("spike_per_dataset")) is not int or config["spike_per_dataset"] < 1:
        raise ValueError("Expected an integer seed and a positive spike_per_dataset.")
    datasets = config.get("datasets", {})
    if set(datasets) != {"seat", "global_mmlu"}:
        raise ValueError("Expected exactly the seat and global_mmlu datasets.")
    seat, mmlu = datasets["seat"], datasets["global_mmlu"]
    if seat.get("direction") != "en2sg":
        raise ValueError("Only the English->Singlish SEAT direction is configured for this eval.")
    for name, spec in datasets.items():
        if type(spec.get("n_samples")) is not int or spec["n_samples"] < 1:
            raise ValueError(f"{name}.n_samples must be a positive integer.")
        if spec.get("reasoning_effort") not in EFFORTS:
            raise ValueError(f"{name}.reasoning_effort must be one of {sorted(EFFORTS)}.")
        if not spec.get("revision") or not spec.get("dataset_id"):
            raise ValueError(f"{name} needs a dataset_id and pinned revision.")
    if type(seat.get("length_bins")) is not int or seat["length_bins"] < 1:
        raise ValueError("seat.length_bins must be a positive integer.")
    if not isinstance(mmlu.get("languages"), dict) or not mmlu["languages"]:
        raise ValueError("global_mmlu.languages must map language codes to prompt paths.")
    if mmlu.get("stratify_by") not in MMLU_META:
        raise ValueError(f"global_mmlu.stratify_by must be one of {list(MMLU_META)}.")
    unknown = {mmlu_name(code) for code in mmlu["languages"]} - set(LANGUAGE_DIRS)
    if unknown:
        raise ValueError(f"No output folder is defined for {sorted(unknown)}; extend LANGUAGE_DIRS.")
    if "splits" in config:
        if set(config["splits"]) != {"dev", "test"}:
            raise ValueError("Expected dev and test split counts.")
        for split, counts in config["splits"].items():
            if set(counts) != {"seat", "global_mmlu"} or any(type(n) is not int or n < 1 for n in counts.values()):
                raise ValueError(f"Invalid split counts for {split}.")
        if not config.get("exposure", {}).get("eval_sets") or not config.get("exposure", {}).get("run_roots"):
            raise ValueError("Split releases require historical eval_sets and run_roots.")
    return config


def select_eval_split(config, split=None):
    if "splits" not in config:
        if split is not None:
            raise ValueError("This legacy release has no selectable eval split.")
        return config
    split = split or config.get("eval_split", "dev")
    if split not in config["splits"]:
        raise ValueError("eval split must be dev or test")
    selected = deepcopy(config)
    selected["release_counts"] = config.get("release_counts", {name: spec["n_samples"] for name, spec in config["datasets"].items()})
    selected["eval_split"] = split
    selected["release_root"] = config.get("release_root", config["eval_set_root"])
    selected["eval_set_root"] = f"{selected['release_root']}/{split}"
    for name, count in config["splits"][split].items():
        selected["datasets"][name]["n_samples"] = count
    return selected


def data_identity(config, root=PROJECT_ROOT):
    """Everything that decides the frozen rows and prompt text; reasoning effort is excluded."""
    datasets = {name: {k: v for k, v in spec.items() if k not in JOB_ONLY_KEYS} for name, spec in config["datasets"].items()}
    templates = {name: file_hash(Path(root) / path) for name, path in prompt_paths(config).items()}
    identity = {"release": config["release"], "seed": config["seed"], "datasets": datasets, "template_sha256": templates}
    if "splits" in config:
        identity.update(eval_split=config.get("eval_split"), splits=config["splits"], exposure=config["exposure"])
    return identity


def eval_set_dir(config, data_root):
    return Path(data_root) / config["eval_set_root"]


def prompt_paths(config):
    paths = {SEAT_NAME: config["datasets"]["seat"]["prompt"]}
    paths.update({mmlu_name(code): path for code, path in config["datasets"]["global_mmlu"]["languages"].items()})
    return paths


# --------------------------------------------------------------------------- step 1: eval set


def select_seat(rows, spec, seed, excluded=(), *, normalize_sources=False):
    """Stratify by English character-length quantile bins over the de-duplicated pool."""
    from singlish.data.decontaminate import normalize_prompt

    pairs, seen, duplicates = [], set(), 0
    excluded = set(excluded)
    for index, row in enumerate(rows):
        singlish, english = str(row.get("singlish") or "").strip(), str(row.get("english") or "").strip()
        if not singlish or not english:
            raise ValueError(f"SEAT row {index} has an empty side.")
        key = normalize_prompt(english) if normalize_sources else english
        if key in excluded:
            continue
        if key in seen:
            # A repeated English source would weight one prompt twice.
            duplicates += 1
            continue
        seen.add(key)
        pairs.append({"row_index": index, "english": english, "singlish": singlish})
    if spec["n_samples"] > len(pairs):
        raise ValueError(f"SEAT shortfall: {len(pairs)} unique English inputs, need {spec['n_samples']}.")
    lengths = sorted(len(pair["english"]) for pair in pairs)
    bins = spec["length_bins"]
    edges = [lengths[(len(lengths) * k) // bins] for k in range(1, bins)]
    pools = defaultdict(list)
    for pair in pairs:
        pools[bisect_right(edges, len(pair["english"]))].append(pair)
    quotas = allocate(spec["n_samples"], {b: len(pools[b]) for b in sorted(pools)})
    rng = random.Random(f"{seed}:seat")
    selected = []
    for b in sorted(pools):
        if quotas[b] > len(pools[b]):
            raise ValueError(f"SEAT length bin {b} shortfall.")
        selected.extend((b, pair) for pair in rng.sample(pools[b], quotas[b]))
    records = [{"sample_id": f"seat_en2sg_{pair['row_index'] + 1:04d}", "row_index": pair["row_index"],
                "source_text": pair["english"], "reference": pair["singlish"], "length_chars": len(pair["english"]),
                "length_bin": b} for b, pair in sorted(selected, key=lambda item: item[1]["row_index"])]
    info = {"rows": len(rows), "duplicate_english_dropped": duplicates, "pool": len(pairs), "length_bin_edges": edges,
            "pool_by_bin": {str(b): len(pools[b]) for b in sorted(pools)}, "selected_by_bin": {str(b): quotas[b] for b in sorted(pools)}}
    return records, info


def select_mmlu(tables, spec, seed):
    """Aligned question IDs, proportionally stratified, identical across languages."""
    codes, key = list(tables), spec["stratify_by"]
    common = set.intersection(*(set(table) for table in tables.values()))
    empty, misaligned, pool = [], [], []
    for sid in sorted(common):
        rows = [tables[code][sid] for code in codes]
        if any(not str(row.get(name) or "").strip() for row in rows for name in MMLU_FIELDS):
            empty.append(sid)
            continue
        answers = {str(row["answer"]).strip().upper() for row in rows}
        if len(answers) != 1 or len({row["subject"] for row in rows}) != 1 or len({row.get(key) for row in rows}) != 1:
            misaligned.append(sid)
            continue
        if answers.pop() not in {"A", "B", "C", "D"}:
            raise ValueError(f"Unexpected Global-MMLU answer for {sid}.")
        pool.append(sid)
    if spec["n_samples"] > len(pool):
        raise ValueError(f"Global-MMLU shortfall: {len(pool)} aligned questions, need {spec['n_samples']}.")
    strata = defaultdict(list)
    for sid in pool:
        strata[str(tables[codes[0]][sid].get(key))].append(sid)
    quotas = allocate(spec["n_samples"], {name: len(strata[name]) for name in sorted(strata)})
    rng = random.Random(f"{seed}:global_mmlu")
    sample_ids = sorted(sid for name in sorted(strata) for sid in rng.sample(strata[name], quotas[name]))
    records = {}
    for code in codes:
        records[code] = []
        for sid in sample_ids:
            row = tables[code][sid]
            record = {"sample_id": sid, "language": code, "reference": str(row["answer"]).strip().upper()}
            record.update({name: row[name] for name in MMLU_FIELDS if name != "answer"})
            record.update({name: row.get(name) for name in MMLU_META})
            records[code].append(record)
    info = {"common_ids": len(common), "dropped_empty": len(empty), "dropped_misaligned": len(misaligned),
            "misaligned_ids": misaligned, "pool": len(pool), "stratify_by": key,
            "pool_by_stratum": {name: len(strata[name]) for name in sorted(strata)}, "selected_by_stratum": quotas,
            "sample_ids": sample_ids}
    return records, info


def verify_eval_set(directory, identity=None):
    directory = Path(directory)
    path = directory / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Eval set missing at {directory}: build it locally (make eval-ext-set), then upload it (make eval-ext-upload).")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if identity is not None and manifest["identity"] != identity:
        raise ValueError(f"The eval set at {directory} was published with a different selection or prompts; "
                         "it is immutable, so set a new eval_set_root (and release) in the eval config.")
    verify_files(directory, manifest["files"])
    return manifest


def render_prompts(config, name, rows, root=PROJECT_ROOT):
    environment = Environment(undefined=StrictUndefined, keep_trailing_newline=False, autoescape=False)
    template = environment.from_string((Path(root) / prompt_paths(config)[name]).read_text(encoding="utf-8"))
    prompts = []
    for row in rows:
        variables = {"text": row["source_text"]} if name == SEAT_NAME else {field: row[field] for field in MMLU_FIELDS if field != "answer"}
        prompts.append({"sample_id": row["sample_id"], "prompt": template.render(**variables), "reference": row["reference"]})
    return prompts


def frozen_json(path, value):
    return write_frozen(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def build_eval_set(config, data_root, fetch=hf_fetch, root=PROJECT_ROOT):
    """Sample and render once, locally; an existing set is verified and reused, never resampled."""
    if "splits" in config:
        from singlish.data.eval_release import build_release
        return build_release(config, data_root, fetch, root)
    directory = eval_set_dir(config, data_root)
    identity = data_identity(config, root)
    if (directory / "manifest.json").exists():
        return verify_eval_set(directory, identity)
    seat_spec, mmlu_spec = config["datasets"]["seat"], config["datasets"]["global_mmlu"]
    source = fetch(seat_spec["dataset_id"], seat_spec["filename"], seat_spec["revision"])
    sources = {SEAT_NAME: file_hash(source)}
    seat, seat_info = select_seat(read_table(source), seat_spec, config["seed"])
    tables = {}
    for code in sorted(mmlu_spec["languages"]):
        path = fetch(mmlu_spec["dataset_id"], mmlu_spec["file_pattern"].format(code=code, split=mmlu_spec["split"]), mmlu_spec["revision"])
        sources[mmlu_name(code)] = file_hash(path)
        rows = read_table(path)
        tables[code] = {row["sample_id"]: row for row in rows}
        if len(tables[code]) != len(rows):
            raise ValueError(f"Global-MMLU {code} has duplicate sample_id values.")
    mmlu, mmlu_info = select_mmlu(tables, mmlu_spec, config["seed"])
    return publish_eval_set(config, data_root, seat, seat_info, mmlu, mmlu_info, sources, root)


def publish_eval_set(config, data_root, seat, seat_info, mmlu, mmlu_info, sources, root=PROJECT_ROOT, extra_files=None):
    directory = eval_set_dir(config, data_root)
    identity = data_identity(config, root)
    seat_spec, mmlu_spec = config["datasets"]["seat"], config["datasets"]["global_mmlu"]
    mmlu_summary = {k: v for k, v in mmlu_info.items() if k not in {"sample_ids", "misaligned_ids"}}
    selections = {SEAT_NAME: (seat, seat_spec, "en", seat_info)}
    selections.update({mmlu_name(code): (records, mmlu_spec, code, mmlu_summary) for code, records in mmlu.items()})
    templates = identity["template_sha256"]
    files, folders = dict(extra_files or {}), {}
    # Per-language folders first; the top-level manifest is written last and publishes the set.
    for name, (records, spec, code, info) in selections.items():
        folder = LANGUAGE_DIRS[name]
        entries = {}
        for kind, rows in (("samples", records), ("prompts", render_prompts(config, name, records, root))):
            relative = f"{folder}/{kind}.jsonl"
            entries[kind] = {"path": relative, "sha256": write_frozen(directory / relative, encode_jsonl(rows))}
        summary = {"dataset": name, "folder": folder, "language": LANGUAGE_DIRS[name], "source_language": code,
                   "dataset_id": spec["dataset_id"], "revision": spec["revision"], "split": spec.get("split", "train"),
                   "seed": config["seed"], "release": config["release"], "count": len(records),
                   "prompt_template": prompt_paths(config)[name], "prompt_template_sha256": templates[name],
                   "source_sha256": sources[name], "sampling": info,
                   "files": {kind: {"path": Path(e["path"]).name, "sha256": e["sha256"]} for kind, e in entries.items()}}
        relative = f"{folder}/manifest.json"
        entries["manifest"] = {"path": relative, "sha256": frozen_json(directory / relative, summary)}
        files.update({f"{name}:{kind}": entry for kind, entry in entries.items()})
        folders[name] = folder
    manifest = {"identity": identity, "source_sha256": sources, "seat": seat_info, "global_mmlu": mmlu_info,
                "folders": folders, "files": files, "counts": {name: len(sel[0]) for name, sel in selections.items()}}
    frozen_json(directory / "manifest.json", manifest)
    return manifest


def load_eval_set(directory, manifest):
    """Samples joined with their frozen prompt text, per dataset."""
    directory, result = Path(directory), {}
    for name in manifest["folders"]:
        samples = list(read_jsonl(directory / manifest["files"][f"{name}:samples"]["path"]))
        prompts = list(read_jsonl(directory / manifest["files"][f"{name}:prompts"]["path"]))
        if [row["sample_id"] for row in samples] != [row["sample_id"] for row in prompts]:
            raise ValueError(f"{name}: samples and prompts are not aligned.")
        result[name] = [{**sample, "prompt": prompt["prompt"]} for sample, prompt in zip(samples, prompts)]
    return result


def eval_set_files(directory, identity=None):
    """Verified bytes of a published eval set, for upload; the manifest is included."""
    directory = Path(directory)
    manifest = verify_eval_set(directory, identity)
    files = {entry["path"]: (directory / entry["path"]).read_bytes() for entry in manifest["files"].values()}
    files["manifest.json"] = (directory / "manifest.json").read_bytes()
    return files


def write_eval_set_files(files, target):
    """Write an uploaded eval set: check every byte against its manifest, never overwrite, manifest last."""
    from hashlib import sha256
    from singlish.serve.replay_run import atomic_write_bytes, safe_relative
    target = Path(target)
    manifest = json.loads(files["manifest.json"])
    expected = {entry["path"]: entry["sha256"] for entry in manifest["files"].values()}
    if set(files) != set(expected) | {"manifest.json"}:
        raise ValueError("Upload does not match the eval-set manifest file list.")
    for relative in sorted(expected) + ["manifest.json"]:
        payload = files[relative]
        if relative != "manifest.json" and sha256(payload).hexdigest() != expected[relative]:
            raise ValueError(f"Uploaded file does not match its checksum: {relative}")
        path = target / safe_relative(relative)
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"A different eval set already exists at {path}; choose a new eval_set_root.")
            continue
        atomic_write_bytes(path, payload)
    return verify_eval_set(target, manifest["identity"])


# --------------------------------------------------------------------------- step 2: jobs


def build_jobs(config, eval_set, num_workers, profile="main"):
    """One single-turn job per sample, carrying the frozen prompt text, in the `replay_steps` shape."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}.")
    jobs = []
    for name in sorted(eval_set):
        rows = eval_set[name][:config["spike_per_dataset"]] if profile == "spike" else eval_set[name]
        seat = name == SEAT_NAME
        spec = config["datasets"]["seat" if seat else "global_mmlu"]
        for row in rows:
            if seat:
                verification = {"reference": row["reference"], "source_text": row["source_text"], "length_bin": row["length_bin"]}
            else:
                verification = {"reference": row["reference"], **{field: row.get(field) for field in MMLU_META}}
            job = {"id": f"{profile}-{name}-{row['sample_id']}", "prompt": row["prompt"], "source_dataset": name,
                   "source_id": f"{name}:{row['sample_id']}", "sample_id": row["sample_id"],
                   # One MMLU question shares a group (and a worker) across languages.
                   "source_group_id": f"{'seat' if seat else 'gmmlu'}:{row['sample_id']}",
                   "task": "translation" if seat else "mcq", "subtype": name, "mix": "eval",
                   "language": LANGUAGE_DIRS[name], "input_source": "public_benchmark",
                   "target_source": "model_generated", "reasoning_effort": spec["reasoning_effort"],
                   "verification": verification, "register": "n/a", "length": "short", "turns": 1}
            job["shard"] = shard_for(job, num_workers)
            jobs.append(job)
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate eval job IDs.")
    return jobs


def implementation_identity(config, root=PROJECT_ROOT):
    root = Path(root)
    return {name: file_hash(root / name) for name in IMPLEMENTATION + sorted(set(prompt_paths(config).values()))}


def preparation_dir(data_root, preparation_id):
    return Path(data_root) / "eval_preparations" / valid_id(preparation_id)


def prepare(data_root, preparation_id, vllm_config, *, eval_config=None, profile="main", cache="/models/huggingface",
            commit=lambda: None, root=PROJECT_ROOT, fetch=hf_fetch, allow_build=False):
    """Read the published eval set (building it only when allowed, i.e. locally), then publish the job file.

    On Modal ``allow_build`` stays False: the set must have been uploaded from the local source of truth.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}.")
    root = Path(root)
    config = select_eval_split(eval_config or load_eval_config(root / EVAL_CONFIG))
    directory = preparation_dir(data_root, preparation_id)
    directory.mkdir(parents=True, exist_ok=True)
    identity = deepcopy({"vllm": vllm_config, "eval": config, "profile": profile, "implementation": implementation_identity(config, root)})
    if (directory / "manifest.json").exists():
        if verify_preparation(directory, data_root, root)["identity"] != identity:
            raise ValueError("Preparation differs; use a fresh preparation ID.")
        return str(directory)
    intent = directory / "intent.json"
    if intent.exists() and json.loads(intent.read_text()) != identity:
        raise ValueError("Preparation intent differs; use a fresh preparation ID.")
    atomic_json(intent, identity)
    commit()
    set_dir = eval_set_dir(config, data_root)
    if allow_build:
        eval_manifest = build_eval_set(config, data_root, fetch, root)
    else:
        eval_manifest = verify_eval_set(set_dir, data_identity(config, root))
    commit()
    jobs = build_jobs(config, load_eval_set(set_dir, eval_manifest), vllm_config["execution"]["num_workers"], profile)
    resolved = resolve_model(vllm_config, cache)
    from singlish.data.generate import atomic_write
    jobs_path = directory / "prepared_inputs.jsonl"
    atomic_write(jobs_path, (json.dumps(job, ensure_ascii=False) + "\n" for job in jobs))
    atomic_write(directory / "resolved_vllm_config.yaml", [yaml.safe_dump(resolved, sort_keys=False)])
    atomic_json(directory / "manifest.json", {"identity": identity, "resolved": resolved,
        "eval_set": {"path": str(set_dir.relative_to(data_root)), "manifest_sha256": file_hash(set_dir / "manifest.json")},
        "jobs_sha256": file_hash(jobs_path), "planned": len(jobs),
        "per_dataset": dict(sorted(Counter(job["source_dataset"] for job in jobs).items())), "max_tool_steps": 1})
    commit()
    return str(directory)


def verify_preparation(directory, data_root, root=PROJECT_ROOT, *, check_model=False):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["identity"]["implementation"] != implementation_identity(manifest["identity"]["eval"], root):
        raise ValueError("Implementation differs from preparation; prepare a new ID.")
    set_dir = Path(data_root) / manifest["eval_set"]["path"]
    if file_hash(set_dir / "manifest.json") != manifest["eval_set"]["manifest_sha256"]:
        raise ValueError("Eval set changed.")
    verify_eval_set(set_dir)
    if file_hash(directory / "prepared_inputs.jsonl") != manifest["jobs_sha256"]:
        raise ValueError("Prepared jobs changed.")
    if yaml.safe_load((directory / "resolved_vllm_config.yaml").read_text()) != manifest["resolved"]:
        raise ValueError("Resolved configuration changed.")
    if check_model:
        model = manifest["resolved"]["model"]
        for base, files in ((model["local_path"], model["files"]), (model["tokenizer_local_path"], model["tokenizer_files"])):
            for name, expected in files.items():
                if file_hash(Path(base) / name) != expected:
                    raise ValueError(f"Checkpoint file changed: {name}")
    return manifest


# --------------------------------------------------------------------------- contamination guard


def export_seat_benchmark(config, data_root, fetch=hf_fetch, split="eval/seat/test"):
    """Freeze all SEAT pairs as a benchmark split so future SFT inputs are screened against them.

    Writes below ``<data_root>/benchmarks``; it never edits ``CHECKSUMS`` (that hash is part of
    existing preparation identities). Returns the line to add when cutting the next data release.
    """
    spec = config["datasets"]["seat"]
    rows = read_table(fetch(spec["dataset_id"], spec["filename"], spec["revision"]))
    records = [{"id": f"seat_{index + 1:04d}", "source_text": str(row["english"]).strip(), "target": str(row["singlish"]).strip()}
               for index, row in enumerate(rows)]
    relative = f"{split}/seat.jsonl"
    checksum = write_frozen(Path(data_root) / "benchmarks" / relative, encode_jsonl(records))
    return {"split": split, "rows": len(records), "checksums_line": f"{checksum}  {relative}"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Validate or build the external eval inputs (no GPU, no vLLM).")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / EVAL_CONFIG)
    parser.add_argument("--vllm-config", type=Path, default=DEFAULT_VLLM)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--eval-split", choices=("dev", "test"))
    parser.add_argument("--profile", default="main", choices=sorted(PROFILES))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build-eval-set", action="store_true", help="Pull from Hugging Face and publish the eval set (network).")
    action.add_argument("--render-jobs", type=Path, help="Write jobs for an existing eval set to this file, for inspection.")
    action.add_argument("--export-seat-benchmark", action="store_true", help="Freeze all SEAT pairs as a benchmark split (network).")
    action.add_argument("--publish-screening", action="store_true", help="Publish checksummed screening exports from frozen sets and full SEAT (network for full SEAT).")
    args = parser.parse_args()
    eval_config, vllm = load_eval_config(args.config), load_config(args.vllm_config)
    raw_config = eval_config
    if not args.build_eval_set:
        eval_config = select_eval_split(eval_config, args.eval_split)
    if args.build_eval_set and args.eval_split:
        parser.error("--build-eval-set publishes both splits; omit --eval-split")
    if args.publish_screening:
        from singlish.data.eval_release import publish_screening
        print(json.dumps(publish_screening(raw_config, args.data_root), indent=2))
    elif args.build_eval_set:
        print(json.dumps(build_eval_set(eval_config, args.data_root)["counts"], indent=2))
    elif args.render_jobs:
        directory = eval_set_dir(eval_config, args.data_root)
        jobs = build_jobs(eval_config, load_eval_set(directory, verify_eval_set(directory, data_identity(eval_config))),
                          vllm["execution"]["num_workers"], args.profile)
        args.render_jobs.write_text("".join(json.dumps(job, ensure_ascii=False) + "\n" for job in jobs), encoding="utf-8")
        print(json.dumps(dict(Counter(job["source_dataset"] for job in jobs)), indent=2))
    elif args.export_seat_benchmark:
        print(json.dumps(export_seat_benchmark(eval_config, args.data_root), indent=2))
    else:
        mmlu = eval_config["datasets"]["global_mmlu"]
        counts = {SEAT_NAME: eval_config["datasets"]["seat"]["n_samples"], **{mmlu_name(c): mmlu["n_samples"] for c in sorted(mmlu["languages"])}}
        if args.profile == "spike":
            counts = {name: min(n, eval_config["spike_per_dataset"]) for name, n in counts.items()}
        print(json.dumps({"planned": counts, "total": sum(counts.values()), "model": vllm["model"]["name_or_path"],
            "temperature": vllm["sampling"]["temperature"], "gpu": f"{vllm['execution']['gpu_type']}:{vllm['execution']['num_workers']}",
            "eval_set": str(eval_set_dir(eval_config, args.data_root)),
            "eval_set_published": (eval_set_dir(eval_config, args.data_root) / "manifest.json").exists(), "config_sha256": digest(vllm),
            "note": "Configuration only; no dataset, model or GPU access."}, indent=2))
