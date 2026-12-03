"""CPU preparation and immutable identities for Modal offline replay."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

import yaml

from singlish.data.replay import atomic_json, build_replay_jobs, digest
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT

DEFAULT_VLLM = PROJECT_ROOT / "configs/serve/vllm_replay.yaml"
TRAINING_CONFIG = "configs/data/external_v3.yaml"
HELDOUT_CONFIG = "configs/data/external_heldout_v3.yaml"
REPLAY_CONFIG = "configs/data/gen_replay_v3.yaml"


def load_heldout_config(path):
    """Expand the held-out overlay onto its training base; only quotas may differ."""
    path = Path(path)
    overlay = yaml.safe_load(path.read_text())
    if set(overlay) != {"base", "release", "seed", "quotas"}:
        raise ValueError("Held-out overlay must contain exactly base, release, seed and quotas.")
    config = yaml.safe_load((path.parent / overlay["base"]).read_text())
    unknown = set(overlay["quotas"]) - set(config["sources"])
    if unknown:
        raise ValueError(f"Held-out quotas name unknown sources: {sorted(unknown)}")
    sources = {}
    for name, quotas in overlay["quotas"].items():
        spec = deepcopy(config["sources"][name])
        if set(quotas) != set(spec["quotas"]):
            raise ValueError(f"Held-out strata must match the training strata: {name}")
        if any(type(count) is not int or count < 1 for count in quotas.values()):
            raise ValueError(f"Held-out quotas must be positive integers: {name}")
        spec["quotas"] = dict(quotas)
        sources[name] = spec
    return {**config, "release": overlay["release"], "seed": overlay["seed"], "sources": sources}


def load_data_configs(root=PROJECT_ROOT):
    root = Path(root)
    return (yaml.safe_load((root / TRAINING_CONFIG).read_text()), load_heldout_config(root / HELDOUT_CONFIG),
            yaml.safe_load((root / REPLAY_CONFIG).read_text()))


def preparation_lease_key(training):
    return f"preparation-exports-{training['release']}"


def valid_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("IDs must contain 1–80 letters, digits, dots, underscores or hyphens.")
    return value


def load_config(path=DEFAULT_VLLM):
    config = yaml.safe_load(Path(path).read_text())
    for section in ("model", "execution", "engine", "sampling", "parsing", "runtime"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    model, engine, sampling = (config[key] for key in ("model", "engine", "sampling"))
    if model.get("source") not in {"huggingface", "volume"} or not model.get("name_or_path"):
        raise ValueError("Configure a huggingface or volume model and name_or_path.")
    if model["source"] == "volume" and (not model.get("volume_name") or not model["name_or_path"].startswith("/checkpoints/")):
        raise ValueError("Volume models require volume_name and a path below /checkpoints/.")
    for section, keys in (("execution", ("num_workers", "cpu", "memory_mib")), ("engine", ("max_model_len", "max_num_seqs", "max_num_batched_tokens")),
                          ("sampling", ("max_tokens",)), ("runtime", ("startup_timeout_seconds", "container_startup_timeout_seconds",
                           "job_timeout_seconds", "checkpoint_every_requests", "checkpoint_every_seconds"))):
        for key in keys:
            if type(config[section].get(key)) is not int or config[section][key] <= 0:
                raise ValueError(f"{section}.{key} must be a positive integer.")
    if not isinstance(config["execution"].get("gpu_type"), str) or not config["execution"]["gpu_type"]:
        raise ValueError("execution.gpu_type must be specified.")
    if engine.get("tensor_parallel_size") != 1:
        raise ValueError("Independent offline replicas require tensor_parallel_size: 1.")
    if not isinstance(engine.get("gpu_memory_utilization"), (float, int)) or not 0 < engine["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one.")
    for key in ("enable_prefix_caching", "enable_chunked_prefill", "enforce_eager", "disable_log_stats"):
        if type(engine.get(key)) is not bool:
            raise ValueError(f"engine.{key} must be boolean.")
    if sampling.get("n") != 1 or sampling.get("logprobs") is not None or sampling.get("prompt_logprobs") is not None:
        raise ValueError("Replay requires n=1 with logprobs and prompt_logprobs disabled.")
    if sampling["max_tokens"] >= engine["max_model_len"]:
        raise ValueError("Output allowance must leave room for prompt tokens.")
    if not isinstance(sampling.get("temperature"), (int, float)) or sampling["temperature"] < 0 or not 0 < sampling.get("top_p", 0) <= 1:
        raise ValueError("Invalid temperature or top_p.")
    if type(config["runtime"].get("seed")) is not int:
        raise ValueError("runtime.seed must be an integer.")
    speculative = engine.get("speculative_config")
    if speculative is not None and (not isinstance(speculative, dict) or speculative.get("method") != "dspark" or
            type(speculative.get("num_speculative_tokens")) is not int or speculative["num_speculative_tokens"] < 1 or
            speculative.get("draft_sample_method") != "probabilistic"):
        raise ValueError("Configure DSpark with positive num_speculative_tokens, or null to disable.")
    if any(not config["parsing"].get(key) for key in ("reasoning_parser", "tool_parser")):
        raise ValueError("Explicit reasoning and tool parsers are required.")
    if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", config.get("image", "")):
        raise ValueError("image must be an immutable container image digest.")
    return config


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_tree(directory):
    directory = Path(directory)
    return {str(p.relative_to(directory)): file_hash(p) for p in sorted(directory.rglob("*")) if p.is_file() and ".cache" not in p.parts}


def implementation_identity(root=PROJECT_ROOT):
    paths = ["src/data/pull_external.py", "src/singlish/data/replay.py", "src/singlish/data/replay_prepare.py",
             "src/singlish/serve/offline_replay.py", "src/singlish/serve/replay_run.py", "src/singlish/data/decontaminate.py",
             "src/singlish/data/grid.py", "src/singlish/data/schema.py", "infra/modal/replay.py", "uv.lock"]
    return {name: file_hash(Path(root) / name) for name in paths}


def inventory(directory):
    files = hash_tree(directory)
    if "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Expected a complete Hugging Face checkpoint with config.json and safetensors weights.")
    return files


def resolve_model(config, cache):
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    resolved = deepcopy(config)
    model = resolved["model"]
    if model["source"] == "huggingface":
        model["revision"] = HfApi().model_info(model["name_or_path"], revision=model.get("revision") or "main").sha
        model["local_path"] = snapshot_download(model["name_or_path"], revision=model["revision"], cache_dir=str(cache))
    else:
        model["local_path"] = model["name_or_path"]
    tokenizer_name = model.get("tokenizer_name_or_path") or model["name_or_path"]
    model["tokenizer_name_or_path"] = tokenizer_name
    if tokenizer_name == model["name_or_path"] and not model.get("tokenizer_revision"):
        model["tokenizer_revision"] = model.get("revision")
        model["tokenizer_local_path"] = model["local_path"]
    else:
        if Path(tokenizer_name).is_absolute():
            model["tokenizer_local_path"] = tokenizer_name
        else:
            model["tokenizer_revision"] = HfApi().model_info(tokenizer_name, revision=model.get("tokenizer_revision") or "main").sha
            model["tokenizer_local_path"] = snapshot_download(tokenizer_name, revision=model["tokenizer_revision"], cache_dir=str(cache))
    tokenizer = AutoTokenizer.from_pretrained(model["tokenizer_local_path"], trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError("The checkpoint tokenizer has no native chat template.")
    model["chat_template_sha256"] = digest(tokenizer.chat_template)
    model["files"] = inventory(model["local_path"])
    # Separate tokenizers may have no weights; fingerprint all of their files too.
    model["tokenizer_files"] = hash_tree(model["tokenizer_local_path"])
    return resolved


def exports(config, data_root, export_dir="external"):
    result, fingerprints = [], {}
    for name, spec in config["sources"].items():
        directory = Path(data_root) / export_dir / name / config["release"]
        manifest = json.loads((directory / "manifest.json").read_text())
        checksum = file_hash(directory / "inputs.jsonl")
        rows = list(read_jsonl(directory / "inputs.jsonl"))
        if checksum != manifest["output_sha256"] or len(rows) != sum(spec["quotas"].values()):
            raise ValueError(f"Invalid {export_dir} export: {name}")
        fingerprints[f"{export_dir}/{name}/{config['release']}/inputs.jsonl"] = checksum
        fingerprints[f"{export_dir}/{name}/{config['release']}/manifest.json"] = file_hash(directory / "manifest.json")
        result.extend(rows)
    return result, fingerprints


def split_keys(rows):
    from singlish.data.decontaminate import normalize_prompt
    ids, prompts = set(), set()
    for row in rows:
        ids.update((row["id"], row["source_group_id"]))
        prompts.update(normalize_prompt(p) for p in row.get("user_turns", [row.get("prompt")]))
    return ids, prompts


def shard_for(job, num_workers):
    return int(digest(job.get("source_group_id", job["id"])), 16) % num_workers


def prepare(data_root, preparation_id, config, *, profile="main", cache="/models/huggingface", commit=lambda: None, root=PROJECT_ROOT):
    """Run on CPU; publish the preparation manifest only after all inputs validate."""
    from data import pull_external as pull
    from singlish.data.decontaminate import BenchmarkScreen, E5Encoder, load_benchmarks

    valid_id(preparation_id)
    data_root, root = Path(data_root), Path(root)
    directory = data_root / "preparations" / preparation_id
    directory.mkdir(parents=True, exist_ok=True)
    training, heldout, replay = load_data_configs(root)
    references, benchmark_hash = load_benchmarks(data_root / "benchmarks", training["benchmark_splits"])
    identity = {"vllm": config, "training": training, "heldout": heldout, "replay": replay,
                "profile": profile, "benchmark_sha256": benchmark_hash, "implementation": implementation_identity(root)}
    # Snapshot: training/heldout/replay are annotated below and must not alter the identity.
    identity = deepcopy(identity)
    path = directory / "manifest.json"
    if path.exists():
        existing = verify_preparation(directory, data_root, root)
        if existing["identity"] != identity:
            raise ValueError("Preparation differs; use a fresh preparation ID.")
        return str(directory)
    # Record intent before any export/download so interrupted preparations cannot change identity.
    intent = directory / "intent.json"
    if intent.exists() and json.loads(intent.read_text()) != identity:
        raise ValueError("Preparation intent differs; use a fresh preparation ID.")
    atomic_json(intent, identity)
    commit()
    screen = BenchmarkScreen(references, E5Encoder(training["embedding"]), training["embedding"]["threshold"])
    for settings in (training, heldout):
        settings["implementation_sha256"] = digest(identity["implementation"])
    if not pull.run_sources(training, tuple(training["sources"]), data_root, "full", benchmark_hash, screen, on_publish=commit):
        raise ValueError("Training export failed; no GPU will be allocated.")
    train_rows, train_files = exports(training, data_root)
    ids, prompts = split_keys(train_rows)
    heldout["training_exclusion_sha256"] = digest({"ids": sorted(ids), "prompts": sorted(prompts), "exports": train_files})
    if not pull.run_sources(heldout, tuple(heldout["sources"]), data_root, "full", benchmark_hash, screen,
            initial_seen=prompts, excluded_ids=ids, export_dir="heldout", on_publish=commit):
        raise ValueError("Held-out export failed; no GPU will be allocated.")
    held_rows, held_files = exports(heldout, data_root, "heldout")
    held_ids, held_prompts = split_keys(held_rows)
    if ids & held_ids or prompts & held_prompts:
        raise ValueError("Training and held-out exports overlap.")
    replay["external_root"] = "external"
    jobs = build_replay_jobs(replay, root=data_root, profile=profile)
    for job in jobs:
        job["shard"] = shard_for(job, config["execution"]["num_workers"])
    resolved = resolve_model(config, cache)
    from singlish.data.generate import atomic_write
    jobs_path = directory / "prepared_inputs.jsonl"
    atomic_write(jobs_path, (json.dumps(job, ensure_ascii=False) + "\n" for job in jobs))
    atomic_write(directory / "resolved_vllm_config.yaml", [yaml.safe_dump(resolved, sort_keys=False)])
    atomic_json(path, {"identity": identity, "resolved": resolved, "exports": train_files | held_files,
        "jobs_sha256": file_hash(jobs_path), "training_count": len(train_rows), "heldout_count": len(held_rows),
        "planned": len(jobs), "max_tool_steps": replay["max_tool_steps"]})
    commit()
    return str(directory)


def verify_preparation(directory, data_root, root=PROJECT_ROOT, *, check_model=False):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["identity"]["implementation"] != implementation_identity(root):
        raise ValueError("Implementation differs from preparation; prepare a new ID.")
    for relative, expected in manifest["exports"].items():
        if file_hash(Path(data_root) / relative) != expected:
            raise ValueError(f"Preparation export changed: {relative}")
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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Validate offline replay configuration without network or GPU allocation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_VLLM)
    args = parser.parse_args()
    settings = load_config(args.config)
    train, held, replay = load_data_configs()
    from singlish.data.replay import planned_counts, validate_config
    validate_config(replay)
    print(json.dumps({"training_inputs": sum(sum(s["quotas"].values()) for s in train["sources"].values()),
        "heldout_inputs": sum(sum(s["quotas"].values()) for s in held["sources"].values()),
        "generation_inputs": sum(planned_counts(replay, "main").values()),
        "gpu": f"{settings['execution']['gpu_type']}:{settings['execution']['num_workers']}",
        "config_sha256": digest(settings)}, indent=2))
