"""CPU preparation and two independent offline GPU replicas on Modal.

Run `modal run infra/modal/replay.py --help` for stage commands.
Set INKLING_VLLM_CONFIG to select another dedicated engine configuration.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from singlish.data.replay_prepare import load_config, load_data_configs, preparation_lease_key, prepare, valid_id, verify_preparation
from singlish.serve.replay_run import Lease, fetch, init_run, release_lease, run_status, supervise, write_benchmarks

CONFIG_PATH = Path(os.environ.get("INKLING_VLLM_CONFIG", ROOT / "configs/serve/vllm_replay.yaml"))
CONFIG = load_config(CONFIG_PATH)
TRAINING = load_data_configs(ROOT)[0]
PREPARATION_LEASE = preparation_lease_key(TRAINING)
ARTIFACT_NAME = os.environ.get("INKLING_ARTIFACT_VOLUME", "inkling-replay-artifacts")
MODEL_NAME = os.environ.get("INKLING_MODEL_VOLUME", "inkling-replay-models")
CACHE_NAME = os.environ.get("INKLING_CACHE_VOLUME", "inkling-replay-vllm-cache")
HF_SECRET = os.environ.get("INKLING_HF_SECRET", "huggingface")
DATA = Path("/artifacts")

app = modal.App("inkling-offline-replay")
artifacts = modal.Volume.from_name(ARTIFACT_NAME, create_if_missing=True, version=2)
models = modal.Volume.from_name(MODEL_NAME, create_if_missing=True, version=2)
cache = modal.Volume.from_name(CACHE_NAME, create_if_missing=True, version=2)
leases = modal.Dict.from_name("inkling-replay-leases", create_if_missing=True)
volumes = {"/artifacts": artifacts, "/models": models, "/compile-cache": cache}
if CONFIG["model"]["source"] == "volume":
    volumes["/checkpoints"] = modal.Volume.from_name(CONFIG["model"]["volume_name"])


def add_project(image):
    # Explicit allowlist: never upload .env, .git, local weights, caches or data.
    image = image.add_local_dir(ROOT / "src", "/app/src", copy=True)
    image = image.add_local_dir(ROOT / "configs", "/app/configs", copy=True)
    image = image.add_local_dir(ROOT / "infra", "/app/infra", copy=True)
    for name in ("pyproject.toml", "uv.lock", "README.md"):
        image = image.add_local_file(ROOT / name, f"/app/{name}", copy=True)
    image = image.add_local_file(CONFIG_PATH, "/app/selected_vllm_config.yaml", copy=True)
    return image.workdir("/app").env({"INKLING_VLLM_CONFIG": "/app/selected_vllm_config.yaml", "PYTHONPATH": "/app/src", "HF_HOME": "/models/huggingface",
        "INKLING_ARTIFACT_VOLUME": ARTIFACT_NAME})


cpu_image = add_project(modal.Image.debian_slim(python_version="3.12").pip_install("uv==0.9.13"))
cpu_image = cpu_image.run_commands(
    "uv export --locked --no-dev --group pipeline --no-emit-project --format requirements-txt > /tmp/pipeline.txt",
    "uv pip install --system -r /tmp/pipeline.txt")
gpu_image = add_project(modal.Image.from_registry(CONFIG["image"]).entrypoint([])
    .uv_pip_install("modal==1.6.3", "pyyaml>=6,<7", "requests>=2.32,<3", "jinja2>=3.1,<4"))


def lease(key):
    return Lease(leases, key)


@app.function(image=cpu_image, cpu=8, memory=32768, timeout=86400, volumes=volumes,
              secrets=[modal.Secret.from_name(HF_SECRET)])
def prepare_cpu(preparation_id: str, config: dict, profile: str):
    with lease(PREPARATION_LEASE):
        # CPU and GPU image copies have identical implementation identities.
        path = prepare(DATA, preparation_id, config, profile=profile, root=Path("/app"),
            cache="/models/huggingface", commit=artifacts.commit)
        models.commit()
        artifacts.commit()
        return path


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=3600, volumes=volumes)
def preflight_gpu(preparation_id: str, run_id: str, config: dict):
    """Fail, or report a sealed run, before requesting any GPU."""
    directory = DATA / "preparations" / valid_id(preparation_id)
    manifest = verify_preparation(directory, DATA, Path("/app"), check_model=True)
    if manifest["identity"]["vllm"] != config:
        raise ValueError("Dedicated config differs from preparation; prepare a fresh ID.")
    run_dir = DATA / "generated" / valid_id(run_id) / "inkling_base"
    status = run_status(run_dir) if (run_dir / "manifest.json").exists() else "incomplete"
    report = json.loads((run_dir / "report.json").read_text()) if status == "complete" else None
    return {"planned": manifest["planned"], "status": status, "report": report}


EXECUTION, RUNTIME = CONFIG["execution"], CONFIG["runtime"]


@app.function(image=gpu_image, gpu=f"{EXECUTION['gpu_type']}:{EXECUTION['num_workers']}",
              cpu=EXECUTION["cpu"], memory=EXECUTION["memory_mib"], timeout=RUNTIME["job_timeout_seconds"],
              startup_timeout=RUNTIME["container_startup_timeout_seconds"], volumes=volumes)
def generate_gpu(preparation_id: str, run_id: str, config: dict):
    with lease(f"generation:{valid_id(run_id)}") as held:
        artifacts.reload()
        models.reload()
        preparation = DATA / "preparations" / valid_id(preparation_id)
        manifest = verify_preparation(preparation, DATA, Path("/app"))
        if manifest["identity"]["vllm"] != config or config != CONFIG:
            raise ValueError("Generation config differs from preparation or allocated resources.")
        run_dir = DATA / "generated" / run_id / "inkling_base"
        init_run(run_dir, preparation, manifest, run_id)
        if run_status(run_dir) == "complete":
            raise ValueError("Run is already published; use a fresh run ID to regenerate.")
        artifacts.commit()
        try:
            report = supervise(run_dir, config, lease=held)
            return {"path": str(run_dir), "report": report}
        finally:
            artifacts.commit()
            cache.commit()


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, timeout=3600)
def upload_benchmarks(files: dict[str, bytes]):
    """Explicit benchmark upload; never copy arbitrary local data or secrets."""
    with lease(PREPARATION_LEASE):
        digest_value = write_benchmarks(files, DATA / "benchmarks", TRAINING["benchmark_splits"])
        artifacts.commit()
        return digest_value


@app.local_entrypoint()
def main(stage: str = "check", preparation_id: str = "", run_id: str = "", job_profile: str = "main",
         benchmark_dir: str = "", output: str = "", lease_key: str = "", force: bool = False):
    """Stages: check, upload-benchmarks, prepare, generate, all, fetch, release-lease.

    Resume by repeating generate with the same preparation/run/config.
    --job-profile spike generates one training input per source; pulls stay complete.
    (Not --profile: that flag belongs to Modal and selects the Modal account profile.)
    A finished (sealed) run is reported, never regenerated.
    """
    config = deepcopy(CONFIG)
    if stage == "check":
        print(json.dumps({"config": str(CONFIG_PATH), "gpu": f"{config['execution']['gpu_type']}:{config['execution']['num_workers']}",
            "image": config["image"], "note": "Configuration only; no inference or source access."}, indent=2))
        return
    if job_profile not in {"main", "pilot", "spike"}:
        raise ValueError("--job-profile must be main, pilot or spike.")
    if stage == "upload-benchmarks":
        if not benchmark_dir:
            raise ValueError("Supply --benchmark-dir with frozen references and CHECKSUMS.")
        directory = Path(benchmark_dir)
        from singlish.data.decontaminate import load_benchmarks
        load_benchmarks(directory, TRAINING["benchmark_splits"])
        files = {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file() and (p.suffix == ".jsonl" or p.name == "CHECKSUMS")}
        print(upload_benchmarks.remote(files))
    elif stage in {"prepare", "generate", "all"}:
        valid_id(preparation_id)
        if stage in {"prepare", "all"}:
            prepare_cpu.remote(preparation_id, config, job_profile)
        if stage in {"generate", "all"}:
            valid_id(run_id)
            status = preflight_gpu.remote(preparation_id, run_id, config)
            if status["status"] == "complete":
                print(json.dumps({"status": "complete", "note": "Run already published; no GPU allocated.", "report": status["report"]}, indent=2))
                return
            print(generate_gpu.remote(preparation_id, run_id, config))
    elif stage == "fetch":
        valid_id(run_id)
        if not output:
            raise ValueError("Supply a new --output directory for downloaded artifacts.")
        prefix = f"generated/{run_id}/inkling_base"
        paths = [entry.path for entry in artifacts.iterdir(prefix, recursive=True) if entry.type == modal.volume.FileEntryType.FILE]
        fetch(paths, artifacts.read_file, prefix, output)
    elif stage == "release-lease":
        if not lease_key:
            raise ValueError("Supply --lease-key (for example generation:<run-id> or " + PREPARATION_LEASE + ").")
        print(json.dumps({"released": release_lease(leases, lease_key, force=force)}, indent=2, default=str))
    else:
        raise ValueError("Unknown stage; choose check, upload-benchmarks, prepare, generate, all, fetch or release-lease.")
