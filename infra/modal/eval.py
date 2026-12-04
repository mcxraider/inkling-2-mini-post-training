"""External eval (SEAT en->Singlish, Global-MMLU zh/ms) on Modal with offline vLLM.

The eval set's single source of truth is local: data/benchmarks/external_eval_v2/{dev,test}/ (make eval-ext-set).
`upload` copies it byte-for-byte to the artifact volume (also done automatically before `prepare`).
CPU `prepare` turns it into the job file without any dataset download (src/singlish/data/eval_prepare.py);
GPU `generate` streams it through the unchanged offline replay workers. Score locally after
`fetch` with `python -m singlish.eval.metrics --run-dir <dir>`.
Run `modal run infra/modal/eval.py --help` for stage commands.
Set INKLING_VLLM_CONFIG to evaluate another checkpoint (default configs/serve/vllm_eval.yaml).
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from singlish.data.eval_prepare import (EVAL_CONFIG, data_identity, eval_set_dir, eval_set_files, load_eval_config, prepare,
    preparation_dir, select_eval_split, verify_preparation, write_eval_set_files)
from singlish.data.replay_prepare import load_config, valid_id
from singlish.serve.replay_run import Lease, fetch, init_run, release_lease, run_status, supervise

CONFIG_PATH = Path(os.environ.get("INKLING_VLLM_CONFIG", ROOT / "configs/serve/vllm_eval.yaml"))
CONFIG = load_config(CONFIG_PATH)
EVAL_CONFIG_PATH = Path(os.environ.get("INKLING_EVAL_CONFIG", ROOT / EVAL_CONFIG))
EVAL = load_eval_config(EVAL_CONFIG_PATH)
# Uploading and reading the shared eval set is serialized across preparations.
PREPARATION_LEASE = f"eval-set-{EVAL['release']}"
ARTIFACT_NAME = os.environ.get("INKLING_ARTIFACT_VOLUME", "inkling-replay-artifacts")
MODEL_NAME = os.environ.get("INKLING_MODEL_VOLUME", "inkling-replay-models")
CACHE_NAME = os.environ.get("INKLING_CACHE_VOLUME", "inkling-replay-vllm-cache")
HF_SECRET = os.environ.get("INKLING_HF_SECRET", "huggingface")
DATA = Path("/artifacts")

app = modal.App("inkling-external-eval")
artifacts = modal.Volume.from_name(ARTIFACT_NAME, create_if_missing=True, version=2)
models = modal.Volume.from_name(MODEL_NAME, create_if_missing=True, version=2)
cache = modal.Volume.from_name(CACHE_NAME, create_if_missing=True, version=2)
leases = modal.Dict.from_name("inkling-eval-leases", create_if_missing=True)
volumes = {"/artifacts": artifacts, "/models": models, "/compile-cache": cache}
if CONFIG["model"]["source"] == "volume":
    volumes["/checkpoints"] = modal.Volume.from_name(CONFIG["model"]["volume_name"])


def add_project(image):
    # Explicit allowlist: never upload .env, .git, local weights, caches or data.
    image = image.add_local_dir(ROOT / "src", "/app/src", copy=True)
    image = image.add_local_dir(ROOT / "configs", "/app/configs", copy=True)
    image = image.add_local_dir(ROOT / "infra", "/app/infra", copy=True)
    image = image.add_local_dir(ROOT / "prompts/eval", "/app/prompts/eval", copy=True)
    for name in ("pyproject.toml", "uv.lock", "README.md"):
        image = image.add_local_file(ROOT / name, f"/app/{name}", copy=True)
    image = image.add_local_file(EVAL_CONFIG_PATH, "/app/selected_eval_config.yaml", copy=True)
    image = image.add_local_file(CONFIG_PATH, "/app/selected_vllm_config.yaml", copy=True)
    return image.workdir("/app").env({"INKLING_VLLM_CONFIG": "/app/selected_vllm_config.yaml", "PYTHONPATH": "/app/src",
        "INKLING_EVAL_CONFIG": "/app/selected_eval_config.yaml", "HF_HOME": "/models/huggingface", "INKLING_ARTIFACT_VOLUME": ARTIFACT_NAME})


cpu_image = add_project(modal.Image.debian_slim(python_version="3.12").pip_install("uv==0.9.13"))
cpu_image = cpu_image.run_commands(
    "uv export --locked --no-dev --group pipeline --no-emit-project --format requirements-txt > /tmp/pipeline.txt",
    "uv pip install --system -r /tmp/pipeline.txt")
gpu_image = add_project(modal.Image.from_registry(CONFIG["image"]).entrypoint([])
    .uv_pip_install("modal==1.6.3", "pyyaml>=6,<7", "requests>=2.32,<3", "jinja2>=3.1,<4"))


def lease(key):
    return Lease(leases, key)


def run_path(run_id):
    return DATA / "evals" / valid_id(run_id)


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=1800, volumes={"/artifacts": artifacts})
def upload_eval_set(files: dict[str, bytes], eval_split: str | None = None):
    """Write the local source-of-truth eval set; identical files are kept, differing ones fail."""
    with lease(PREPARATION_LEASE):
        selected = select_eval_split(EVAL, eval_split)
        if json.loads(files["manifest.json"])["identity"] != data_identity(selected, Path("/app")):
            raise ValueError("Uploaded split identity differs from selected config.")
        manifest = write_eval_set_files(files, eval_set_dir(selected, DATA))
        artifacts.commit()
        return manifest["counts"]


# The HF secret is only for the checkpoint download; datasets are never pulled on Modal.
@app.function(image=cpu_image, cpu=4, memory=16384, timeout=7200, volumes=volumes,
              secrets=[modal.Secret.from_name(HF_SECRET)])
def prepare_cpu(preparation_id: str, config: dict, profile: str, eval_split: str | None = None):
    with lease(PREPARATION_LEASE):
        path = prepare(DATA, preparation_id, config, eval_config=select_eval_split(EVAL, eval_split), profile=profile, root=Path("/app"),
            cache="/models/huggingface", commit=artifacts.commit, allow_build=False)
        models.commit()
        artifacts.commit()
        return path


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=3600, volumes=volumes)
def preflight_gpu(preparation_id: str, run_id: str, config: dict, eval_split: str | None = None):
    """Fail, or report a sealed run, before requesting any GPU."""
    manifest = verify_preparation(preparation_dir(DATA, preparation_id), DATA, Path("/app"), check_model=True)
    if manifest["identity"]["eval"] != select_eval_split(EVAL, eval_split):
        raise ValueError("Eval split/config differs from preparation; prepare a fresh ID.")
    if manifest["identity"]["vllm"] != config:
        raise ValueError("vLLM config differs from preparation; prepare a fresh ID.")
    run_dir = run_path(run_id)
    status = run_status(run_dir) if (run_dir / "manifest.json").exists() else "incomplete"
    report = json.loads((run_dir / "report.json").read_text()) if status == "complete" else None
    return {"planned": manifest["planned"], "per_dataset": manifest["per_dataset"], "status": status, "report": report}


EXECUTION, RUNTIME = CONFIG["execution"], CONFIG["runtime"]


@app.function(image=gpu_image, gpu=f"{EXECUTION['gpu_type']}:{EXECUTION['num_workers']}",
              cpu=EXECUTION["cpu"], memory=EXECUTION["memory_mib"], timeout=RUNTIME["job_timeout_seconds"],
              startup_timeout=RUNTIME["container_startup_timeout_seconds"], volumes=volumes)
def generate_gpu(preparation_id: str, run_id: str, config: dict):
    with lease(f"eval-generation:{valid_id(run_id)}") as held:
        artifacts.reload()
        models.reload()
        preparation = preparation_dir(DATA, preparation_id)
        manifest = verify_preparation(preparation, DATA, Path("/app"))
        if manifest["identity"]["vllm"] != config or config != CONFIG:
            raise ValueError("Generation config differs from preparation or allocated resources.")
        run_dir = run_path(run_id)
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


@app.local_entrypoint()
def main(stage: str = "check", preparation_id: str = "", run_id: str = "", job_profile: str = "main",
         output: str = "", lease_key: str = "", force: bool = False, eval_split: str = ""):
    """Stages: check, upload, prepare, generate, all, fetch, release-lease.

    prepare/all first upload data/benchmarks/external_eval (verified locally; idempotent).

    Resume by repeating generate with the same preparation/run/config.
    --job-profile spike generates a few jobs per dataset; the eval set is still built in full.
    A finished (sealed) run is reported, never regenerated.
    """
    config = deepcopy(CONFIG)
    selected = select_eval_split(EVAL, eval_split or None)
    local_eval_set = eval_set_dir(selected, ROOT / "data")
    if stage == "check":
        print(json.dumps({"config": str(CONFIG_PATH), "model": config["model"]["name_or_path"],
            "gpu": f"{config['execution']['gpu_type']}:{config['execution']['num_workers']}", "image": config["image"],
            "eval_release": EVAL["release"], "eval_split": selected.get("eval_split"), "local_eval_set": str(local_eval_set),
            "local_eval_set_published": (local_eval_set / "manifest.json").exists(),
            "note": "Configuration only; no inference or source access."}, indent=2))
        return
    if job_profile not in {"main", "spike"}:
        raise ValueError("--job-profile must be main or spike.")
    def upload():
        files = eval_set_files(local_eval_set, data_identity(selected, ROOT))
        print(json.dumps({"uploaded_eval_set": str(local_eval_set), "counts": upload_eval_set.remote(files, selected.get("eval_split"))}, indent=2))

    if stage == "upload":
        upload()
    elif stage in {"prepare", "generate", "all"}:
        valid_id(preparation_id)
        if stage in {"prepare", "all"}:
            upload()
            prepare_cpu.remote(preparation_id, config, job_profile, selected.get("eval_split"))
        if stage in {"generate", "all"}:
            valid_id(run_id)
            status = preflight_gpu.remote(preparation_id, run_id, config, selected.get("eval_split"))
            if status["status"] == "complete":
                print(json.dumps({"status": "complete", "note": "Run already published; no GPU allocated.", "report": status["report"]}, indent=2))
                return
            print(generate_gpu.remote(preparation_id, run_id, config))
    elif stage == "fetch":
        valid_id(run_id)
        if not output:
            raise ValueError("Supply a new --output directory for downloaded artifacts.")
        prefix = f"evals/{run_id}"
        paths = [entry.path for entry in artifacts.iterdir(prefix, recursive=True) if entry.type == modal.volume.FileEntryType.FILE]
        fetch(paths, artifacts.read_file, prefix, output)
    elif stage == "release-lease":
        if not lease_key:
            raise ValueError("Supply --lease-key (for example eval-generation:<run-id> or " + PREPARATION_LEASE + ").")
        print(json.dumps({"released": release_lease(leases, lease_key, force=force)}, indent=2, default=str))
    else:
        raise ValueError("Unknown stage; choose check, upload, prepare, generate, all, fetch or release-lease.")
