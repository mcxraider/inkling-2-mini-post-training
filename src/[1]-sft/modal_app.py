import os
from pathlib import Path
import re
import sys

import modal

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))
from sft import (ROOT, code_identity, export_to_hub, finalize, load_config, load_saved_adapter, prune_checkpoints,
                 read_json, run_training, training_identity, trial_directory, validate_trial, worker_count, write_json)
from tracking import record_hub


CONFIG = load_config()
LIMIT = worker_count()
app = modal.App(CONFIG["app_name"])
inputs = modal.Volume.from_name(CONFIG["input_volume"], create_if_missing=True, version=2)
outputs = modal.Volume.from_name(CONFIG["output_volume"], create_if_missing=True, version=2)


def with_source(image):
    for name in ("sft.py", "train.py", "modal_app.py", "tracking.py", "requirements-gpu.txt"):
        image = image.add_local_file(FOLDER / name, f"/app/src/[1]-sft/{name}", copy=True)
    image = image.add_local_dir(ROOT / "src/singlish", "/app/src/singlish", copy=True,
                                ignore=["**/__pycache__/**", "**/*.pyc"])
    config_path = Path(os.environ.get("INKLING_SFT_CONFIG", ROOT / "configs/train/sft_modal.yaml"))
    return image.add_local_file(config_path, "/app/configs/train/sft_modal.yaml", copy=True).env({
        "PYTHONPATH": "/app/src:/app/src/[1]-sft", "HF_HOME": "/tmp/huggingface",
        "SFT_MAX_CONTAINERS": str(LIMIT), "SFT_TRACKING_ENABLED": str(int(CONFIG["tracking"]["enabled"])),
        "SFT_HUB_ENABLED": str(int(CONFIG["hub"]["enabled"]))})


cpu_image = with_source(modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "huggingface-hub==1.32.0", "pyyaml==6.0.3", "jinja2==3.1.6", "requests==2.32.5"))
gpu_image = with_source(modal.Image.from_registry(
    "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12").apt_install("git", "build-essential")
    .uv_pip_install(requirements=[str(FOLDER / "requirements-gpu.txt")]))
training_secrets = [modal.Secret.from_name(CONFIG["tracking"]["secret"])] if CONFIG["tracking"]["enabled"] else []


@app.function(
    image=cpu_image,
)
def describe():
    return {"identity": training_identity(CONFIG), "code": code_identity(), "max_containers": LIMIT,
            "tracking": CONFIG["tracking"]["enabled"], "hub": CONFIG["hub"]["enabled"],
            "input_volume": CONFIG["input_volume"], "output_volume": CONFIG["output_volume"]}


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=7200,
    max_containers=1,
    volumes={"/inputs": inputs},
)
def prepare_model():
    from huggingface_hub import snapshot_download

    for spec, destination in ((CONFIG["model"], "models"), (CONFIG["tokenizer"], "tokenizer")):
        path = Path("/inputs") / destination / spec["revision"]
        snapshot_download(repo_id=spec["id"], revision=spec["revision"], local_dir=str(path),
                          allow_patterns=None if destination == "models" else
                          ["*token*", "*vocab*", "*merges*", "*.jinja", "config.json"])
    write_json("/inputs/model-ready.json", {"model": CONFIG["model"], "tokenizer": CONFIG["tokenizer"]})
    inputs.commit()


def validate_request(request):
    if request["identity"] != training_identity(CONFIG):
        raise ValueError("Worker code/configuration differs from the submitted trial.")
    if bool(request.get("mlflow_run_id")) != CONFIG["tracking"]["enabled"]:
        raise ValueError("Worker and controller tracking modes differ.")
    if not re.fullmatch(r"[0-9a-f]{64}", request["data_id"]):
        raise ValueError("Invalid prepared dataset identity.")
    validate_trial(CONFIG, request)
    if "max_steps" in request and (request["max_steps"] != 50 or not request["study"].endswith("-pilot")):
        raise ValueError("Only isolated pilot trials may override the training budget.")


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=14400,
    max_containers=LIMIT,
    single_use_containers=True,
    retries=0,
    secrets=training_secrets,
    volumes={"/inputs": inputs.with_mount_options(read_only=True), "/runs": outputs},
)
def train_trial(request):
    validate_request(request)
    ready = read_json("/inputs/model-ready.json")
    if ready != {"model": CONFIG["model"], "tokenizer": CONFIG["tokenizer"]}:
        raise ValueError("Pinned model cache is missing or differs; run prepare first.")
    try:
        return run_training(CONFIG, request, "/inputs", "/runs", outputs.commit)
    except Exception as exc:
        folder = trial_directory("/runs", request)
        if not (folder / "failure.json").exists():
            write_json(folder / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
            outputs.commit()
        raise


@app.function(
    image=cpu_image,
    volumes={"/runs": outputs},
    timeout=3600,
    max_containers=1,
)
def finalize_study(results):
    outputs.reload()
    selection = finalize("/runs", results)
    outputs.commit()
    prune_checkpoints("/runs", selection)
    outputs.commit()
    return selection


if CONFIG["hub"]["enabled"]:
    hub_secrets = [modal.Secret.from_name(CONFIG["hub"]["secret"])]

    @app.function(
        image=cpu_image,
        timeout=7200,
        secrets=hub_secrets,
        volumes={"/runs": outputs},
        max_containers=1,
    )
    def export_adapters(result, repo_id):
        outputs.reload()
        published = export_to_hub(CONFIG, result, "/runs", repo_id, "adapters")
        record_hub(trial_directory("/runs", result), "adapters", published)
        write_json(trial_directory("/runs", result) / "hub-adapters.json", published)
        outputs.commit()
        return published

    @app.function(
        image=gpu_image,
        gpu="H100",
        cpu=8,
        memory=65536,
        ephemeral_disk=163840,
        timeout=14400,
        max_containers=1,
        single_use_containers=True,
        secrets=hub_secrets,
        volumes={"/inputs": inputs.with_mount_options(read_only=True), "/runs": outputs},
    )
    def export_merged(result, repo_id):
        outputs.reload()
        if not os.environ.get("HF_TOKEN"):
            raise ValueError("Merged export requires HF_TOKEN before loading the base model.")
        model, tokenizer = load_saved_adapter(CONFIG, Path("/runs") / result["adapter_path"], "/inputs")
        published = export_to_hub(CONFIG, result, "/runs", repo_id, "merged", model, tokenizer)
        record_hub(trial_directory("/runs", result), "merged", published)
        write_json(trial_directory("/runs", result) / "hub-merged.json", published)
        outputs.commit()
        return published
