import math
from pathlib import Path
import time

from sft import SEARCH_KEYS, loader_arguments, read_json, write_json


def trial_parameters(config, request):
    return {**{key: request[key] for key in (*SEARCH_KEYS, "alpha", "gradient_accumulation_steps", "identity", "data_id", "trial")},
            **config["training"], **loader_arguments(config), "base_model": config["model"]["id"],
            "base_revision": config["model"]["revision"], "load_in_4bit": config["model"]["load_in_4bit"],
            "tokenizer": config["tokenizer"]["id"], "tokenizer_revision": config["tokenizer"]["revision"],
            "seed": config["seed"], "max_length": config["max_length"], "reasoning_effort": config["reasoning_effort"],
            "max_steps": request.get("max_steps", -1), "run_kind": "pilot" if request.get("max_steps") else "full"}


def create_tracking_run(client, config, request):
    if client is None:
        return
    import os
    from mlflow.entities import Param

    experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME") or config["tracking"]["experiment"]
    existing = client.get_experiment_by_name(experiment)
    experiment_id = existing.experiment_id if existing else client.create_experiment(experiment)
    run = client.create_run(experiment_id, tags={"mlflow.runName": f"{request['study']}-trial-{request['trial']}",
        "study": request["study"], "trial": str(request["trial"]), "evaluation_role": "tuning", "mode": config["mode"]})
    request["mlflow_run_id"] = run.info.run_id
    client.log_batch(run.info.run_id, params=[Param(k, str(v)) for k, v in trial_parameters(config, request).items()],
                     synchronous=True)


def artifact_locations(config, request, result=None):
    base = f"modal://{config['output_volume']}/{request['study']}/trial-{request['trial']}"
    return {"volume": config["output_volume"], "dataset": f"modal://{config['input_volume']}/datasets/{request['data_id']}",
            "adapter": {"location": base + "/adapter", "state": "present" if result else "pending",
                        "checksums": result["adapter_files"] if result else {}},
            "checkpoints": {"location": base + "/checkpoints", "state": "present" if result else "pending"},
            "result": base + "/result.json", "hub": {}}


def record_hub(folder, format, published):
    path = Path(folder) / "artifact_locations.json"
    locations = read_json(path)
    locations["hub"][format] = published
    write_json(path, locations)


def replay_metrics(client, run_id, folder):
    from mlflow.entities import Metric

    folder = Path(folder)
    events = read_json(folder / "metrics.json") if (folder / "metrics.json").exists() else []
    progress_path = folder / "tracking_progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {"run_id": run_id, "delivered": 0}
    if progress["run_id"] != run_id or not 0 <= progress["delivered"] <= len(events):
        raise ValueError("Metric replay progress does not match the run history.")
    for index in range(progress["delivered"], len(events)):
        event = events[index]
        client.log_batch(run_id, metrics=[Metric(k, v, event["timestamp"], event["step"])
                                         for k, v in event["metrics"].items()], synchronous=True)
        write_json(progress_path, {"run_id": run_id, "delivered": index + 1})


def finish_tracking(client, request, folder, result=None):
    if client is None:
        return True
    from mlflow.entities import Metric, Param

    folder = Path(folder)
    run_id = request["mlflow_run_id"]
    try:
        replay_metrics(client, run_id, folder)
        if (folder / "versions.json").exists():
            versions = read_json(folder / "versions.json")
            client.log_batch(run_id, params=[Param("version/" + k, str(v)) for k, v in versions.items()], synchronous=True)
        if result:
            client.log_batch(run_id, metrics=[Metric("summary/" + k, v, int(time.time() * 1000), result.get("best_step", 0))
                for k, v in result.items() if type(v) in (float, int) and math.isfinite(v) and k != "trial"], synchronous=True)
        if (folder / "artifact_locations.json").exists():
            locations = read_json(folder / "artifact_locations.json")
            for key in ("adapter", "checkpoints"):
                client.set_tag(run_id, key + "_location", locations[key]["location"])
                client.set_tag(run_id, key + "_state", locations[key]["state"])
            for format, published in locations["hub"].items():
                for key, value in published.items():
                    client.set_tag(run_id, f"hub_{format}_{key}", value)
        for name in ("request.json", "resolved_config.json", "artifact_locations.json", "result.json", "versions.json", "failure.json"):
            if (folder / name).exists():
                client.log_artifact(run_id, str(folder / name))
        client.set_terminated(run_id, status="FINISHED" if result else "FAILED")
        (folder / "tracking_pending.json").unlink(missing_ok=True)
        return True
    except Exception as exc:
        write_json(folder / "tracking_pending.json", {"run_id": run_id, "error_type": type(exc).__name__})
        return False
