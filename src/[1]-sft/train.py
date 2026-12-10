import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft import (ROOT, controller_lock, load_config, preparation_id, prepare_data,
                 read_json, resolve_trial, source_identity, tracking_client, training_identity, trial_budget, valid_name,
                 verify_result, worker_count, write_json)
from tracking import create_tracking_run, finish_tracking


def deployment(config):
    import modal

    function = lambda name: modal.Function.from_name(config["app_name"], name)
    info = function("describe").remote()
    if info["identity"] != training_identity(config) or info["tracking"] != config["tracking"]["enabled"]:
        raise ValueError("Deployed worker differs from local code/configuration; redeploy first.")
    if any(info[key] != config[key] for key in ("input_volume", "output_volume")):
        raise ValueError("Deployed Volume names differ from local configuration; redeploy first.")
    if worker_count() > info["max_containers"]:
        raise ValueError("Controller exceeds deployed container cap; redeploy with SFT_MAX_CONTAINERS.")
    return function, info


def upload_prepared(config, folder, manifest):
    import modal

    volume = modal.Volume.from_name(config["input_volume"])
    remote = f"/datasets/{manifest['identity']}"
    try:
        existing = json.loads(b"".join(volume.read_file(remote + "/manifest.json")))
    except FileNotFoundError:
        existing = None
    if existing is not None:
        if existing != manifest:
            raise ValueError("Conflicting remote prepared dataset.")
        for name, expected in manifest["files"].items():
            from hashlib import sha256

            h = sha256()
            for block in volume.read_file(f"{remote}/{name}"):
                h.update(block)
            if h.hexdigest() != expected:
                raise ValueError("Remote prepared dataset checksum mismatch.")
        return
    with volume.batch_upload() as batch:
        for name in manifest["files"]:
            batch.put_file(folder / name, f"{remote}/{name}")
    with volume.batch_upload() as batch:
        batch.put_file(folder / "manifest.json", remote + "/manifest.json")


def supervise(study, config, data_id, directory, train, restore, recover, finalize_remote,
              client=None, sleep=time.sleep, budget=None, terminal_errors=(), poll_errors=(TimeoutError,)):
    import optuna

    budget = budget or config["trials"]
    running = {}
    retrieval_errors = {}
    identity = training_identity(config)
    binding = {"identity": identity, "data_id": data_id, "tracking": config["tracking"]["enabled"]}
    if study.user_attrs.get("binding", binding) != binding:
        raise ValueError("Study inputs differ; choose a new study name.")
    study.set_user_attr("binding", binding)

    def accept(number, request, result):
        verify_result(request, result)
        write_json(directory / f"trial-{number}" / "result.json", result)
        study.tell(number, result["eval_loss"])

    def finish(number, request, result=None):
        if client:
            try:
                recover(request)
                finish_tracking(client, request, directory / f"trial-{number}", result)
            except Exception:
                write_json(directory / f"trial-{number}" / "tracking_pending.json", {"run_id": request["mlflow_run_id"]})

    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        folder = directory / f"trial-{trial.number}"
        request = read_json(folder / "request.json")
        if trial.user_attrs.get("modal_call_id"):
            running[trial.number] = (request, restore(trial.user_attrs["modal_call_id"]))
        else:
            recovered = recover(request)
            if recovered:
                if "failure" in recovered:
                    study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                else:
                    accept(trial.number, request, recovered)
            else:
                raise RuntimeError(f"Trial {trial.number} has no call ID: reconcile its Modal submission before resuming.")

    while running or len(study.trials) < budget:
        while len(running) < worker_count() and len(study.trials) < budget:
            trial = study.ask()
            sampled = {key: trial.suggest_categorical(key, choices) for key, choices in config["search"].items()}
            request = {"study": study.study_name, "trial": trial.number, "identity": identity, "data_id": data_id,
                       **resolve_trial(config, sampled), "mlflow_run_id": None}
            folder = directory / f"trial-{trial.number}"
            write_json(folder / "request.json", request)
            try:
                create_tracking_run(client, config, request)
            finally:
                write_json(folder / "request.json", request)
            try:
                call = train.spawn(request)
            except Exception as exc:
                raise RuntimeError(f"Ambiguous submission for trial {trial.number}; reconcile before resuming.") from exc
            trial.set_user_attr("modal_call_id", call.object_id)
            running[trial.number] = (request, call)
        for number, (request, call) in list(running.items()):
            try:
                result = call.get(timeout=0)
            except terminal_errors as exc:
                write_json(directory / f"trial-{number}" / "failure.json", {"type": type(exc).__name__})
                study.tell(number, state=optuna.trial.TrialState.FAIL)
                finish(number, request)
                del running[number]
                continue
            except poll_errors:
                continue
            except Exception:
                result = recover(request)
                if result is None:
                    retrieval_errors[number] = retrieval_errors.get(number, 0) + 1
                    if retrieval_errors[number] >= 3:
                        raise RuntimeError(f"Trial {number} result unavailable; preserve its call ID and retry resume.")
                    sleep(5 * 2 ** (retrieval_errors[number] - 1))
                    continue
                if "failure" in result:
                    study.tell(number, state=optuna.trial.TrialState.FAIL)
                    finish(number, request)
                    del running[number]
                    continue
            try:
                accept(number, request, result)
            except ValueError as exc:
                write_json(directory / f"trial-{number}" / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
                study.tell(number, state=optuna.trial.TrialState.FAIL)
                finish(number, request)
            else:
                finish(number, request, result)
            del running[number]
        if running and (len(running) >= worker_count() or len(study.trials) >= budget):
            sleep(5)
    results = [read_json(directory / f"trial-{t.number}" / "result.json")
               for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not results:
        raise RuntimeError("No trial succeeded; inspect the per-trial failure manifests.")
    selection = finalize_remote(results)
    write_json(directory / "selection.json", selection)
    return selection


def remote_recovery(config, directory):
    import modal

    volume = modal.Volume.from_name(config["output_volume"])

    def recover(request):
        remote = f"/{request['study']}/trial-{request['trial']}"
        folder = directory / f"trial-{request['trial']}"
        found = {}
        for name in ("result.json", "failure.json", "metrics.json", "versions.json", "resolved_config.json",
                     "artifact_locations.json", "tracking_progress.json"):
            try:
                payload = b"".join(volume.read_file(remote + "/" + name))
            except FileNotFoundError:
                continue
            value = json.loads(payload)
            if name == "tracking_progress.json" and (folder / name).exists():
                local = read_json(folder / name)
                if local["run_id"] == value["run_id"]:
                    value["delivered"] = max(value["delivered"], local["delivered"])
            write_json(folder / name, value)
            found[name] = value
        return found.get("result.json") or ({"failure": found["failure.json"]} if "failure.json" in found else None)

    return recover


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local Optuna controller for independent one-H100 SFT trials.")
    parser.add_argument("command", choices=["check", "prepare", "pilot", "hpo", "export"])
    parser.add_argument("--config")
    parser.add_argument("--study")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--repo-id")
    parser.add_argument("--format", choices=["adapters", "merged"], default="adapters")
    parser.add_argument("--trial", type=int)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    study_name = valid_name(args.study or config["study_name"])
    try:
        budget = trial_budget(config, args.trials)
    except ValueError as exc:
        parser.error(str(exc))
    source = source_identity(config)
    data_id = preparation_id(config, source)
    if args.command == "check":
        print(json.dumps({"identity": training_identity(config), "data_id": data_id, "source": source,
                          "study": study_name, "mode": config["mode"], "trial_budget": budget,
                          "workers": worker_count(), "tracking": config["tracking"]["enabled"]}, indent=2))
        return
    if args.command == "export" and not args.repo_id:
        parser.error("Export requires --repo-id")
    function, info = deployment(config)
    if args.command == "prepare":
        folder, manifest = prepare_data(config)
        upload_prepared(config, folder, manifest)
        function("prepare_model").remote()
        print(json.dumps(manifest, indent=2))
        return
    directory = ROOT / config["output_root"] / study_name
    with controller_lock(directory / "controller.lock"):
        if args.command == "export":
            if not args.repo_id or not info["hub"]:
                parser.error("Export requires --repo-id and deployment with SFT_HUB_ENABLED=1.")
            selection = read_json(directory / "selection.json")
            result = next((r for r in selection["selected"] if args.trial is None or r["trial"] == args.trial), None)
            if result is None:
                parser.error("--trial must identify one of the two retained adapters")
            if result["identity"] != training_identity(config) or result["data_id"] != data_id:
                raise ValueError("Selected model belongs to different code/configuration/data.")
            import optuna

            study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{directory / 'optuna.db'}")
            if any(t.state == optuna.trial.TrialState.RUNNING for t in study.trials):
                raise RuntimeError("Finish or reconcile running trials before exporting.")
            published = function("export_" + args.format).remote(result, args.repo_id)
            folder = directory / f"trial-{result['trial']}"
            write_json(folder / f"hub-{args.format}.json", published)
            if config["tracking"]["enabled"]:
                try:
                    remote_recovery(config, directory)(result)
                    finish_tracking(tracking_client(config), read_json(folder / "request.json"), folder, result)
                except Exception as exc:
                    write_json(folder / "tracking_pending.json", {"run_id": result.get("mlflow_run_id"),
                                                                  "error_type": type(exc).__name__})
            print(json.dumps(published, indent=2))
            return
        client = tracking_client(config)
        if args.command == "pilot":
            choices = {key: values[0] for key, values in config["search"].items()}
            choices.update(rank=max(config["search"]["rank"]),
                           alpha_multiplier=max(config["search"]["alpha_multiplier"]),
                           target_modules=("attention_mlp" if "attention_mlp" in config["search"]["target_modules"] else "attention"),
                           effective_batch_size=max(config["search"]["effective_batch_size"]))
            request = {"study": valid_name(study_name + "-pilot"), "trial": 0, "identity": training_identity(config),
                       "data_id": data_id, **resolve_trial(config, choices), "max_steps": 50, "mlflow_run_id": None}
            pilot_directory = directory / "pilot"
            write_json(pilot_directory / "trial-0/request.json", request)
            create_tracking_run(client, config, request)
            write_json(pilot_directory / "trial-0/request.json", request)
            result = function("train_trial").remote(request)
            verify_result(request, result)
            write_json(directory / "pilot.json", result)
            if client:
                recover = remote_recovery(config, pilot_directory)
                recover(request)
                finish_tracking(client, request, pilot_directory / "trial-0", result)
            print(json.dumps(result, indent=2))
            return
        import modal
        import optuna

        if not (directory / "config.json").exists():
            write_json(directory / "config.json", config)
        study = optuna.create_study(study_name=study_name, storage=f"sqlite:///{directory / 'optuna.db'}",
            load_if_exists=True, direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=config["seed"], n_startup_trials=8, constant_liar=True))
        recover = remote_recovery(config, directory)
        selection = supervise(study, config, data_id, directory, function("train_trial"),
            modal.FunctionCall.from_id, recover, function("finalize_study").remote, client,
            budget=budget, terminal_errors=(modal.exception.FunctionTimeoutError,
                modal.exception.ExecutionError, modal.exception.RemoteError),
            poll_errors=(modal.exception.TimeoutError,))
        if client:
            for trial in study.trials:
                request_path = directory / f"trial-{trial.number}" / "request.json"
                request = read_json(request_path) if request_path.exists() else None
                if request:
                    recover(request)
                    result_path = request_path.parent / "result.json"
                    finish_tracking(client, request, request_path.parent, read_json(result_path) if result_path.exists() else None)
        print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
