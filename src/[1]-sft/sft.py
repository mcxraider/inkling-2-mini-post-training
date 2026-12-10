from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/train/sft_modal.yaml"
SEARCH_KEYS = ("learning_rate", "rank", "alpha_multiplier", "target_modules", "effective_batch_size", "epochs")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def checksum(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def valid_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ValueError("Use a study name containing only letters, digits, underscores and hyphens.")
    return value


def worker_count():
    count = int(os.environ.get("SFT_MAX_CONTAINERS", "1"))
    if not 1 <= count <= 4:
        raise ValueError("SFT_MAX_CONTAINERS must be between 1 and 4.")
    return count


def load_config(path=None):
    config = yaml.safe_load(Path(path or os.environ.get("INKLING_SFT_CONFIG", DEFAULT_CONFIG)).read_text())
    for key, env in (("tracking", "SFT_TRACKING_ENABLED"), ("hub", "SFT_HUB_ENABLED")):
        if env in os.environ:
            if os.environ[env] not in {"0", "1"}:
                raise ValueError(f"{env} must be 0 or 1.")
            config[key]["enabled"] = os.environ[env] == "1"
    if config["model"]["id"] != "unsloth/Inkling-2-Mini":
        raise ValueError("This workflow targets unsloth/Inkling-2-Mini.")
    for spec in (config["model"], config["tokenizer"]):
        if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
            raise ValueError("Model and tokenizer revisions must be full commit hashes.")
    if config["reasoning_effort"] != "low" or config["max_length"] < 1:
        raise ValueError("Use low reasoning effort and a positive maximum length.")
    train, search = config["training"], config["search"]
    if train["batch_size"] != 1 or {"epochs", "gradient_accumulation_steps"} & train.keys():
        raise ValueError("Use microbatch 1; epochs and accumulation must come from the trial search.")
    if set(search) != set(SEARCH_KEYS):
        raise ValueError("Configure all six categorical search dimensions.")
    for key, choices in search.items():
        if not isinstance(choices, list) or not choices or len(set(choices)) != len(choices):
            raise ValueError(f"Search choices must be nonempty and unique: {key}")
        if key == "target_modules":
            valid = all(v in {"attention", "attention_mlp"} for v in choices)
        elif key == "learning_rate":
            valid = all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in choices)
        else:
            valid = all(type(v) is int and v > 0 for v in choices)
        if not valid:
            raise ValueError(f"Invalid categorical choices: {key}")
    if type(config["trials"]) is not int or config["trials"] < 1 or train["eval_steps"] < 1:
        raise ValueError("Trial budget and evaluation interval must be positive.")
    if config["mode"] not in {"single", "hpo"}:
        raise ValueError("Mode must be single or hpo.")
    if config["mode"] == "single" and (config["trials"] != 1 or search["epochs"] != [3]
                                          or any(len(v) != 1 for v in search.values())):
        raise ValueError("Single mode requires one configuration, one trial, and three epochs.")
    loader = config["loader"]
    if type(loader["num_workers"]) is not int or loader["num_workers"] < 0:
        raise ValueError("DataLoader worker count must be a nonnegative integer.")
    if type(loader["prefetch_factor"]) is not int or loader["prefetch_factor"] < 1:
        raise ValueError("DataLoader prefetch factor must be positive.")
    if any(type(loader[k]) is not bool for k in ("pin_memory", "persistent_workers")):
        raise ValueError("DataLoader pin_memory and persistent_workers must be boolean.")
    valid_name(config["study_name"])
    worker_count()
    return config


def code_identity():
    folder = Path(__file__).parent
    files = {name: checksum(folder / name) for name in
             ("sft.py", "train.py", "modal_app.py", "tracking.py", "requirements-gpu.txt")}
    for name in ("data/schema.py", "data/tokenization.py", "train/sft.py"):
        files["singlish/" + name] = checksum(ROOT / "src/singlish" / name)
    return digest(files)


def training_identity(config):
    return digest({"code": code_identity(), **{key: config[key] for key in
                   ("model", "tokenizer", "max_length", "reasoning_effort", "seed", "training", "search", "loader", "mode")}})


def trial_budget(config, override=None):
    budget = config["trials"] if override is None else override
    if type(budget) is not int or budget < 1 or (config["mode"] == "single" and budget != 1):
        raise ValueError("Single mode requires exactly one trial; HPO requires a positive trial budget.")
    return budget


def resolve_trial(config, choices):
    values = {key: choices[key] for key in SEARCH_KEYS}
    for key, value in values.items():
        if value not in config["search"][key] or type(value) is not type(config["search"][key][0]):
            raise ValueError(f"Trial value is outside the configured search: {key}")
    return {**values, "alpha": values["rank"] * values["alpha_multiplier"],
            "gradient_accumulation_steps": values["effective_batch_size"] // config["training"]["batch_size"]}


def validate_trial(config, request):
    resolved = resolve_trial(config, request)
    if any(request.get(key) != value for key, value in resolved.items()):
        raise ValueError("Trial derived alpha or accumulation is inconsistent with its sampled values.")
    return resolved


def loader_arguments(config):
    loader = config["loader"]
    args = {"dataloader_num_workers": loader["num_workers"], "dataloader_pin_memory": loader["pin_memory"],
            "dataloader_persistent_workers": loader["persistent_workers"] and loader["num_workers"] > 0,
            "dataloader_drop_last": False}
    if loader["num_workers"]:
        args["dataloader_prefetch_factor"] = loader["prefetch_factor"]
    return args


@contextmanager
def controller_lock(path):
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another controller already owns this study.") from exc
        yield


def source_identity(config):
    spec = config["data"]
    manifest = read_json(ROOT / spec["manifest"])
    if manifest.get("status") != "complete":
        raise ValueError("SFT release has no completion manifest.")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or checksum((ROOT / spec["manifest"]).parent / name) != expected:
            raise ValueError(f"Published audit checksum mismatch: {name}")
    if manifest["tokenizer"]["revision"] != config["tokenizer"]["revision"]:
        raise ValueError("Release tokenizer revision differs from training configuration.")
    if manifest["config"]["reasoning_effort"] != config["reasoning_effort"]:
        raise ValueError("Release reasoning effort differs from training configuration.")
    hashes = {}
    for split in ("train", "test"):
        path = ROOT / spec[split]
        hashes[split] = checksum(path)
        if manifest["split_files"].get(spec[split]) != hashes[split]:
            raise ValueError(f"Published {split} checksum mismatch.")
    return {"splits": hashes, "manifest": checksum(ROOT / spec["manifest"]),
            "template": manifest["tokenizer"]["chat_template_sha256"], "counts": manifest["counts"]}


def preparation_id(config, source):
    return digest({"source": source, "tokenizer": config["tokenizer"], "max_length": config["max_length"],
                   "effort": config["reasoning_effort"], "code": code_identity()})


def verify_prepared(folder, expected=None):
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    if expected and manifest["identity"] != expected:
        raise ValueError("Prepared dataset identity mismatch.")
    for name, expected_hash in manifest["files"].items():
        if name not in {"train.jsonl", "test.jsonl"} or checksum(folder / name) != expected_hash:
            raise ValueError(f"Prepared dataset checksum mismatch: {name}")
    if set(manifest["files"]) != {"train.jsonl", "test.jsonl"}:
        raise ValueError("Prepared dataset is incomplete.")
    return manifest


def encode_row(tokenizer, row, limit):
    from singlish.data.schema import validate_sft_example
    from singlish.train.sft import assistant_only_labels

    validate_sft_example({"id": "sft", **row})
    kwargs = {"reasoning_effort": "low", "add_generation_prompt": False}
    rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, **kwargs)
    encoded = tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=True,
                                            return_assistant_tokens_mask=True, **kwargs)
    ids = list(encoded["input_ids"])
    if ids != list(tokenizer(rendered, add_special_tokens=False)["input_ids"]):
        raise ValueError("Native rendering and tokenization differ.")
    if len(ids) > limit:
        raise ValueError(f"Sequence length {len(ids)} exceeds {limit}; no truncation performed.")
    mask = encoded.get("assistant_masks", encoded.get("assistant_tokens_mask"))
    if mask is None:
        raise ValueError("Native tokenizer did not provide assistant masks.")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": assistant_only_labels(ids, mask)}


def prepare_data(config, tokenizer=None):
    from singlish.data.tokenization import NativeTokenizer

    source = source_identity(config)
    identity = preparation_id(config, source)
    destination = ROOT / config["output_root"] / "prepared" / identity
    if destination.exists():
        return destination, verify_prepared(destination, identity)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"]["id"],
                                                  revision=config["tokenizer"]["revision"], local_files_only=True)
    if sha256(str(tokenizer.chat_template).encode()).hexdigest() != source["template"]:
        raise ValueError("Native template differs from the published dataset template.")
    native = NativeTokenizer({"model": config["tokenizer"]["id"],
                              "revision": config["tokenizer"]["revision"], "max_length": config["max_length"]}, tokenizer)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        stats = {}
        for split in ("train", "test"):
            count = tokens = maximum = 0
            with (ROOT / config["data"][split]).open() as source_file, (staged / f"{split}.jsonl").open("w") as out:
                for line in source_file:
                    row = json.loads(line)
                    native({"id": f"{split}-{count}", **row})
                    encoded = encode_row(tokenizer, row, config["max_length"])
                    out.write(json.dumps(encoded) + "\n")
                    count += 1
                    tokens += len(encoded["input_ids"])
                    maximum = max(maximum, len(encoded["input_ids"]))
            if count != source["counts"][split] or not count:
                raise ValueError(f"Published {split} count mismatch or empty dataset.")
            stats[split] = {"rows": count, "tokens": tokens, "maximum": maximum}
        if source_identity(config) != source:
            raise ValueError("Dataset changed during preparation.")
        manifest = {"identity": identity, "source": source, "stats": stats,
                    "evaluation_role": "tuning", "tokenizer": config["tokenizer"],
                    "files": {p.name: checksum(p) for p in staged.iterdir()}}
        write_json(staged / "manifest.json", manifest)
        staged.rename(destination)
    return destination, manifest


def padded_batch(rows, pad_id):
    maximum = max(len(r["input_ids"]) for r in rows)
    return {key: [list(r[key]) + [pad] * (maximum - len(r[key])) for r in rows]
            for key, pad in (("input_ids", pad_id), ("attention_mask", 0), ("labels", -100))}


def collate_batch(rows, pad_id):
    import torch

    return {key: torch.tensor(value, dtype=torch.long) for key, value in padded_batch(rows, pad_id).items()}


def trial_directory(root, request):
    number = request["trial"]
    if type(number) is not int or number < 0:
        raise ValueError("Invalid trial number.")
    return Path(root) / valid_name(request["study"]) / f"trial-{number}"


def verify_result(request, result):
    for key in ("study", "trial", "identity", "data_id", "mlflow_run_id"):
        if result.get(key) != request.get(key):
            raise ValueError(f"Trial result identity mismatch: {key}")
    if not isinstance(result.get("eval_loss"), (int, float)) or not math.isfinite(result["eval_loss"]):
        raise ValueError("Trial did not return a finite evaluation loss.")
    expected = f"{request['study']}/trial-{request['trial']}/adapter"
    if result.get("adapter_path") != expected or not result.get("adapter_files"):
        raise ValueError("Trial result has no matching adapter artifacts.")
    return result


def verify_adapter(folder, files):
    folder = Path(folder)
    if "adapter_config.json" not in files or not any(n.endswith(".safetensors") for n in files):
        raise ValueError("Adapter export is incomplete.")
    for name, expected in files.items():
        if Path(name).name != name or checksum(folder / name) != expected:
            raise ValueError(f"Adapter checksum mismatch: {name}")


def finalize(root, results):
    ranked = sorted(results, key=lambda r: (r["eval_loss"], r["trial"]))
    if not ranked:
        raise ValueError("No successful trials to retain.")
    study = valid_name(ranked[0]["study"])
    if any(r["study"] != study for r in ranked):
        raise ValueError("Cannot finalize results from different studies.")
    for result in ranked[:2]:
        verify_adapter(Path(root) / result["adapter_path"], result["adapter_files"])
    selection = {"study": study, "evaluation_role": "tuning", "selected": ranked[:2]}
    write_json(Path(root) / study / "selection.json", selection)
    return selection


def prune_checkpoints(root, selection):
    retained = {r["trial"] for r in selection["selected"]}
    for folder in (Path(root) / valid_name(selection["study"])).glob("trial-*"):
        if not re.fullmatch(r"trial-[0-9]+", folder.name):
            continue
        if (folder / "checkpoints").exists():
            shutil.rmtree(folder / "checkpoints")
        if int(folder.name.split("-")[-1]) not in retained:
            if (folder / "adapter").exists():
                shutil.rmtree(folder / "adapter")
        if (folder / "artifact_locations.json").exists():
            locations = read_json(folder / "artifact_locations.json")
            locations["checkpoints"]["state"] = "removed"
            locations["adapter"]["state"] = "retained" if int(folder.name.split("-")[-1]) in retained else "removed"
            write_json(folder / "artifact_locations.json", locations)


def tracking_client(config):
    if not config["tracking"]["enabled"]:
        return None
    if not os.environ.get("MLFLOW_TRACKING_URI") or not os.environ.get("MLFLOW_TRACKING_TOKEN"):
        raise ValueError("Tracking enabled: set MLFLOW_TRACKING_URI and MLFLOW_TRACKING_TOKEN.")
    if os.environ.get("MLFLOW_TRACKING_USERNAME") or os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        raise ValueError("Use bearer authentication without MLflow username/password.")
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])


def load_saved_adapter(config, adapter, inputs):
    from unsloth import FastModel

    with tempfile.TemporaryDirectory() as temporary:
        staged = Path(temporary) / "adapter"
        shutil.copytree(adapter, staged)
        spec = read_json(staged / "adapter_config.json")
        spec.update(base_model_name_or_path=str(Path(inputs) / "models" / config["model"]["revision"]), revision=None)
        write_json(staged / "adapter_config.json", spec)
        return FastModel.from_pretrained(model_name=str(staged), max_seq_length=config["max_length"],
            load_in_4bit=config["model"]["load_in_4bit"], full_finetuning=False, local_files_only=True)


def run_training(config, request, inputs, outputs, commit):
    resolved = validate_trial(config, request)
    from unsloth import FastModel
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from tracking import artifact_locations, replay_metrics, trial_parameters

    folder = trial_directory(outputs, request)
    result_path = folder / "result.json"
    if result_path.exists():
        result = verify_result(request, read_json(result_path))
        verify_adapter(folder / "adapter", result["adapter_files"])
        return result
    if folder.exists():
        raise RuntimeError("Trial directory already exists without a result; use a new trial, never overwrite it.")
    prepared = Path(inputs) / "datasets" / request["data_id"]
    manifest = verify_prepared(prepared, request["data_id"])
    folder.mkdir(parents=True)
    write_json(folder / "request.json", request)
    write_json(folder / "resolved_config.json", {"config": config, "trial": resolved, "parameters": trial_parameters(config, request),
                                                "data_stats": manifest["stats"], "evaluation_role": "tuning"})
    write_json(folder / "artifact_locations.json", artifact_locations(config, request))
    client = tracking_client(config)
    events = []
    loaded_at = time.monotonic()
    model_path = str(Path(inputs) / "models" / config["model"]["revision"])
    model, model_tokenizer = FastModel.from_pretrained(
        model_name=model_path, max_seq_length=config["max_length"],
        load_in_4bit=config["model"]["load_in_4bit"], full_finetuning=False,
        local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(Path(inputs) / "tokenizer" / config["tokenizer"]["revision"]),
                                               local_files_only=True)
    if tokenizer.get_vocab() != model_tokenizer.get_vocab():
        raise ValueError("Unsloth and release tokenizer vocabularies differ.")
    if tokenizer.special_tokens_map != model_tokenizer.special_tokens_map:
        raise ValueError("Unsloth and release special tokens differ.")
    probe = [{"role": "user", "content": "Hello"},
             {"role": "assistant", "content": "Hello lah", "reasoning_content": "Reply naturally."}]
    kwargs = {"reasoning_effort": "low", "add_generation_prompt": False, "tokenize": False}
    if tokenizer.apply_chat_template(probe, **kwargs) != model_tokenizer.apply_chat_template(probe, **kwargs):
        raise ValueError("Unsloth rendering differs from the release tokenizer.")
    tokenizer.padding_side = "right"
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=resolved["target_modules"] == "attention_mlp", r=resolved["rank"],
        lora_alpha=resolved["alpha"], lora_dropout=config["training"]["lora_dropout"],
        bias="none", use_gradient_checkpointing="unsloth", random_state=config["seed"])
    dataset = load_dataset("json", data_files={s: str(prepared / f"{s}.jsonl") for s in ("train", "test")})
    if request.get("max_steps"):
        longest = sorted(range(len(dataset["train"])), key=lambda i: len(dataset["train"][i]["input_ids"]), reverse=True)[:32]
        shuffled = list(dataset["train"].shuffle(seed=config["seed"]).select(range(min(128, len(dataset["train"])))))
        from datasets import Dataset

        dataset["train"] = Dataset.from_list([dataset["train"][i] for i in longest] + shuffled)
    settings = config["training"]
    processed_tokens = 0
    evaluation_seconds = 0
    interval = {"time": None, "tokens": 0, "step": 0, "evaluation": 0}

    class Metrics(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            interval["time"] = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= state.max_steps:
                control.should_evaluate = True
                control.should_save = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            values = {k: float(v) for k, v in (logs or {}).items()
                      if isinstance(v, (int, float)) and math.isfinite(v)}
            if "loss" in values and interval["time"] is not None:
                elapsed = max(time.monotonic() - interval["time"] - evaluation_seconds + interval["evaluation"], 1e-9)
                values.update(train_tokens_per_second=(processed_tokens - interval["tokens"]) / elapsed,
                              optimizer_steps_per_second=(state.global_step - interval["step"]) / elapsed,
                              peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                              peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3)
                interval.update(time=time.monotonic(), tokens=processed_tokens, step=state.global_step,
                                evaluation=evaluation_seconds)
            events.append({"step": state.global_step, "timestamp": int(time.time() * 1000), "metrics": values})
            write_json(folder / "metrics.json", events)
            if client:
                try:
                    replay_metrics(client, request["mlflow_run_id"], folder)
                    (folder / "tracking_pending.json").unlink(missing_ok=True)
                except Exception:
                    write_json(folder / "tracking_pending.json", {"run_id": request["mlflow_run_id"]})

        def on_save(self, args, state, control, **kwargs):
            if (folder / "checkpoints").exists():
                locations = read_json(folder / "artifact_locations.json")
                locations["checkpoints"]["state"] = "present"
                write_json(folder / "artifact_locations.json", locations)
            commit()

    class Trainer(SFTTrainer):
        def evaluate(self, *args, **kwargs):
            nonlocal evaluation_seconds
            before = time.monotonic()
            try:
                return super().evaluate(*args, **kwargs)
            finally:
                evaluation_seconds += time.monotonic() - before

        def training_step(self, model, inputs, *args, **kwargs):
            nonlocal processed_tokens
            processed_tokens += int(inputs["attention_mask"].sum().item())
            return super().training_step(model, inputs, *args, **kwargs)

    collate = partial(collate_batch, pad_id=tokenizer.pad_token_id)

    args = SFTConfig(output_dir=str(folder / "checkpoints"), num_train_epochs=resolved["epochs"],
        max_steps=request.get("max_steps", -1), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=resolved["gradient_accumulation_steps"], learning_rate=resolved["learning_rate"],
        optim="adamw_8bit", weight_decay=settings["weight_decay"], lr_scheduler_type="cosine",
        warmup_ratio=settings["warmup_ratio"], logging_steps=settings["logging_steps"],
        eval_strategy="steps", eval_steps=settings["eval_steps"], save_strategy="steps",
        save_steps=settings["eval_steps"], save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, seed=config["seed"],
        data_seed=config["seed"], report_to=[], packing=False, padding_free=False,
        max_length=None, dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False, **loader_arguments(config))
    trainer = Trainer(model=model, args=args, processing_class=tokenizer, data_collator=collate,
                      train_dataset=dataset["train"], eval_dataset=dataset["test"], callbacks=[Metrics()])
    probe_batch = collate([dataset["train"][0]])
    if probe_batch["labels"][0].tolist() != dataset["train"][0]["labels"]:
        raise ValueError("Trainer collation changed the assistant-only labels.")
    if not config["model"]["load_in_4bit"] and next(model.parameters()).dtype != torch.bfloat16:
        raise ValueError("Pilot expected BF16 base weights on H100; inspect the Unsloth precision configuration.")
    versions = {name: importlib.metadata.version(name) for name in
                ("unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft", "datasets")}
    write_json(folder / "versions.json", versions)
    complete_config = read_json(folder / "resolved_config.json")
    complete_config.update(trainer=trainer.args.to_dict(), versions=versions,
                           training_rows_used=len(dataset["train"]), evaluation_rows_used=len(dataset["test"]))
    write_json(folder / "resolved_config.json", complete_config)
    load_seconds = time.monotonic() - loaded_at
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    trained = trainer.train()
    training_seconds = max(time.monotonic() - started - evaluation_seconds, 1e-9)
    last_step_eval_loss = next(event["metrics"]["eval_loss"] for event in reversed(events)
                               if "eval_loss" in event["metrics"])
    final_metrics = trainer.evaluate()
    best = trainer.state.best_metric
    if best is None or final_metrics["eval_loss"] < best:
        best = final_metrics["eval_loss"]
    adapter = folder / "adapter"
    model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    adapter_config = read_json(adapter / "adapter_config.json")
    adapter_config.update(base_model_name_or_path=config["model"]["id"], revision=config["model"]["revision"])
    write_json(adapter / "adapter_config.json", adapter_config)
    result = {**{k: request.get(k) for k in ("study", "trial", "identity", "data_id", "mlflow_run_id")},
              "eval_loss": best, "selected_eval_loss": final_metrics["eval_loss"],
              "last_step_eval_loss": last_step_eval_loss,
              "best_checkpoint": trainer.state.best_model_checkpoint, "train_loss": trained.training_loss,
              "best_step": (int(Path(trainer.state.best_model_checkpoint).name.split("-")[-1])
                            if trainer.state.best_model_checkpoint else trainer.state.global_step),
              "optimizer_steps": trainer.state.global_step, "parameters": resolved,
              "load_seconds": load_seconds, "elapsed_seconds": time.monotonic() - started,
              "training_seconds": training_seconds, "evaluation_seconds": evaluation_seconds,
              "tokens_per_second": processed_tokens / training_seconds,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "versions": versions,
              "evaluation_role": "tuning", "data_stats": manifest["stats"],
              "adapter_path": f"{request['study']}/trial-{request['trial']}/adapter",
              "adapter_files": {p.name: checksum(p) for p in adapter.iterdir() if p.is_file()}}
    verify_result(request, result)
    verify_adapter(adapter, result["adapter_files"])
    if request.get("max_steps"):
        import gc

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        reloaded, _ = load_saved_adapter(config, adapter, inputs)
        reloaded.eval()
        probe = collate([dataset["test"][0]])
        probe = {k: v.to("cuda") for k, v in probe.items()}
        with torch.no_grad():
            reload_loss = float(reloaded(**probe).loss.item())
        if not math.isfinite(reload_loss):
            raise ValueError("Reloaded adapter failed its finite-loss pilot check.")
        result["reload_loss"] = reload_loss
    write_json(folder / "artifact_locations.json", artifact_locations(config, request, result))
    commit()
    write_json(result_path, result)
    commit()
    return result


def export_to_hub(config, result, root, repo_id, format, model=None, tokenizer=None, api=None):
    if format not in {"adapters", "merged"} or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise ValueError("Choose adapters or merged and an owner/repository Hub destination.")
    if not os.environ.get("HF_TOKEN"):
        raise ValueError("Hub export requires HF_TOKEN in the configured Modal Secret.")
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from huggingface_hub.errors import EntryNotFoundError, RevisionNotFoundError

    api = api or HfApi(token=os.environ["HF_TOKEN"])
    api.whoami()
    adapter = Path(root) / result["adapter_path"]
    verify_adapter(adapter, result["adapter_files"])
    revision = f"{valid_name(result['study'])}-trial-{result['trial']}-{format}"
    provenance = {"identity": result["identity"], "trial": result["trial"], "format": format,
                  "base_model": config["model"], "adapter_files": result["adapter_files"],
                  "eval_loss": result["eval_loss"], "evaluation_role": "tuning"}
    api.create_repo(repo_id, private=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        existing = hf_hub_download(repo_id, "provenance.json", revision=revision, token=os.environ["HF_TOKEN"])
    except (EntryNotFoundError, RevisionNotFoundError):
        existing = None
    if existing:
        if read_json(existing) != provenance:
            raise ValueError("Conflicting Hub publication already exists.")
        return {"repo_id": repo_id, "revision": revision, "commit": api.model_info(repo_id, revision=revision).sha}
    with tempfile.TemporaryDirectory() as temporary:
        staged = Path(temporary)
        if format == "adapters":
            for name in result["adapter_files"]:
                shutil.copy2(adapter / name, staged / name)
        else:
            if model is None or tokenizer is None:
                raise ValueError("Merged export requires a loaded model and tokenizer.")
            model.save_pretrained_merged(str(staged), tokenizer, save_method="merged_16bit")
        write_json(staged / "provenance.json", provenance)
        (staged / "README.md").write_text(
            f"---\nbase_model: {config['model']['id']}\nlibrary_name: peft\n---\n\n"
            f"# {result['study']} trial {result['trial']}\n\n"
            f"Export: {format}. Base revision: `{config['model']['revision']}`.\n\n"
            "Selected using the SFT test split, including benchmark test examples; scores are tuning results.\n")
        api.create_branch(repo_id, branch=revision, exist_ok=True)
        head = api.model_info(repo_id, revision=revision).sha
        files = [p for p in staged.rglob("*") if p.is_file()]
        names = {str(p.relative_to(staged)) for p in files}
        removals = [CommitOperationDelete(path_in_repo=name) for name in api.list_repo_files(repo_id, revision=revision)
                    if name not in names and name != ".gitattributes"]
        commit = api.create_commit(repo_id, revision=revision, parent_commit=head,
            operations=removals + [CommitOperationAdd(path_in_repo=str(p.relative_to(staged)), path_or_fileobj=str(p)) for p in files],
            commit_message=f"Export {revision}")
    return {"repo_id": repo_id, "revision": revision, "commit": commit.oid}
