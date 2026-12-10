from functools import partial
import importlib.util
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOLDER))
import sft
import tracking

spec = importlib.util.spec_from_file_location("enhanced_sft_controller", FOLDER / "train.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


@pytest.fixture
def config(monkeypatch):
    for key in ("SFT_TRACKING_ENABLED", "SFT_HUB_ENABLED", "INKLING_SFT_CONFIG", "SFT_MAX_CONTAINERS"):
        monkeypatch.delenv(key, raising=False)
    return sft.load_config()


def hpo_config():
    return sft.load_config(sft.ROOT / "configs/train/sft_modal_hpo.yaml")


def resolved_request(config):
    return {"study": config["study_name"], "trial": 0, "identity": sft.training_identity(config),
            "data_id": "a" * 64, "mlflow_run_id": "run-1",
            **sft.resolve_trial(config, {key: values[0] for key, values in config["search"].items()})}


def test_single_profile_is_exactly_one_full_three_epoch_run(config):
    assert config["mode"] == "single" and sft.trial_budget(config) == 1
    req = resolved_request(config)
    assert {key: req[key] for key in sft.SEARCH_KEYS} == {
        "learning_rate": 1e-4, "rank": 16, "alpha_multiplier": 2,
        "target_modules": "attention_mlp", "effective_batch_size": 32, "epochs": 3}
    assert req["alpha"] == 32 and req["gradient_accumulation_steps"] == 32
    assert "max_steps" not in req
    with pytest.raises(ValueError, match="exactly one"):
        sft.trial_budget(config, 2)
    with pytest.raises(SystemExit):
        controller.main(["hpo", "--trials", "2"])


def test_hpo_profile_matches_all_requested_choices(config):
    hpo = hpo_config()
    assert hpo["search"] == {"learning_rate": [1e-5, 5e-5, 1e-4, 2e-4], "rank": [8, 16, 32, 64],
        "alpha_multiplier": [1, 2], "target_modules": ["attention", "attention_mlp"],
        "effective_batch_size": [16, 32], "epochs": [1, 2, 3]}
    assert hpo["study_name"] != config["study_name"]
    assert hpo["tracking"]["experiment"] != config["tracking"]["experiment"]
    combinations = list(itertools.product(*hpo["search"].values()))
    assert len(combinations) == 384 and hpo["trials"] == 16
    for combination in combinations:
        resolved = sft.resolve_trial(hpo, dict(zip(hpo["search"], combination)))
        assert resolved["alpha"] == resolved["rank"] * resolved["alpha_multiplier"]
        assert resolved["gradient_accumulation_steps"] == resolved["effective_batch_size"]


@pytest.mark.parametrize("key,value", [("alpha", 999), ("gradient_accumulation_steps", 1),
                                       ("target_modules", "mlp"), ("learning_rate", 0.0003)])
def test_worker_refuses_inconsistent_trial_before_model_loading(config, key, value):
    req = resolved_request(config)
    req[key] = value
    with pytest.raises(ValueError, match="inconsistent|outside"):
        sft.run_training(config, req, "unused", "unused", lambda: None)


def test_loader_settings_are_part_of_study_identity(config):
    before = sft.training_identity(config)
    config["loader"]["num_workers"] = 0
    assert sft.training_identity(config) != before
    args = sft.loader_arguments(config)
    assert args["dataloader_persistent_workers"] is False
    assert "dataloader_prefetch_factor" not in args
    assert args["dataloader_drop_last"] is False


@pytest.mark.parametrize("workers", [0, 2])
def test_cpu_loaders_preserve_masks_cover_rows_and_shuffle_reproducibly(config, workers):
    torch = pytest.importorskip("torch")
    config["loader"]["num_workers"] = workers
    config["loader"]["pin_memory"] = False
    args = {key.removeprefix("dataloader_"): value for key, value in sft.loader_arguments(config).items()}
    rows = [{"input_ids": [i + 1] * (i % 3 + 2), "attention_mask": [1] * (i % 3 + 2),
             "labels": [-100] + [i + 1] * (i % 3 + 1)} for i in range(7)]

    def collect(shuffle):
        loader = torch.utils.data.DataLoader(rows, batch_size=3, shuffle=shuffle,
            generator=torch.Generator().manual_seed(42), collate_fn=partial(sft.collate_batch, pad_id=0), **args)
        batches = list(loader)
        assert len(batches) == 3 and batches[-1]["input_ids"].shape[0] == 1
        order = []
        for batch in batches:
            order.extend(batch["input_ids"][:, 0].tolist())
            assert (batch["labels"][:, 0] == -100).all()
            assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
            assert (batch["input_ids"][batch["attention_mask"] == 0] == 0).all()
        return order

    assert collect(False) == list(range(1, 8))
    shuffled = collect(True)
    assert shuffled == collect(True)
    assert sorted(shuffled) == list(range(1, 8))
    assert shuffled != list(range(1, 8))


def test_metric_replay_preserves_original_steps_and_timestamps(tmp_path):
    pytest.importorskip("mlflow")
    events = [{"step": 5, "timestamp": 1000, "metrics": {"loss": 2.0}},
              {"step": 10, "timestamp": 2000, "metrics": {"loss": 1.5}}]
    sft.write_json(tmp_path / "metrics.json", events)
    client = MagicMock()
    client.log_batch.side_effect = [None, ConnectionError("outage")]
    with pytest.raises(ConnectionError):
        tracking.replay_metrics(client, "run-1", tmp_path)
    assert sft.read_json(tmp_path / "tracking_progress.json")["delivered"] == 1
    client.log_batch.side_effect = None
    client.log_batch.reset_mock()
    tracking.replay_metrics(client, "run-1", tmp_path)
    metric = client.log_batch.call_args.kwargs["metrics"][0]
    assert (metric.step, metric.timestamp, metric.value) == (10, 2000, 1.5)
    tracking.replay_metrics(client, "run-1", tmp_path)
    assert client.log_batch.call_count == 1


def test_tracking_logs_resolved_parameters_summaries_and_artifact_locations(config, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    req = resolved_request(config)
    client = MagicMock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="experiment")
    client.create_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run-1"))
    tracking.create_tracking_run(client, config, req)
    params = {p.key: p.value for p in client.log_batch.call_args.kwargs["params"]}
    assert params["epochs"] == "3" and params["alpha"] == "32"
    assert params["target_modules"] == "attention_mlp" and params["effective_batch_size"] == "32"
    assert params["dataloader_num_workers"] == "2" and params["tokenizer_revision"] == config["tokenizer"]["revision"]
    result = {"eval_loss": 1.2, "best_step": 100, "adapter_files": {"adapter.safetensors": "hash"}}
    sft.write_json(tmp_path / "request.json", req)
    sft.write_json(tmp_path / "resolved_config.json", {"trial": req})
    sft.write_json(tmp_path / "versions.json", {"torch": "fixture"})
    locations = tracking.artifact_locations(config, req, result)
    locations["adapter"]["state"] = "retained"
    locations["checkpoints"]["state"] = "removed"
    sft.write_json(tmp_path / "artifact_locations.json", locations)
    publication = {"repo_id": "owner/model", "revision": "trial-adapters", "commit": "commit-id"}
    tracking.record_hub(tmp_path, "adapters", publication)
    assert tracking.finish_tracking(client, req, tmp_path, result)
    metrics = [m for call in client.log_batch.call_args_list for m in call.kwargs.get("metrics", [])]
    assert {m.key for m in metrics} == {"summary/eval_loss", "summary/best_step"}
    assert all(m.step == 100 for m in metrics)
    client.set_tag.assert_any_call("run-1", "checkpoints_state", "removed")
    client.set_tag.assert_any_call("run-1", "hub_adapters_commit", "commit-id")
    uploaded = {Path(c.args[1]).name for c in client.log_artifact.call_args_list}
    assert {"resolved_config.json", "artifact_locations.json", "versions.json"} <= uploaded
    client.create_run.assert_called_once()
    assert tracking.finish_tracking(client, req, tmp_path, result)
    client.create_run.assert_called_once()


def test_tracking_failure_is_pending_and_does_not_change_training_result(config, tmp_path):
    pytest.importorskip("mlflow")
    req = resolved_request(config)
    client = MagicMock()
    client.set_terminated.side_effect = ConnectionError("offline")
    result = {"eval_loss": 1.2, "best_step": 50}
    assert not tracking.finish_tracking(client, req, tmp_path, result)
    assert sft.read_json(tmp_path / "tracking_pending.json")["run_id"] == "run-1"
    client.set_terminated.side_effect = None
    assert tracking.finish_tracking(client, req, tmp_path, result)
    assert not (tmp_path / "tracking_pending.json").exists()
    assert result["eval_loss"] == 1.2


@pytest.mark.parametrize("count", [1, 3])
def test_retention_manifest_matches_removed_payloads(config, tmp_path, count):
    results = []
    for number in range(count):
        req = {**resolved_request(config), "trial": number}
        folder = sft.trial_directory(tmp_path, req)
        adapter = folder / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
        (folder / "checkpoints").mkdir()
        result = {**req, "eval_loss": float(number),
                  "adapter_path": f"{req['study']}/trial-{number}/adapter",
                  "adapter_files": {p.name: sft.checksum(p) for p in adapter.iterdir()}}
        results.append(result)
        sft.write_json(folder / "artifact_locations.json", tracking.artifact_locations(config, req, result))
    selection = sft.finalize(tmp_path, results)
    assert len(selection["selected"]) == min(count, 2)
    sft.prune_checkpoints(tmp_path, selection)
    for result in results:
        folder = sft.trial_directory(tmp_path, result)
        locations = sft.read_json(folder / "artifact_locations.json")
        assert locations["checkpoints"]["state"] == "removed"
        assert not (folder / "checkpoints").exists()
        expected = "retained" if result["trial"] < 2 else "removed"
        assert locations["adapter"]["state"] == expected
        assert (folder / "adapter").exists() == (expected == "retained")


@pytest.mark.parametrize("modules,rank,multiplier,batch,epochs", [
    ("attention", 8, 1, 16, 1), ("attention_mlp", 64, 2, 32, 3)])
def test_training_applies_resolved_settings_and_records_metrics(config, tmp_path, monkeypatch,
                                                               modules, rank, multiplier, batch, epochs):
    torch = pytest.importorskip("torch")
    config = hpo_config()
    req = resolved_request(config)
    req.update(sft.resolve_trial(config, {"learning_rate": 5e-5, "rank": rank, "alpha_multiplier": multiplier,
                                         "target_modules": modules, "effective_batch_size": batch, "epochs": epochs}))
    req["mlflow_run_id"] = None
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    prepared = inputs / "datasets" / req["data_id"]
    prepared.mkdir(parents=True)
    rows = [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]}] * 2
    for split in ("train", "test"):
        (prepared / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    sft.write_json(prepared / "manifest.json", {"identity": req["data_id"], "stats": {"train": {"rows": 2}, "test": {"rows": 2}},
        "files": {f"{split}.jsonl": sft.checksum(prepared / f"{split}.jsonl") for split in ("train", "test")}})
    observed = {}

    class Tokenizer:
        pad_token_id = 0
        special_tokens_map = {}

        def get_vocab(self):
            return {"a": 1}

        def apply_chat_template(self, *a, **kwargs):
            return "native"

        def save_pretrained(self, folder):
            Path(folder, "tokenizer_config.json").write_text("{}")

    class Model:
        def parameters(self):
            return iter([torch.tensor(1, dtype=torch.bfloat16)])

        def save_pretrained(self, folder):
            Path(folder).mkdir(parents=True)
            Path(folder, "adapter_config.json").write_text("{}")
            Path(folder, "adapter_model.safetensors").write_bytes(b"fixture")

    class Args:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            observed["args"] = kwargs

        def to_dict(self):
            return self.__dict__

    class Trainer:
        def __init__(self, **kwargs):
            self.args, self.callbacks = kwargs["args"], kwargs["callbacks"]
            self.collate = kwargs["data_collator"]
            self.state = SimpleNamespace(global_step=3, max_steps=3, best_metric=1.25,
                                         best_model_checkpoint=self.args.output_dir + "/checkpoint-3")

        def training_step(self, *a, **kwargs):
            return 1.0

        def train(self):
            control = SimpleNamespace(should_evaluate=False, should_save=False)
            for callback in self.callbacks:
                callback.on_train_begin(self.args, self.state, control)
            self.training_step(None, self.collate([rows[0]]))
            for callback in self.callbacks:
                callback.on_step_end(self.args, self.state, control)
                callback.on_log(self.args, self.state, control, {"loss": 2.0, "learning_rate": 5e-5,
                                                                "grad_norm": 0.8, "epoch": epochs})
                callback.on_save(self.args, self.state, control)
            assert control.should_evaluate and control.should_save
            self.evaluate()
            return SimpleNamespace(training_loss=2.0)

        def evaluate(self):
            for callback in self.callbacks:
                callback.on_log(self.args, self.state, None, {"eval_loss": 1.25})
            return {"eval_loss": 1.25}

    def get_peft(model, **kwargs):
        observed["peft"] = kwargs
        return model

    tokenizer = Tokenizer()
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(FastModel=SimpleNamespace(
        from_pretrained=lambda **k: (Model(), tokenizer), get_peft_model=get_peft)))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: {"train": rows, "test": rows}))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TrainerCallback=object,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)))
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(SFTConfig=Args, SFTTrainer=Trainer))
    monkeypatch.setattr(sft.importlib.metadata, "version", lambda _: "fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2 ** 31)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 2 ** 32)
    result = sft.run_training(config, req, inputs, outputs, lambda: None)
    assert observed["peft"]["r"] == rank and observed["peft"]["lora_alpha"] == rank * multiplier
    assert observed["peft"]["finetune_mlp_modules"] == (modules == "attention_mlp")
    assert observed["args"]["num_train_epochs"] == epochs
    assert observed["args"]["gradient_accumulation_steps"] == batch
    assert observed["args"]["dataloader_num_workers"] == 2
    assert observed["args"]["max_steps"] == -1
    folder = sft.trial_directory(outputs, req)
    resolved = sft.read_json(folder / "resolved_config.json")
    assert resolved["training_rows_used"] == 2
    assert resolved["trainer"]["num_train_epochs"] == epochs
    curves = sft.read_json(folder / "metrics.json")
    assert all(event["timestamp"] > 0 and event["step"] == 3 for event in curves)
    assert curves[0]["metrics"]["train_tokens_per_second"] > 0
    assert curves[0]["metrics"]["peak_allocated_gib"] == 2
    assert result["eval_loss"] == 1.25 and result["parameters"]["alpha"] == rank * multiplier
    locations = sft.read_json(folder / "artifact_locations.json")
    assert locations["adapter"]["checksums"] == result["adapter_files"]


@pytest.mark.parametrize("profile,workers", [("single", 1), ("hpo", 4)])
def test_both_profiles_schedule_resolved_requests_and_resume(config, tmp_path, monkeypatch, profile, workers):
    optuna = pytest.importorskip("optuna")
    if profile == "hpo":
        config = hpo_config()
    monkeypatch.setenv("SFT_MAX_CONTAINERS", str(workers))
    study = optuna.create_study(study_name=config["study_name"], storage=f"sqlite:///{tmp_path / 'study.db'}",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=8, constant_liar=True))
    submitted = []

    class Call:
        def __init__(self, req):
            self.req = req
            self.object_id = f"call-{req['trial']}"

        def get(self, timeout):
            return {**self.req, "eval_loss": self.req["trial"] + 1.0,
                    "adapter_path": f"{self.req['study']}/trial-{self.req['trial']}/adapter",
                    "adapter_files": {"adapter_config.json": "hash"}}

    def spawn(req):
        sft.validate_trial(config, req)
        assert "max_steps" not in req
        assert sum(t.state.name == "RUNNING" for t in study.trials) <= workers
        submitted.append(req)
        return Call(req)

    arguments = (study, config, "a" * 64, tmp_path, SimpleNamespace(spawn=spawn), None,
                 lambda _: None, lambda results: {"selected": results[:2]})
    controller.supervise(*arguments, sleep=lambda _: None)
    assert len(submitted) == config["trials"]
    controller.supervise(*arguments, sleep=lambda _: None)
    assert len(submitted) == config["trials"]
