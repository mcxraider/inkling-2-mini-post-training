import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


FOLDER = Path(__file__).resolve().parents[1] / "src/[1]-sft"
sys.path.insert(0, str(FOLDER))
import sft

spec = importlib.util.spec_from_file_location("sft_controller", FOLDER / "train.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


@pytest.fixture
def config(monkeypatch):
    for name in ("SFT_MAX_CONTAINERS", "SFT_TRACKING_ENABLED", "SFT_HUB_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    return sft.load_config()


def request(number=0):
    return {"study": "test-study", "trial": number, "identity": "identity", "data_id": "dataset", "mlflow_run_id": None}


def result(req, loss=1):
    return {**req, "eval_loss": loss,
            "adapter_path": f"{req['study']}/trial-{req['trial']}/adapter",
            "adapter_files": {"adapter_config.json": "config", "adapter_model.safetensors": "weights"}}


def test_config_defaults_and_worker_range(config, monkeypatch):
    assert config["model"]["id"] == "unsloth/Inkling-2-Mini"
    assert config["tracking"]["enabled"] is False
    assert config["hub"]["enabled"] is False
    assert sft.worker_count() == 1
    for invalid in ("0", "5", "abc"):
        monkeypatch.setenv("SFT_MAX_CONTAINERS", invalid)
        with pytest.raises(ValueError):
            sft.worker_count()
    monkeypatch.setenv("SFT_MAX_CONTAINERS", "4")
    assert sft.worker_count() == 4


def test_optional_tracking_requires_no_credentials(config, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    assert sft.tracking_client(config) is None
    config["tracking"]["enabled"] = True
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        sft.tracking_client(config)


def test_identity_ignores_operational_settings(config, monkeypatch):
    identity = sft.training_identity(config)
    monkeypatch.setenv("SFT_MAX_CONTAINERS", "4")
    config["tracking"]["enabled"] = True
    config["hub"]["enabled"] = True
    assert identity == sft.training_identity(config)
    config["training"]["epochs"] = 3
    assert identity != sft.training_identity(config)


def test_padding_never_trains_padding_or_overwrites_masks():
    rows = [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [3], "attention_mask": [1], "labels": [3]}]
    padded = sft.padded_batch(rows, 0)
    assert padded == {"input_ids": [[1, 2], [3, 0]], "attention_mask": [[1, 1], [1, 0]],
                      "labels": [[-100, 2], [3, -100]]}
    assert rows[1]["labels"] == [3]


def test_native_encoding_retains_reasoning_masks_and_rejects_truncation():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "USER": 1, "ANSWER": 2, "REASON": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    template = """{% for m in messages %}{% if m.role == 'assistant' %}{% generation %}{{ m.reasoning_content + ' ' + m.content + ' ' }}{% endgeneration %}{% else %}{{ m.content + ' ' }}{% endif %}{% endfor %}"""
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", chat_template=template)
    row = {"messages": [{"role": "user", "content": "USER"},
                        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"}]}
    assert sft.encode_row(tokenizer, row, 10)["labels"] == [-100, 3, 2]
    with pytest.raises(ValueError, match="no truncation"):
        sft.encode_row(tokenizer, row, 2)


def test_prepared_checksum_corruption(tmp_path):
    for split in ("train", "test"):
        (tmp_path / f"{split}.jsonl").write_text("{}\n")
    manifest = {"identity": "x", "files": {p.name: sft.checksum(p) for p in tmp_path.iterdir()}}
    sft.write_json(tmp_path / "manifest.json", manifest)
    assert sft.verify_prepared(tmp_path, "x") == manifest
    (tmp_path / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        sft.verify_prepared(tmp_path, "x")


@pytest.mark.parametrize("field,value", [("eval_loss", float("nan")), ("identity", "other"), ("adapter_path", "../other")])
def test_invalid_results_are_rejected(field, value):
    req = request()
    response = result(req)
    response[field] = value
    with pytest.raises(ValueError):
        sft.verify_result(req, response)


def test_selection_is_committed_before_removing_losers(tmp_path):
    results = []
    for number, loss in enumerate([3, 1, 2]):
        req = request(number)
        folder = tmp_path / result(req)["adapter_path"]
        folder.mkdir(parents=True)
        (folder / "adapter_config.json").write_text("{}")
        (folder / "adapter_model.safetensors").write_bytes(b"weights")
        response = result(req, loss)
        response["adapter_files"] = {p.name: sft.checksum(p) for p in folder.iterdir()}
        results.append(response)
    selection = sft.finalize(tmp_path, results)
    assert [r["trial"] for r in selection["selected"]] == [1, 2]
    assert (tmp_path / results[0]["adapter_path"]).exists()
    sft.prune_checkpoints(tmp_path, selection)
    assert not (tmp_path / results[0]["adapter_path"]).exists()
    assert (tmp_path / results[1]["adapter_path"]).exists()


def test_controller_lock_is_exclusive(tmp_path):
    with sft.controller_lock(tmp_path / "lock"):
        with pytest.raises(RuntimeError, match="already owns"):
            with sft.controller_lock(tmp_path / "lock"):
                pass


class Call:
    def __init__(self, req, events, pending=0, failure=None):
        self.req, self.events, self.pending, self.failure = req, events, pending, failure
        self.object_id = f"call-{req['trial']}"

    def get(self, timeout):
        assert timeout == 0
        if self.pending:
            self.pending -= 1
            raise TimeoutError()
        if self.failure:
            raise self.failure
        self.events.append(("finish", self.req["trial"]))
        return result(self.req, self.req["trial"] + 0.1)


def study_at(tmp_path):
    optuna = pytest.importorskip("optuna")
    return optuna.create_study(study_name="test-study", storage=f"sqlite:///{tmp_path / 'optuna.db'}",
                               sampler=optuna.samplers.TPESampler(seed=42, constant_liar=True))


@pytest.mark.parametrize("workers", [1, 4])
def test_scheduler_refills_and_resumes_without_exceeding_budget(config, tmp_path, monkeypatch, workers):
    monkeypatch.setenv("SFT_MAX_CONTAINERS", str(workers))
    study = study_at(tmp_path)
    events, calls = [], {}

    def spawn(req):
        events.append(("spawn", req["trial"]))
        calls[req["trial"]] = Call(req, events, pending=2 if req["trial"] == 0 else 0)
        unfinished = len([t for t in study.trials if t.state.name == "RUNNING"])
        assert unfinished <= workers
        return calls[req["trial"]]

    controller.supervise(study, config, "dataset", tmp_path, SimpleNamespace(spawn=spawn),
        None, lambda req: None, lambda rs: {"selected": sorted(rs, key=lambda r: r["eval_loss"])[:2]},
        sleep=lambda _: None, budget=6)
    assert len(study.trials) == 6
    if workers == 4:
        assert events.index(("spawn", 4)) < events.index(("finish", 0))
    controller.supervise(study, config, "dataset", tmp_path, SimpleNamespace(spawn=lambda _: pytest.fail("duplicate")),
        None, lambda req: None, lambda rs: {"selected": rs[:2]}, budget=6)
    assert len(study.trials) == 6


def test_restart_recovers_call_without_resubmission(config, tmp_path):
    study = study_at(tmp_path)
    trial = study.ask()
    req = {**request(), "identity": sft.training_identity(config)}
    sft.write_json(tmp_path / "trial-0/request.json", req)
    trial.set_user_attr("modal_call_id", "call-0")
    controller.supervise(study, config, "dataset", tmp_path,
        SimpleNamespace(spawn=lambda _: pytest.fail("duplicate")), lambda _: Call(req, []),
        lambda _: None, lambda rs: {"selected": rs}, budget=1)
    assert study.trials[0].state.name == "COMPLETE"


def test_ambiguous_submission_is_left_running(config, tmp_path):
    study = study_at(tmp_path)

    def spawn(req):
        raise ConnectionError("lost submission response")

    with pytest.raises(RuntimeError, match="Ambiguous"):
        controller.supervise(study, config, "dataset", tmp_path, SimpleNamespace(spawn=spawn),
                             None, lambda _: None, None, budget=1)
    assert study.trials[0].state.name == "RUNNING"
    with pytest.raises(RuntimeError, match="no call ID"):
        controller.supervise(study, config, "dataset", tmp_path, SimpleNamespace(spawn=spawn),
                             None, lambda _: None, None, budget=1)


def test_confirmed_failure_counts_against_budget(config, tmp_path):
    study = study_at(tmp_path)
    with pytest.raises(RuntimeError, match="No trial succeeded"):
        controller.supervise(study, config, "dataset", tmp_path,
            SimpleNamespace(spawn=lambda req: Call(req, [], failure=RuntimeError("remote failed"))),
            None, lambda _: {"failure": "confirmed"}, None, budget=1)
    assert len(study.trials) == 1
    assert study.trials[0].state.name == "FAIL"


def test_conflicting_study_is_refused(config, tmp_path):
    study = study_at(tmp_path)
    study.set_user_attr("binding", {"identity": "other"})
    with pytest.raises(ValueError, match="new study"):
        controller.supervise(study, config, "dataset", tmp_path, None, None, None, None)


def test_deployment_rejects_controller_above_cap(config, monkeypatch):
    monkeypatch.setenv("SFT_MAX_CONTAINERS", "4")
    info = {"identity": sft.training_identity(config), "tracking": False, "max_containers": 1,
            "input_volume": config["input_volume"], "output_volume": config["output_volume"]}
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Function=SimpleNamespace(
        from_name=lambda *a: SimpleNamespace(remote=lambda: info))))
    with pytest.raises(ValueError, match="cap"):
        controller.deployment(config)


def test_reduced_concurrency_drains_existing_calls(config, tmp_path, monkeypatch):
    monkeypatch.setenv("SFT_MAX_CONTAINERS", "1")
    study = study_at(tmp_path)
    calls = {}
    for number in range(2):
        trial = study.ask()
        req = {**request(number), "identity": sft.training_identity(config)}
        sft.write_json(tmp_path / f"trial-{number}/request.json", req)
        calls[f"call-{number}"] = Call(req, [], pending=1)
        trial.set_user_attr("modal_call_id", f"call-{number}")

    def spawn(req):
        assert all(t.state.name == "COMPLETE" for t in study.trials[:2])
        return Call(req, [])

    controller.supervise(study, config, "dataset", tmp_path, SimpleNamespace(spawn=spawn),
        calls.__getitem__, lambda _: None, lambda rs: {"selected": rs[:2]}, budget=3, sleep=lambda _: None)
    assert all(t.state.name == "COMPLETE" for t in study.trials)


def test_transport_failure_stops_after_bounded_retries(config, tmp_path):
    study = study_at(tmp_path)
    waits = []
    with pytest.raises(RuntimeError, match="unavailable"):
        controller.supervise(study, config, "dataset", tmp_path,
            SimpleNamespace(spawn=lambda req: Call(req, [], failure=ConnectionError())),
            None, lambda _: None, None, budget=1, sleep=waits.append)
    assert study.trials[0].state.name == "RUNNING"
    assert waits.count(10) == 1


def test_model_timeout_is_failure_and_poll_timeout_is_pending(config, tmp_path):
    study = study_at(tmp_path)

    class ModelTimeout(TimeoutError):
        pass

    with pytest.raises(RuntimeError, match="No trial succeeded"):
        controller.supervise(study, config, "dataset", tmp_path,
            SimpleNamespace(spawn=lambda req: Call(req, [], failure=ModelTimeout())),
            None, lambda _: None, None, budget=1, terminal_errors=(ModelTimeout,))
    assert study.trials[0].state.name == "FAIL"


def test_export_rejects_bad_format_and_missing_token(config, monkeypatch):
    with pytest.raises(ValueError, match="Choose"):
        sft.export_to_hub(config, {}, "/tmp", "user/repo", "wrong")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        sft.export_to_hub(config, {}, "/tmp", "user/repo", "adapters")


@pytest.mark.parametrize("format", ["adapters", "merged"])
def test_export_only_uploads_selected_format(config, tmp_path, monkeypatch, format):
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import EntryNotFoundError

    monkeypatch.setenv("HF_TOKEN", "test-token")
    req = request()
    response = result(req)
    adapter = tmp_path / response["adapter_path"]
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    response["adapter_files"] = {p.name: sft.checksum(p) for p in adapter.iterdir()}
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(EntryNotFoundError("absent")))
    operations = []

    class API:
        def whoami(self):
            return {}

        def create_repo(self, repo, **kwargs):
            assert kwargs == {"private": True, "exist_ok": True}

        def create_branch(self, *a, **kwargs):
            pass

        def model_info(self, *a, **kwargs):
            return SimpleNamespace(sha="head")

        def list_repo_files(self, *a, **kwargs):
            return [".gitattributes", "old-model.bin"]

        def create_commit(self, *a, **kwargs):
            assert kwargs["parent_commit"] == "head"
            operations.extend(o.path_in_repo for o in kwargs["operations"])
            return SimpleNamespace(oid="published")

    class Model:
        def save_pretrained_merged(self, path, tokenizer, save_method):
            assert save_method == "merged_16bit"
            Path(path, "model.safetensors").write_bytes(b"combined")

    published = sft.export_to_hub(config, response, tmp_path, "user/repo", format,
                                 model=Model(), tokenizer=object(), api=API())
    assert published["commit"] == "published"
    assert ("adapter_model.safetensors" in operations) == (format == "adapters")
    assert ("model.safetensors" in operations) == (format == "merged")
    assert "provenance.json" in operations
