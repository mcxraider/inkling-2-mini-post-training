"""Fresh splits and screening publication use tiny local sources, never provider calls."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from singlish.data import eval_prepare as ep
from singlish.data import eval_release as er
from singlish.data.decontaminate import load_benchmarks, normalize_prompt, remove_benchmark_overlaps
from singlish.eval import multilingual_bench as mb
from singlish.utils.run import PROJECT_ROOT
from test_eval_prepare import fake_fetch, small_config


@pytest.fixture
def release(tmp_path):
    legacy = small_config(n_samples=5)
    legacy["datasets"]["global_mmlu"]["n_samples"] = 4
    ep.build_eval_set(legacy, tmp_path / "data", fake_fetch(tmp_path))
    config = deepcopy(legacy)
    config.update(release="v2", eval_set_root="benchmarks/external_eval_v2",
                  splits={"dev": {"seat": 8, "global_mmlu": 4}, "test": {"seat": 12, "global_mmlu": 8}},
                  exposure={"eval_sets": ["benchmarks/external_eval"], "run_roots": ["outputs/bench", "outputs/modal"]})
    return config, tmp_path


def build(release):
    config, tmp = release
    return ep.build_eval_set(config, tmp / "data", fake_fetch(tmp), tmp)


def test_fresh_disjoint_aligned_deterministic_and_byte_identical_upload(release):
    config, tmp = release
    # Templates remain repo-relative; root also determines the historical run search.
    # Supply the actual templates to our isolated project root.
    import shutil
    shutil.copytree(PROJECT_ROOT / "prompts/eval", tmp / "prompts/eval")
    manifest = build(release)
    base = tmp / "data" / config["eval_set_root"]
    inventory = json.loads((base / "exposure.json").read_text())
    used_seat = set(inventory["seat_normalized_sources"])
    used_mmlu = set(inventory["mmlu_sample_ids"])
    for split in ("test", "dev"):
        selected = ep.select_eval_split(config, split)
        frozen = ep.verify_eval_set(base / split, ep.data_identity(selected, tmp))
        rows = ep.load_eval_set(base / split, frozen)
        seats = {normalize_prompt(row["source_text"]) for row in rows["seat_en2sg"]}
        mmlu = {row["sample_id"] for row in rows["gmmlu_zh"]}
        assert not seats & used_seat and not mmlu & used_mmlu
        assert mmlu == {row["sample_id"] for row in rows["gmmlu_ms"]}
        used_seat |= seats
        used_mmlu |= mmlu
        uploaded = tmp / "uploaded" / split
        ep.write_eval_set_files(ep.eval_set_files(base / split), uploaded)
        assert ep.eval_set_files(base / split) == ep.eval_set_files(uploaded)
        cfg_path = tmp / "config.yaml"
        import yaml
        cfg_path.write_text(yaml.safe_dump(config))
        api = mb.ExternalEvalSet({"eval_set": {"config": str(cfg_path), "data_root": str(tmp / "data"), "split": split}})
        assert {s.sample_id: s.prompt for s in api.load(api.verify())[("seat", "en2sg")]} == {
            row["sample_id"]: row["prompt"] for row in rows["seat_en2sg"]}
    assert build(release) == manifest
    other = tmp / "data2"
    shutil.copytree(tmp / "data/benchmarks/external_eval", other / "benchmarks/external_eval")
    second = ep.build_eval_set(config, other, fake_fetch(tmp), tmp)
    assert second["counts"] == manifest["counts"]
    for split in ("dev", "test"):
        assert (base / split / "singlish/samples.jsonl").read_bytes() == (other / config["eval_set_root"] / split / "singlish/samples.jsonl").read_bytes()


def test_exposure_union_and_unresolved_inputs_fail_closed(release):
    config, tmp = release
    from test_eval_prepare import seat_rows
    run = tmp / "outputs/bench/run"
    run.mkdir(parents=True)
    source = seat_rows()[80]["english"]
    (run / "responses.jsonl").write_text(json.dumps({"task": "seat", "sample_id": "old", "prompt": f"Translate: {source}"}) + "\n")
    inventory = er.exposure_inventory(config, tmp / "data", tmp, seat_rows())
    assert normalize_prompt(source) in inventory["seat_normalized_sources"]
    assert str(run / "responses.jsonl") in inventory["files"]
    (run / "responses.jsonl").write_text('{"task":"seat","prompt":"unresolvable"}\n')
    with pytest.raises(ValueError, match="Cannot resolve"):
        er.exposure_inventory(config, tmp / "data", tmp, seat_rows())


def test_shortfall_publishes_nothing(release):
    config, tmp = release
    config["splits"]["test"]["seat"] = 100
    with pytest.raises(ValueError, match="Fresh test.*shortfall"):
        ep.build_eval_set(config, tmp / "data", fake_fetch(tmp))
    assert not (tmp / "data" / config["eval_set_root"]).exists()


def test_screening_publication_idempotent_conflicts_and_interruption(release, monkeypatch):
    config, tmp = release
    ep.build_eval_set(config, tmp / "data", fake_fetch(tmp))
    result = er.publish_screening(config, tmp / "data", fake_fetch(tmp))
    index = tmp / "data/benchmarks/CHECKSUMS"
    before = index.read_bytes()
    assert er.publish_screening(config, tmp / "data", fake_fetch(tmp)) == result
    assert index.read_bytes() == before
    required = ["eval/v2/seat/dev", "eval/v2/seat/test", "eval/v2/global_mmlu/dev", "eval/v2/global_mmlu/test", "eval/v2/exposed", "eval/v2/seat/full"]
    refs, _ = load_benchmarks(index.parent, required)
    assert not remove_benchmark_overlaps([r["text"] for r in refs], [r["text"] for r in refs])
    unrelated = index.parent / "unrelated.jsonl"
    unrelated.write_text('{"prompt":"another benchmark"}\n')
    with index.open("a") as stream:
        stream.write(f"{ep.file_hash(unrelated)}  unrelated.jsonl\n")
    er.publish_screening(config, tmp / "data", fake_fetch(tmp))
    assert "unrelated.jsonl" in index.read_text()
    export = index.parent / result["files"][0]
    original = export.read_bytes()
    export.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        er.publish_screening(config, tmp / "data", fake_fetch(tmp))
    export.write_bytes(original)
    # Simulate interruption before publishing the new index; old bytes remain valid.
    from singlish.serve import replay_run
    monkeypatch.setattr(replay_run, "atomic_write_bytes", lambda *a: (_ for _ in ()).throw(RuntimeError("interrupted")))
    index.write_bytes(before)  # unsorted new entry will require index replacement
    with index.open("a") as stream:
        stream.write(f"{ep.file_hash(unrelated)}  unrelated.jsonl\n")
    index.write_bytes(b"".join(reversed(index.read_bytes().splitlines(keepends=True))))
    old = index.read_bytes()
    with pytest.raises(RuntimeError, match="interrupted"):
        er.publish_screening(config, tmp / "data", fake_fetch(tmp))
    assert index.read_bytes() == old


def test_split_identity_and_configuration_defaults():
    config = ep.load_eval_config(PROJECT_ROOT / ep.EVAL_CONFIG)
    dev, test = ep.select_eval_split(config), ep.select_eval_split(config, "test")
    assert dev["eval_split"] == "dev" and dev["datasets"]["seat"]["n_samples"] == 120
    assert test["datasets"]["seat"]["n_samples"] == 600
    assert ep.data_identity(dev) != ep.data_identity(test)
    assert ep.eval_set_dir(dev, "data") != ep.eval_set_dir(test, "data")
    with pytest.raises(ValueError, match="legacy"):
        ep.select_eval_split(small_config(), "test")


def test_offline_preparation_rejects_split_reuse(release, monkeypatch):
    config, tmp = release
    ep.build_eval_set(config, tmp / "data", fake_fetch(tmp))
    monkeypatch.setattr(ep, "resolve_model", lambda c, cache: deepcopy(c))
    vllm = ep.load_config(ep.DEFAULT_VLLM)
    dev = ep.select_eval_split(config)
    test = ep.select_eval_split(config, "test")
    first = Path(ep.prepare(tmp / "data", "dev-only", vllm, eval_config=dev))
    assert ep.verify_preparation(first, tmp / "data")["identity"]["eval"]["eval_split"] == "dev"
    with pytest.raises(ValueError, match="differs"):
        ep.prepare(tmp / "data", "dev-only", vllm, eval_config=test)
    second = Path(ep.prepare(tmp / "data", "test-only", vllm, eval_config=test))
    assert first.joinpath("prepared_inputs.jsonl").read_bytes() != second.joinpath("prepared_inputs.jsonl").read_bytes()
    assert ep.verify_preparation(second, tmp / "data")["identity"]["eval"]["eval_split"] == "test"


def test_api_run_identity_rejects_split_reuse(release):
    import yaml
    config, tmp = release
    ep.build_eval_set(config, tmp / "data", fake_fetch(tmp))
    config_path = tmp / "eval.yaml"
    config_path.write_text(yaml.safe_dump(config))
    cfg = deepcopy(mb.load_config(mb.DEFAULT_CONFIG))
    cfg["models"] = {"inkling_2_mini": cfg["models"]["inkling_2_mini"]}
    cfg["output_root"] = str(tmp / "out")
    cfg["eval_set"] = {"config": str(config_path), "data_root": str(tmp / "data"), "split": "dev"}
    dev = mb.build_context(cfg, "same-run")
    mb.init_run_dir(dev, mb.DEFAULT_CONFIG)
    other = deepcopy(cfg)
    other["eval_set"]["split"] = "test"
    test = mb.build_context(other, "same-run")
    assert dev.hashes != test.hashes
    with pytest.raises(RuntimeError, match="fresh --run-id"):
        mb.init_run_dir(test, mb.DEFAULT_CONFIG)


def test_build_selected_split_still_publishes_whole_release(release):
    config, tmp = release
    selected = ep.select_eval_split(config)
    result = ep.build_eval_set(selected, tmp / "data", fake_fetch(tmp))
    assert set(result["counts"]) == {"dev", "test"}
    assert ep.build_eval_set(config, tmp / "data", fake_fetch(tmp)) == result
