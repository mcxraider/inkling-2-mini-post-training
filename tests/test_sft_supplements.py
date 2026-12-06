from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from singlish.data import eval_prepare as ep, eval_release as er, prepare_sft as ps, sft_supplements as ss
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT
from test_eval_prepare import fake_fetch, small_config
from test_prepare_sft import FakeTokenizer, setup_input


@pytest.fixture
def additive(tmp_path, monkeypatch):
    base_config = setup_input(tmp_path)
    ps.prepare_sft(base_config, FakeTokenizer())
    data = tmp_path / "data"
    fetch = fake_fetch(tmp_path)
    legacy = small_config(n_samples=5)
    legacy["datasets"]["global_mmlu"]["n_samples"] = 4
    ep.build_eval_set(legacy, data, fetch)
    config = deepcopy(legacy)
    config.update(release="v2", eval_set_root="benchmarks/external_eval_v2",
                  splits={"dev": {"seat": 8, "global_mmlu": 4}, "test": {"seat": 12, "global_mmlu": 8}},
                  exposure={"eval_sets": ["benchmarks/external_eval"], "run_roots": ["outputs/bench"]})
    shutil.copytree(PROJECT_ROOT / "prompts/eval", tmp_path / "prompts/eval")
    ep.build_eval_set(config, data, fetch, tmp_path)
    er.publish_screening(config, data, fetch, tmp_path)
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(config))
    result = {**base_config, "base_processed_dir": base_config["processed_dir"],
              "processed_dir": str(tmp_path / "v2"), "train_output": str(tmp_path / "SFT/train/v2.jsonl"),
              "test_output": str(tmp_path / "SFT/test/v2.jsonl"), "eval_config": str(path), "data_root": str(data),
              "supplement_dir": str(tmp_path / "frozen"), "seat_test_count": 12, "mmlu_per_language": 5}
    result.pop("input")
    monkeypatch.setattr(ss.mb, "hf_fetch", fetch)
    return result, base_config, fetch


def test_additive_preserves_base_and_freezes_reusable_selection(additive, monkeypatch):
    config, base, fetch = additive
    old_files = {p: p.read_bytes() for p in Path(base["processed_dir"]).iterdir()}
    result = ps.prepare_sft(config, FakeTokenizer())
    assert result["counts"] == {"train": 95, "test": 17}
    assert result["source_counts"] == {"kimi": {"train": 85, "test": 5}, "global_mmlu_ms": {"train": 5},
                                       "global_mmlu_zh": {"train": 5}, "seat": {"test": 12}}
    for split in ("train", "test"):
        old = list(read_jsonl(Path(base[f"{split}_output"])))
        new = list(read_jsonl(Path(config[f"{split}_output"])))
        assert new[:len(old)] == old
        assert Path(config[f"{split}_output"]).read_bytes().startswith(Path(base[f"{split}_output"]).read_bytes())
        assert all(set(r) == {"messages"} for r in new)
        assert all("reasoning_content" not in r["messages"][-1] for r in new[len(old):])
    rows = list(read_jsonl(Path(config["processed_dir"]) / "assignments.jsonl"))
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["row"] == i for i, r in enumerate(rows, 1))
    frozen = Path(config["supplement_dir"])
    original = {p: p.read_bytes() for p in frozen.iterdir()}
    manifest = json.loads((frozen / "manifest.json").read_text())
    assert not set(manifest["selection"]["sample_ids"]) & set(manifest["identity"]["excluded_ids"])
    assert len(manifest["identity"]["excluded_ids"]) == 16
    assert all(p.read_bytes() == b for p, b in old_files.items())
    with pytest.raises(FileExistsError):
        ps.prepare_sft(config, FakeTokenizer())
    monkeypatch.setattr(ss.mb, "hf_fetch", lambda *args: pytest.fail("Frozen reuse must not fetch"))
    second = {**config, "processed_dir": str(Path(config["processed_dir"]).with_name("v3")),
              "train_output": str(Path(config["train_output"]).with_name("v3.jsonl")),
              "test_output": str(Path(config["test_output"]).with_name("v3.jsonl"))}
    assert ps.prepare_sft(second, FakeTokenizer())["counts"] == result["counts"]
    assert Path(second["train_output"]).read_bytes() == Path(config["train_output"]).read_bytes()
    assert all(p.read_bytes() == b for p, b in original.items())


@pytest.mark.parametrize("target", ["base", "benchmark", "checksum_index"])
def test_corrupt_inputs_block_publication(additive, target):
    config, base, _ = additive
    path = {"base": Path(base["processed_dir"]) / "assignments.jsonl",
            "benchmark": Path(config["data_root"]) / "benchmarks/external_eval_v2/test/singlish/prompts.jsonl",
            "checksum_index": Path(config["data_root"]) / "benchmarks/CHECKSUMS"}[target]
    path.write_text(path.read_text() + "corruption\n")
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        ps.prepare_sft(config, FakeTokenizer())
    assert not Path(config["train_output"]).exists()
    assert not Path(config["processed_dir"]).exists()


@pytest.mark.parametrize("mutation", ["shortfall", "seat_count", "duplicate_base_id", "split_alignment", "seat_overlap", "native"])
def test_invalid_selection_or_base_blocks_release(additive, mutation):
    config, base, _ = additive
    if mutation == "shortfall":
        config["mmlu_per_language"] = 1000
    elif mutation == "seat_count":
        config["seat_test_count"] += 1
    elif mutation in {"duplicate_base_id", "split_alignment", "seat_overlap"}:
        directory = Path(base["processed_dir"])
        assignments = list(read_jsonl(directory / "assignments.jsonl"))
        if mutation == "duplicate_base_id":
            assignments[1]["id"] = assignments[0]["id"]
        elif mutation == "split_alignment":
            assignments[0]["split"] = "test" if assignments[0]["split"] == "train" else "train"
        else:
            seats = list(read_jsonl(Path(config["data_root"]) / "benchmarks/external_eval_v2/test/singlish/samples.jsonl"))
            next(a for a in assignments if a["split"] == "train")["provenance"]["source_generation"] = {"text": seats[0]["source_text"]}
        path = directory / "assignments.jsonl"
        path.write_bytes(ss.mb.encode_jsonl(assignments))
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][path.name] = ss.file_hash(path)
        manifest_path.write_text(json.dumps(manifest))
    tokenizer = FakeTokenizer()
    if mutation == "native":
        tokenizer.chat_template = "changed"
    with pytest.raises(ValueError):
        ps.prepare_sft(config, tokenizer)
    assert not Path(config["processed_dir"]).exists()
    assert not Path(config["train_output"]).exists()


def test_frozen_corruption_and_identity_changes_fail(additive):
    config, _, _ = additive
    inputs = {}
    eval_config, _, excluded, blocked = ss.benchmark_inputs(config, inputs)
    ss.freeze_mmlu(config, eval_config, excluded, blocked, inputs.copy())
    with pytest.raises(ValueError, match="identity changed"):
        ss.freeze_mmlu({**config, "seed": 7}, eval_config, excluded, blocked, inputs.copy())
    path = Path(config["supplement_dir"]) / "rows.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        ss.freeze_mmlu(config, eval_config, excluded, blocked, inputs.copy())


def test_selection_filters_duplicate_text_and_is_deterministic(additive):
    config, _, fetch = additive
    inputs = {}
    eval_config, _, excluded, blocked = ss.benchmark_inputs(config, inputs)
    excluded_id = sorted(excluded)[0]
    duplicate_id = "duplicate/new/id"

    def duplicates(dataset, filename, revision):
        path = fetch(dataset, filename, revision)
        rows = list(read_jsonl(path))
        original = next(r for r in rows if r["sample_id"] == excluded_id)
        rows.append({**original, "sample_id": duplicate_id})
        path.write_bytes(ss.mb.encode_jsonl(rows))
        return path

    first = ss.freeze_mmlu(config, eval_config, excluded, blocked, inputs.copy(), duplicates)
    assert duplicate_id not in {r["provenance"]["sample_id"] for r in first}
    second = ss.freeze_mmlu({**config, "supplement_dir": str(Path(config["supplement_dir"]).with_name("frozen2"))},
                            eval_config, excluded, blocked, inputs.copy(), duplicates)
    assert first == second
    assert duplicate_id in json.loads((Path(config["supplement_dir"]) / "manifest.json").read_text())["duplicate_excluded_ids"]


@pytest.mark.parametrize("failure", ["publication", "input_change"])
def test_publication_failure_cleans_outputs(additive, monkeypatch, failure):
    config, _, _ = additive
    original_link = ps.os.link

    def link(source, destination):
        if str(destination) == config["test_output"]:
            raise OSError("injected publication failure")
        return original_link(source, destination)

    original_render = ps.native_render

    def render(*args):
        result = original_render(*args)
        path = Path(config["base_processed_dir"]) / "warnings.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        return result

    if failure == "publication":
        monkeypatch.setattr(ps.os, "link", link)
        expected = OSError
    else:
        monkeypatch.setattr(ps, "native_render", render)
        expected = ValueError
    with pytest.raises(expected):
        ps.prepare_sft(config, FakeTokenizer())
    assert not Path(config["train_output"]).exists()
    assert not Path(config["test_output"]).exists()
    assert not Path(config["processed_dir"]).exists()


def test_oversized_examples_are_reported_without_truncation(additive):
    config, _, _ = additive
    config["report_sequence_length"] = 1
    result = ps.prepare_sft(config, FakeTokenizer())
    assert result["sequence_lengths"]["above_report_length"] == result["records"]
    warnings = list(read_jsonl(Path(config["processed_dir"]) / "warnings.jsonl"))
    assert len(warnings) == result["records"]
    assert all("sequence_exceeds_report_length" in row["warnings"] for row in warnings)
    samples = list(read_jsonl(Path(config["processed_dir"]) / "rendered_samples.jsonl"))
    assert {row["source"] for row in samples} == {"global_mmlu_ms", "global_mmlu_zh", "seat"}
    assert all("<|content_thinking|>" not in row["rendered"] for row in samples)


def test_mmlu_benchmark_test_supplement(additive):
    config, _, _ = additive
    config["mmlu_test_per_language"] = 8
    result = ps.prepare_sft(config, FakeTokenizer())
    assert result["counts"] == {"train": 95, "test": 33}
    for code in ("ms", "zh"):
        assert result["source_counts"][f"global_mmlu_test_{code}"] == {"test": 8}


def test_mmlu_benchmark_count_rejected(additive):
    config, _, _ = additive
    config["mmlu_test_per_language"] = 9
    with pytest.raises(ValueError, match="count"):
        ps.prepare_sft(config, FakeTokenizer())
    assert not Path(config["test_output"]).exists()
