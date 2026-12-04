"""Offline tests for the external eval prep (fake HF files) and its scoring."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import pytest

from singlish.data import eval_prepare as ep
from singlish.data.grid import allocate
from singlish.data.replay import replay_steps
from singlish.data.replay_prepare import load_config
from singlish.data.schema import validate_sft_example
from singlish.eval.metrics import score_external_eval
from singlish.utils.run import PROJECT_ROOT

CATEGORIES = {"STEM": 30, "Humanities": 20, "Other": 10}


def seat_rows():
    rows = [{"singlish": f"sg {i} " + "lah " * (i % 9), "english": f"en {i} " + "word " * (i % 13)} for i in range(100)]
    rows.append({"singlish": "duplicate sg", "english": rows[0]["english"]})
    return rows


def mmlu_rows(code):
    rows, index = [], 0
    for category, count in CATEGORIES.items():
        for _ in range(count):
            rows.append({"sample_id": f"subj{index % 3}/test/{index}", "subject": f"subj{index % 3}", "subject_category": category,
                         "question": f"[{code}] question {index}", "option_a": "1", "option_b": "2", "option_c": "3", "option_d": "4",
                         "answer": "ABCD"[index % 4], "cultural_sensitivity_label": "CA", "is_annotated": False})
            index += 1
    if code == "ms":
        rows[0]["answer"] = "B" if rows[0]["answer"] != "B" else "C"  # misaligned answer
        rows.pop()  # missing in one language
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def fake_fetch(tmp_path):
    def fetch(dataset_id, filename, revision):
        if "seat" in dataset_id:
            return write_jsonl(tmp_path / "seat.jsonl", seat_rows())
        code = filename.split("/")[0]
        return write_jsonl(tmp_path / f"mmlu_{code}.jsonl", mmlu_rows(code))
    return fetch


def small_config(**seat):
    config = deepcopy(ep.load_eval_config(PROJECT_ROOT / "configs/eval/external_eval_v1.yaml"))
    config["datasets"]["seat"].update({"n_samples": 20, "length_bins": 4, **seat})
    config["datasets"]["global_mmlu"]["n_samples"] = 12
    return config


def test_committed_configs_match_protocol():
    config = ep.load_eval_config(PROJECT_ROOT / "configs/eval/external_eval_v1.yaml")
    seat, mmlu = config["datasets"]["seat"], config["datasets"]["global_mmlu"]
    assert (seat["n_samples"], seat["direction"], seat["reasoning_effort"]) == (600, "en2sg", "none")
    assert (mmlu["n_samples"], sorted(mmlu["languages"]), mmlu["reasoning_effort"], mmlu["split"]) == (250, ["ms", "zh"], "low", "test")
    vllm = load_config(ep.DEFAULT_VLLM)
    assert vllm["sampling"]["temperature"] == 0 and vllm["sampling"]["top_p"] == 1
    for path in ep.prompt_paths(config).values():
        assert (PROJECT_ROOT / path).is_file()


def test_seat_selection_is_stratified_deduplicated_and_deterministic():
    spec = small_config()["datasets"]["seat"]
    records, info = ep.select_seat(seat_rows(), spec, 42)
    assert len(records) == 20 and info["duplicate_english_dropped"] == 1 and info["pool"] == 100
    pools = {int(k): v for k, v in info["pool_by_bin"].items()}
    assert Counter(r["length_bin"] for r in records) == Counter({b: n for b, n in allocate(20, pools).items() if n})
    assert [r["row_index"] for r in records] == sorted(r["row_index"] for r in records)
    assert ep.select_seat(seat_rows(), spec, 42)[0] == records
    assert ep.select_seat(seat_rows(), spec, 7)[0] != records
    with pytest.raises(ValueError, match="shortfall"):
        ep.select_seat(seat_rows(), {**spec, "n_samples": 101}, 42)


def test_mmlu_selection_aligns_languages_and_stratifies():
    spec = small_config()["datasets"]["global_mmlu"]
    tables = {code: {row["sample_id"]: row for row in mmlu_rows(code)} for code in ("ms", "zh")}
    records, info = ep.select_mmlu(tables, spec, 42)
    assert info["dropped_misaligned"] == 1 and info["common_ids"] == 59 and info["pool"] == 58
    assert [r["sample_id"] for r in records["zh"]] == [r["sample_id"] for r in records["ms"]]
    assert info["misaligned_ids"][0] not in info["sample_ids"]
    assert Counter(r["subject_category"] for r in records["zh"]) == Counter(allocate(12, info["pool_by_stratum"]))
    assert all(a["reference"] == b["reference"] for a, b in zip(records["zh"], records["ms"]))
    with pytest.raises(ValueError, match="shortfall"):
        ep.select_mmlu(tables, {**spec, "n_samples": 59}, 42)


def no_fetch(*args):
    raise AssertionError("A published eval set must not be re-pulled.")


def test_eval_set_has_one_folder_per_language_and_is_frozen(tmp_path):
    config = small_config()
    data = tmp_path / "data"
    manifest = ep.build_eval_set(config, data, fake_fetch(tmp_path))
    assert manifest["counts"] == {"seat_en2sg": 20, "gmmlu_ms": 12, "gmmlu_zh": 12}
    root = data / "benchmarks" / "external_eval"
    assert sorted(p.name for p in root.iterdir()) == ["malay", "mandarin", "manifest.json", "singlish"]
    for folder, count in (("singlish", 20), ("mandarin", 12), ("malay", 12)):
        assert sorted(p.name for p in (root / folder).iterdir()) == ["manifest.json", "prompts.jsonl", "samples.jsonl"]
        summary = json.loads((root / folder / "manifest.json").read_text())
        assert summary["count"] == count and summary["seed"] == 42
        assert len((root / folder / "prompts.jsonl").read_text().splitlines()) == count
    ids = {folder: [json.loads(line)["sample_id"] for line in (root / folder / "samples.jsonl").read_text().splitlines()]
           for folder in ("mandarin", "malay")}
    assert ids["mandarin"] == ids["malay"]
    assert ep.build_eval_set(config, data, no_fetch) == manifest
    # Prompts are frozen with the data: a template or sampling change needs a new eval_set_root.
    for changed in (small_config(prompt="prompts/eval/seat_sg2en.jinja"), small_config(n_samples=21)):
        with pytest.raises(ValueError, match="new eval_set_root"):
            ep.build_eval_set(changed, data, no_fetch)
    reasoning = small_config()
    reasoning["datasets"]["seat"]["reasoning_effort"] = "low"
    assert ep.build_eval_set(reasoning, data, no_fetch) == manifest


def test_upload_round_trip_is_verified_idempotent_and_never_overwrites(tmp_path):
    config = small_config()
    ep.build_eval_set(config, tmp_path / "local", fake_fetch(tmp_path))
    files = ep.eval_set_files(ep.eval_set_dir(config, tmp_path / "local"), ep.data_identity(config))
    target = ep.eval_set_dir(config, tmp_path / "volume")
    assert ep.write_eval_set_files(files, target)["counts"]["seat_en2sg"] == 20
    assert ep.write_eval_set_files(files, target)["counts"]["gmmlu_zh"] == 12
    assert {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()} == set(files)
    tampered = dict(files, **{"singlish/prompts.jsonl": b"changed\n"})
    with pytest.raises(ValueError, match="checksum"):
        ep.write_eval_set_files(tampered, tmp_path / "other")
    assert not (tmp_path / "other" / "manifest.json").exists()
    (target / "malay" / "samples.jsonl").write_text("drift")
    with pytest.raises(ValueError, match="different eval set"):
        ep.write_eval_set_files(files, target)


def test_jobs_stream_through_the_unchanged_replay_contract(tmp_path):
    config = small_config()
    data = tmp_path / "data"
    manifest = ep.build_eval_set(config, data, fake_fetch(tmp_path))
    eval_set = ep.load_eval_set(ep.eval_set_dir(config, data), manifest)
    jobs = ep.build_jobs(config, eval_set, num_workers=2)
    assert Counter(job["source_dataset"] for job in jobs) == {"seat_en2sg": 20, "gmmlu_zh": 12, "gmmlu_ms": 12}
    by_sample = {}
    for job in jobs:
        assert job["reasoning_effort"] == ("none" if job["task"] == "translation" else "low")
        if job["task"] == "mcq":
            by_sample.setdefault(job["sample_id"], set()).add(job["shard"])
            assert "A. 1" in job["prompt"] and job["prompt"].count("\n") >= 5
        else:
            assert job["prompt"].endswith(job["verification"]["source_text"])
        assert job["language"] in {"singlish", "mandarin", "malay"}
        steps = replay_steps(job, "fake-model", max_tool_steps=1)
        stage, messages, kwargs = next(steps)
        assert messages == [{"role": "user", "content": job["prompt"]}] and kwargs["tools"] is None
        with pytest.raises(StopIteration) as done:
            steps.send({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "A"}}]})
        validate_sft_example(done.value.value)
    assert all(len(shards) == 1 for shards in by_sample.values())
    # Job prompts are the frozen prompts.jsonl text, not a re-render.
    frozen = [json.loads(line)["prompt"] for line in (ep.eval_set_dir(config, data) / "mandarin" / "prompts.jsonl").read_text().splitlines()]
    assert [job["prompt"] for job in jobs if job["source_dataset"] == "gmmlu_zh"] == frozen
    spike = ep.build_jobs(config, eval_set, num_workers=2, profile="spike")
    assert Counter(job["source_dataset"] for job in spike) == {name: config["spike_per_dataset"] for name in eval_set}


def test_prepare_publishes_verifies_and_pins_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "resolve_model", lambda c, cache: deepcopy(c))
    vllm = load_config(ep.DEFAULT_VLLM)
    data = tmp_path / "data"
    kwargs = {"eval_config": small_config(), "fetch": fake_fetch(tmp_path)}
    # Modal never builds: without an uploaded set, preparation fails before any model download.
    with pytest.raises(FileNotFoundError, match="eval-ext-upload"):
        ep.prepare(data, "prep-0", vllm, eval_config=small_config(), fetch=no_fetch)
    directory = Path(ep.prepare(data, "prep-1", vllm, allow_build=True, **kwargs))
    manifest = ep.verify_preparation(directory, data)
    assert manifest["planned"] == 44 and manifest["max_tool_steps"] == 1
    assert manifest["per_dataset"] == {"gmmlu_ms": 12, "gmmlu_zh": 12, "seat_en2sg": 20}
    assert ep.prepare(data, "prep-1", vllm, **kwargs) == str(directory)
    changed = deepcopy(vllm)
    changed["sampling"]["temperature"] = 0.5
    with pytest.raises(ValueError, match="differs"):
        ep.prepare(data, "prep-1", changed, **kwargs)
    # A second checkpoint reads the same published set (no build) and gets identical prompts.
    other = Path(ep.prepare(data, "prep-2", changed, eval_config=small_config(), fetch=no_fetch))
    assert (other / "prepared_inputs.jsonl").read_bytes() == (directory / "prepared_inputs.jsonl").read_bytes()
    (directory / "prepared_inputs.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="jobs changed"):
        ep.verify_preparation(directory, data)


def candidate(job, content):
    return {"id": job["id"], "messages": [{"role": "user", "content": job["prompt"]}, {"role": "assistant", "content": content}]}


def test_scoring_counts_rejections_as_failures(tmp_path):
    config = small_config()
    manifest = ep.build_eval_set(config, tmp_path / "data", fake_fetch(tmp_path))
    jobs = ep.build_jobs(config, ep.load_eval_set(ep.eval_set_dir(config, tmp_path / "data"), manifest), num_workers=2)
    run = tmp_path / "run"
    run.mkdir()
    write_jsonl(run / "prepared_inputs.jsonl", jobs)
    seat = [job for job in jobs if job["task"] == "translation"]
    zh = [job for job in jobs if job["source_dataset"] == "gmmlu_zh"]
    rejected = [seat[0], zh[0]]
    candidates = [candidate(job, job["verification"]["reference"]) for job in seat[1:]]
    candidates += [candidate(job, job["verification"]["reference"]) for job in zh[1:]]
    candidates += [candidate(job, f"答案是 {job['verification']['reference']}") for job in jobs if job["source_dataset"] == "gmmlu_ms"]
    write_jsonl(run / "candidates.jsonl", candidates)
    write_jsonl(run / "rejected.jsonl", [{"id": job["id"], "kind": "truncated", "reason": "length"} for job in rejected])
    scores = score_external_eval(run, resamples=20)["scores"]
    assert scores["seat_en2sg"]["empty_hypotheses"] == 1 and scores["seat_en2sg"]["rejected"] == {"truncated": 1}
    assert 90 < scores["seat_en2sg"]["chrf"] < 100
    assert scores["gmmlu_zh"]["strict"]["correct"] == 11 and scores["gmmlu_zh"]["strict"]["n"] == 12
    assert scores["gmmlu_ms"]["strict"]["correct"] == 0 and scores["gmmlu_ms"]["lenient"]["correct"] == 12
    (run / "rejected.jsonl").unlink()
    with pytest.raises(ValueError, match="exactly once"):
        score_external_eval(run, resamples=0)


def test_seat_benchmark_export_loads_through_the_screen(tmp_path):
    from singlish.data.decontaminate import load_benchmarks
    result = ep.export_seat_benchmark(small_config(), tmp_path, fake_fetch(tmp_path))
    assert result["rows"] == 101
    (tmp_path / "benchmarks" / "CHECKSUMS").write_text(result["checksums_line"] + "\n")
    references, _ = load_benchmarks(tmp_path / "benchmarks", [result["split"]])
    assert {ref["role"] for ref in references} == {"user", "assistant"} and len(references) == 202
