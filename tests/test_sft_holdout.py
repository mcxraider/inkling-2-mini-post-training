from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import yaml

from singlish.data import eval_prepare as ep, sft_holdout as sh
from singlish.eval import multilingual_bench as mb
from singlish.eval import bench_combine as bc
from test_multilingual_bench import env, args, infer, judge, FakeResponses, FakeClient, answer_a, answer_b, response


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(mb.encode_jsonl(rows))


@pytest.fixture
def holdout(env, monkeypatch):
    root = env.tmp
    shutil.copytree(mb.PROJECT_ROOT / "prompts", root / "prompts")
    seat_config = deepcopy(env.config)
    seat_config.update(splits={s: {"seat": 10, "global_mmlu": 6} for s in ("dev", "test")},
                       exposure={"eval_sets": ["benchmarks/external_eval"], "run_roots": ["out"]})
    seat_path = root / "seat.yaml"
    seat_path.write_text(yaml.safe_dump(seat_config))
    rows = ep.load_eval_set(env.set_dir, env.manifest)
    for split in ("dev", "test"):
        ep.publish_eval_set(ep.select_eval_split(seat_config, split), root / "data", rows["seat_en2sg"],
                            env.manifest["seat"], {k.removeprefix("gmmlu_"): v for k, v in rows.items() if k != "seat_en2sg"},
                            env.manifest["global_mmlu"], env.manifest["source_sha256"], root)
    config = sh.load_config(mb.PROJECT_ROOT / "configs/eval/sft_holdout_v1.yaml")
    config["seat_config"] = "seat.yaml"
    config_path = root / "holdout.yaml"
    config_path.write_text(yaml.safe_dump(config))
    texts = ["Training source", "Mei: Hello, café!\nDaniel: Meet at 3?", "Second unique source",
             "TRAINING   SOURCE", "Mei: Hello, café!\nDaniel: Meet at 3?", rows["seat_en2sg"][0]["source_text"],
             "Explain this", "Reverse this"]
    assignments, cleaned = [], []
    pool = yaml.safe_load((root / config["user_pool"]).read_text())
    for i, text in enumerate(texts):
        provenance = {"id": f"id-{i}", "mix": "singlish", "task": "en2sg" if i < 6 else ("comprehension" if i == 6 else "sg2en"),
                      "subtype": "rewrite", "register": "light", "prompt_templates": {"user": i % 5},
                      "source_generation": {"text": text}}
        prompt = sh.Environment(undefined=sh.StrictUndefined).from_string(pool["user"][i % 5]).render(content=text, register="light").strip()
        cleaned.append({"messages": [{"role": "user", "content": prompt},
                                     {"role": "assistant", "content": f"Café lah, {i}!\nCan or not?", "reasoning_content": "PRIVATE REASONING"}]})
        assignments.append({"id": provenance["id"], "row": i + 1, "split": "train" if i == 0 else "test", "provenance": provenance})
    processed = root / config["processed_dir"]
    write_rows(processed / "assignments.jsonl", assignments)
    write_rows(processed / "cleaned.jsonl", cleaned)
    write_rows(root / "data/processed/source/groups.jsonl", [])
    for split in ("train", "test"):
        write_rows(root / config[f"{split}_input"], [c for a, c in zip(assignments, cleaned) if a["split"] == split])
    state = SimpleNamespace(root=root, config=config, config_path=config_path, env=env, processed=processed,
                            directory=root / config["eval_set_root"])
    refresh_manifest(state)
    monkeypatch.setattr(mb, "PROJECT_ROOT", root)
    return state


def refresh_manifest(h):
    manifest = {"status": "complete", "config": {"input": "data/processed/source/input.jsonl"},
                "counts": {"train": 1, "test": 7},
                "files": {n: mb.sha256_file(h.processed / n) for n in ("assignments.jsonl", "cleaned.jsonl")},
                "split_files": {h.config[f"{s}_input"]: mb.sha256_file(h.root / h.config[f"{s}_input"]) for s in ("train", "test")},
                "groups_sha256": mb.sha256_file(h.root / "data/processed/source/groups.jsonl")}
    mb.write_json(h.processed / "manifest.json", manifest)


def test_prepare_filters_preserves_text_and_publishes_deterministically(holdout):
    h = holdout
    manifest = sh.prepare(h.config, h.root)
    assert manifest["selection"] == {"test": 7, "eligible": 5, "excluded": 3, "accepted": 2}
    samples = list(mb.read_jsonl(h.directory / "singlish/samples.jsonl"))
    prompts = list(mb.read_jsonl(h.directory / "singlish/prompts.jsonl"))
    assert [r["sample_id"] for r in samples] == ["sft_holdout:id-1", "sft_holdout:id-2"]
    assert samples[0]["source_text"] == "Mei: Hello, café!\nDaniel: Meet at 3?"
    assert samples[0]["reference"] == "Café lah, 1!\nCan or not?"
    assert "PRIVATE REASONING" not in json.dumps(prompts)
    assert "light Singlish" not in prompts[0]["prompt"]
    before = {p: p.read_bytes() for p in h.directory.rglob("*") if p.is_file()}
    assert sh.prepare(h.config, h.root) == manifest
    assert all(p.read_bytes() == data for p, data in before.items())
    assert "sft_holdout_v1/test/singlish/samples.jsonl" in (h.root / "data/benchmarks/CHECKSUMS").read_text()


@pytest.mark.parametrize("mutation", ["checksum", "alignment", "missing_source", "template", "id", "groups", "source_group_id", "contrast_group_id", "duplicate_group_id"])
def test_prepare_rejects_invalid_inputs(holdout, mutation):
    h = holdout
    assignments = list(mb.read_jsonl(h.processed / "assignments.jsonl"))
    if mutation == "checksum":
        (h.processed / "cleaned.jsonl").write_text("corrupt")
    elif mutation == "alignment":
        assignments[1]["row"] = 4
    elif mutation == "missing_source":
        assignments[1]["provenance"]["source_generation"] = {}
    elif mutation == "template":
        assignments[1]["provenance"]["prompt_templates"]["user"] = 99
    elif mutation == "id":
        assignments[1]["id"] = assignments[0]["id"]
    elif mutation == "groups":
        write_rows(h.root / "data/processed/source/groups.jsonl", [{"ids": ["id-0", "id-1"]}])
    else:
        assignments[0]["provenance"][mutation] = "shared-group"
        assignments[1]["provenance"][mutation] = "shared-group"
    if mutation != "checksum":
        write_rows(h.processed / "assignments.jsonl", assignments)
        refresh_manifest(h)
    with pytest.raises(ValueError):
        sh.prepare(h.config, h.root)
    assert not h.directory.exists()


def test_prepare_and_loader_reject_changed_release(holdout):
    h = holdout
    sh.prepare(h.config, h.root)
    changed = {**h.config, "seed": 43}
    with pytest.raises(ValueError, match="identity changed"):
        sh.prepare(changed, h.root)
    (h.directory / "singlish/prompts.jsonl").write_text("changed")
    with pytest.raises(RuntimeError, match="checksum"):
        sh.verify(h.directory, h.config, h.root)


def supplement_cfg(h):
    cfg = deepcopy(h.env.cfg)
    cfg["eval_set"] = {"kind": "sft_holdout", "config": str(h.config_path), "split": "test"}
    return cfg


def test_loader_inference_judge_resume_and_combination(holdout, monkeypatch):
    pytest.importorskip("pandas")
    h = holdout
    sh.prepare(h.config, h.root)
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "gpt-6.1-sol")
    monkeypatch.delenv("OPENAI_JUDGE_BASE_URL", raising=False)
    infer(h.env, "--run-id", "base")
    judge(h.env, run_id="base")
    mb.run_score(args("score", "--run-id", "base"), h.env.cfg)
    base_directory = h.root / "out/base"
    before = {p: p.read_bytes() for p in base_directory.rglob("*") if p.is_file()}
    cfg = supplement_cfg(h)
    cfg["baseline"] = {"run_id": "base", "judge_id": cfg["judge"]["prompt_cache_key"]}
    ctx = mb.build_context(cfg, "supplement")
    jobs = mb.plan_jobs(ctx)
    assert len(jobs) == 4 and {j.effort for j in jobs} == {"none"}
    assert set(ctx.samples) == {("seat", "en2sg")}
    clients = {"inkling_2_mini": FakeClient(answer_a), "kimi_k3": FakeClient(answer_b)}
    a = args("infer", "--run-id", "supplement")
    mb.run_infer(a, cfg, h.config_path, clients=clients)
    assert sum(len(c.calls) for c in clients.values()) == 4
    assert all(c["reasoning_effort"] == "none" for client in clients.values() for c in client.calls)
    empty_clients = {k: FakeClient(answer_a) for k in clients}
    mb.run_infer(a, cfg, h.config_path, clients=empty_clients)
    assert all(not c.calls for c in empty_clients.values())
    j = args("judge", "--run-id", "supplement")
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "different-judge")
    blocked_client = FakeResponses()
    with pytest.raises(ValueError, match="baseline grading contract"):
        mb.run_judge(j, cfg, client=blocked_client)
    assert blocked_client.calls == []
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "gpt-6.1-sol")
    mb.run_judge(j, cfg, client=FakeResponses())
    resumed = FakeResponses()
    mb.run_judge(j, cfg, client=resumed)
    assert resumed.calls == []
    mb.run_score(args("score", "--run-id", "supplement"), cfg)
    monkeypatch.setattr(mb, "make_clients", lambda *a, **k: pytest.fail("Offline combine called provider"))
    monkeypatch.setattr(mb, "judge_settings", lambda *a: pytest.fail("Offline combine resolved judge environment"))
    monkeypatch.delenv("KIMI_BASE_URL")
    combine_args = SimpleNamespace(base_run="base", supplement_run="supplement", report_id="combined")
    report = bc.combine_runs(combine_args, cfg)
    result = json.loads((report.parent / "summary.json").read_text())
    assert result["baseline"] == json.loads((base_directory / "scores" / mb.SCORING_VERSION / "summary.json").read_text())
    assert all(p.read_bytes() == data for p, data in before.items())
    assert "SFT translation holdout" in report.read_text()
    assert "synthetic distillation" in report.read_text()
    rows = list(mb.read_jsonl(report.parent / "per_sample.jsonl"))
    assert {r["suite"] for r in rows} == {"seat", "sft_holdout", "global_mmlu_zh", "global_mmlu_ms"}
    assert {r["source_run_id"] for r in rows} == {"base", "supplement"}
    assert bc.combine_runs(combine_args, cfg) == report
    judge_dir = h.root / "out/supplement/judge" / cfg["judge"]["prompt_cache_key"]
    grade_path = judge_dir / "judgments.jsonl"
    original_grades = grade_path.read_bytes()
    grades = list(mb.read_jsonl(grade_path))
    grades[0]["reference"] = "wrong reference"
    write_rows(grade_path, grades)
    with pytest.raises(ValueError, match="frozen source and reference"):
        bc.combine_runs(combine_args, cfg)
    grade_path.write_bytes(original_grades)
    judge_manifest = judge_dir / "manifest.json"
    original_manifest = judge_manifest.read_bytes()
    wrong_contract = json.loads(original_manifest)
    wrong_contract["judge"]["model_id"] = "different-judge"
    mb.write_json(judge_manifest, wrong_contract)
    with pytest.raises(ValueError, match="matching current grading contract"):
        bc.combine_runs(combine_args, cfg)
    judge_manifest.write_bytes(original_manifest)
    changed = h.root / "out/supplement/scores" / mb.SCORING_VERSION / "summary.json"
    bad = json.loads(changed.read_text())
    bad["coverage"]["seat/en2sg/inkling_2_mini"]["expected"] = 999
    mb.write_json(changed, bad)
    with pytest.raises(ValueError, match="stale or changed"):
        bc.combine_runs(combine_args, cfg)


def test_provider_and_effort_mismatches_fail_before_dispatch(holdout, monkeypatch):
    h = holdout
    sh.prepare(h.config, h.root)
    infer(h.env, "--run-id", "base")
    cfg = supplement_cfg(h)
    cfg["baseline"] = {"run_id": "base", "judge_id": "unused"}
    for field in ("model", "generation", "effort"):
        changed = deepcopy(cfg)
        if field == "model":
            changed["models"]["inkling_2_mini"]["model_id"] = "different-model"
        elif field == "generation":
            changed["generation"]["max_tokens"] += 1
        else:
            changed["models"]["inkling_2_mini"]["reasoning_effort"] = "low"
        with pytest.raises(ValueError, match="differs from the baseline"):
            mb.run_infer(args("infer", "--run-id", "blocked"), changed, h.config_path, clients={})
        assert not (h.root / "out/blocked").exists()
    monkeypatch.setenv("KIMI_MODEL", "changed-model")
    with pytest.raises(ValueError, match="differs from the baseline"):
        mb.run_infer(args("infer", "--run-id", "blocked"), cfg, h.config_path, clients={})


def test_partial_holdout_exposes_missing_models_and_truncation(holdout):
    h = holdout
    sh.prepare(h.config, h.root)
    cfg = supplement_cfg(h)
    client = FakeClient(lambda *a: response("Partial translation", finish="length"))
    mb.run_infer(args("infer", "--run-id", "partial", "--models", "inkling_2_mini", "--limit", "1"), cfg,
                 h.config_path, clients={"inkling_2_mini": client})
    summary = mb.run_score(args("score", "--run-id", "partial", "--bootstrap", "10"), cfg)
    assert summary["coverage"]["seat/en2sg/kimi_k3"] == {"expected": 2, "scored": 0}
    assert summary["coverage"]["seat/en2sg/inkling_2_mini"] == {"expected": 2, "scored": 1}
    assert "kimi_k3" not in summary["seat"]["en2sg"]["models"]
    per = list(mb.read_jsonl(h.root / "out/partial/scores" / mb.SCORING_VERSION / "per_sample.jsonl"))
    assert per[0]["status"] == "truncated"
