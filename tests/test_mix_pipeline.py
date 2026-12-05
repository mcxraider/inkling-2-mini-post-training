from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from singlish.data.decontaminate import BenchmarkScreen
from singlish.data.mix import build_dataset, group_records, profile_quotas, quota_key, select_grouped
from singlish.eval.judge import SFTJudge
from singlish.utils.run import PROJECT_ROOT


TAG = "grammar_syntax:particle-free"


def row(index):
    return {"id": f"candidate-{index}", "mix": "singlish", "task": "en2sg", "subtype": "rewrite",
            "messages": [{"role": "user", "content": f"request{index} source{index} context{index}"},
                         {"role": "assistant", "content": f"answer{index} dialect{index} text{index}", "reasoning_content": f"trace{index}"}],
            "reasoning_effort": "low", "source": "synthetic", "length": "short", "register": "light",
            "source_group_id": f"source-{index}", "phenomena": [TAG], "judge_score": 4.5,
            "token_count": 40, "system_prompt": "Private teacher instruction", "verification": {}}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fixture_config(tmp_path, rows):
    write_rows(tmp_path / "candidates.jsonl", rows)
    (tmp_path / "coverage.yaml").write_text(yaml.safe_dump({"features": {"grammar_syntax": {"subfeatures": {
        "particle_free": {"minimum": 300, "items": ["particle-free"]}}}}}))
    return {"experiment": "fixture", "quotas": {"singlish/en2sg/rewrite": 20}, "input_files": ["candidates.jsonl"],
            "coverage": "coverage.yaml", "output_dir": "processed/v2", "filtered_root": "filtered",
            "judge_stability": {"fraction": 0, "max_records": 0},
            "validation_fraction": .05, "refill": {"max_rounds": 2, "candidate_fraction": .25}}


class Tokenizer:
    identity = {"model": "offline-fixture", "revision": "fixed"}

    def __call__(self, record):
        return {"token_count": 40, "assistant_tokens": 20}


def fixture_judge(tmp_path, calls):
    def transport(system, payload):
        calls.append(payload)
        if "taxonomy" in payload:
            return {"phenomena": [TAG], "particle_functions": [], "observed_register": "light",
                    "observed_length": "short", "reason": "Fixture feature evidence."}
        if "match" in payload:
            return {"verdict": "clear", "reason": "Unrelated reference."}
        return {"verdict": "accept", "scores": {key: 4.5 for key in ("semantic", "naturalness", "linguistic", "pragmatics", "instruction")},
                "critical_errors": [], "reason": "Fixture quality evidence.", "confidence": "high"}
    return SFTJudge({"model": "offline-fixture"}, transport=transport, cache_dir=tmp_path / "cache")


def test_profiles_reconcile_to_spec():
    config = yaml.safe_load((PROJECT_ROOT / "configs/data/mix_v1.yaml").read_text())
    for profile, total, sg in (("main", 12000, 7200), ("pilot", 2000, 1200),
                               ("scaling_half", 8400, 3600), ("scaling_double", 19200, 14400), ("singlish_only", 7200, 7200)):
        counts = profile_quotas(config, profile)
        assert sum(counts.values()) == total
        assert sum(v for k, v in counts.items() if k.startswith("singlish/")) == sg


def test_mix_v3_drops_singlish_safety_rewrite_quota_only():
    old = yaml.safe_load((PROJECT_ROOT / "configs/data/mix_v1.yaml").read_text())
    new = yaml.safe_load((PROJECT_ROOT / "configs/data/mix_v3.yaml").read_text())
    assert new["quotas"] == {k: v for k, v in old["quotas"].items() if k != "safety/harmful_singlish"}
    assert new["output_dir"] != old["output_dir"] and new["experiment"] == "mix_v3"
    assert sum(profile_quotas(new, "main").values()) == 11950


def test_grouped_selection_exact_counts_determinism_and_contrast_isolation():
    rows = [row(i) for i in range(24)]
    rows[0]["source_group_id"] = rows[1]["source_group_id"] = "shared"
    rows[1]["contrast_group_id"] = rows[2]["contrast_group_id"] = "contrast"
    quotas = {"singlish/en2sg/rewrite": 20}
    chosen, report = select_grouped(rows, quotas)
    assert report["status"] == "complete" and len(chosen) == 20
    assert Counter(r["split"] for r in chosen) == {"train": 19, "val": 1}
    assert chosen == select_grouped(list(reversed(rows)), quotas)[0]
    assert len({r["split"] for r in chosen if r["id"] in {"candidate-0", "candidate-1", "candidate-2"}}) <= 1


def test_transitive_links_survive_removed_duplicate_bridge():
    groups = group_records([row(0), row(2)], [["candidate-0", "removed"], ["removed", "candidate-2"]])
    assert len(groups) == 1


def test_source_split_hints_can_block_release_without_splitting_group():
    rows = [dict(row(i), source_group_id="one-group") for i in range(20)]
    chosen, report = select_grouped(rows, {"singlish/en2sg/rewrite": 20})
    assert chosen == [] and report["reason"] == "grouped_selection_infeasible_or_timed_out"


def test_end_to_end_release_resume_and_manual_edits_invalidate_decisions(tmp_path):
    config = fixture_config(tmp_path, [row(i) for i in range(22)])
    calls = []
    judge = fixture_judge(tmp_path, calls)
    screen = BenchmarkScreen(["Completely unrelated frozen benchmark reference."])
    result = build_dataset(config, root=tmp_path, run_id="offline", judge=judge, screen=screen, tokenizer=Tokenizer())
    assert result["status"] == "complete" and result["retained"] == 20
    train = [json.loads(line) for line in (tmp_path / "processed/v2/train.jsonl").read_text().splitlines()]
    val = [json.loads(line) for line in (tmp_path / "processed/v2/val.jsonl").read_text().splitlines()]
    assert len(train) == 19 and len(val) == 1
    assert all("system_prompt" not in r and "verification" not in r for r in train + val)
    assert all(r["messages"][-1]["reasoning_content"].startswith("trace") for r in train + val)
    count = len(calls)
    assert build_dataset(config, root=tmp_path, run_id="offline", judge=judge, screen=screen, tokenizer=Tokenizer())["status"] == "complete"
    assert len(calls) == count
    rows = [row(i) for i in range(22)]
    rows[0]["messages"][-1]["content"] = "A manually corrected target."
    write_rows(tmp_path / "candidates.jsonl", rows)
    with pytest.raises(ValueError, match="new --run-id"):
        build_dataset(config, root=tmp_path, run_id="offline", judge=judge, screen=screen, tokenizer=Tokenizer())


def test_quota_shortfall_writes_report_but_no_release(tmp_path):
    config = fixture_config(tmp_path, [row(0)])
    report = build_dataset(config, root=tmp_path, run_id="short", judge=fixture_judge(tmp_path, []),
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer())
    assert report["status"] == "incomplete" and report["selection"]["deficits"] == {"singlish/en2sg/rewrite": 19}
    assert not (tmp_path / "processed/v2").exists()
    assert (tmp_path / "filtered/short/report.json").exists()


def test_refill_is_rechecked_and_capped(tmp_path):
    config = fixture_config(tmp_path, [row(i) for i in range(16)])
    calls = []
    def refill(request):
        assert request["max_candidates"] == 4
        return [row(i) for i in range(16, 20)]
    report = build_dataset(config, root=tmp_path, run_id="refill", judge=fixture_judge(tmp_path, calls),
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer(), refill=refill)
    assert report["status"] == "complete" and report["refill_candidates"] == report["refill_limit"] == 4
    assert len(calls) == 40  # Quality plus independent feature annotation for all 20.


def test_bad_native_render_never_reaches_judge(tmp_path):
    config = fixture_config(tmp_path, [row(0)])
    calls = []
    def broken(_):
        raise ValueError("Reasoning omitted by template.")
    report = build_dataset(config, root=tmp_path, run_id="bad-template", judge=fixture_judge(tmp_path, calls),
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=broken)
    assert report["status"] == "incomplete" and calls == []


def test_mid_build_resume_reuses_cached_judgements(tmp_path):
    config = fixture_config(tmp_path, [row(i) for i in range(20)])
    calls = []
    judge = fixture_judge(tmp_path, calls)
    real = judge.annotate
    def interrupted(record, inventory):
        if record["id"] == "candidate-4":
            raise RuntimeError("Interrupted fixture run.")
        return real(record, inventory)
    judge.annotate = interrupted
    screen = BenchmarkScreen(["Unrelated frozen reference."])
    with pytest.raises(RuntimeError, match="Interrupted"):
        build_dataset(config, root=tmp_path, run_id="resume", judge=judge, screen=screen, tokenizer=Tokenizer())
    judge.annotate = real
    assert build_dataset(config, root=tmp_path, run_id="resume", judge=judge, screen=screen, tokenizer=Tokenizer())["status"] == "complete"
    assert len(calls) == 40


def test_retained_neighbours_obey_translation_and_direction_mix():
    rows = []
    for index, subtype in enumerate(["chat"] * 20 + ["en_to_target"] * 10 + ["target_to_en"] * 10 + ["comprehension"] * 5):
        rows.append(dict(row(index), mix="neighbour", language="Malay", subtype=subtype,
                         judge_score=5 if subtype == "chat" else 4))
    chosen, report = select_grouped(rows, {"neighbour/Malay": 20})
    assert report["status"] == "complete"
    assert Counter(r["subtype"] for r in chosen) == {"en_to_target": 7, "target_to_en": 7, "chat": 3, "comprehension": 3}
    _, shortfall = select_grouped(rows[:20], {"neighbour/Malay": 20})
    assert shortfall["deficits"]["neighbour/Malay/en_to_target"] == 7


def test_secret_config_is_not_copied_into_release_artifacts(tmp_path):
    config = fixture_config(tmp_path, [row(i) for i in range(20)])
    config["judge"] = {"api_key": "fixture-secret-do-not-persist"}
    build_dataset(config, root=tmp_path, run_id="secret", judge=fixture_judge(tmp_path, []),
                  screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer())
    assert "fixture-secret-do-not-persist" not in (tmp_path / "filtered/secret/identity.json").read_text()
    assert "fixture-secret-do-not-persist" not in (tmp_path / "processed/v2/manifest.json").read_text()


def test_refill_excludes_rejected_sources_from_generation_manifest(tmp_path):
    config = fixture_config(tmp_path, [dict(row(i), source_id=f"source-{i}") for i in range(16)])
    (tmp_path / "manifest.json").write_text(json.dumps({"jobs": [{"id": "rejected", "source_id": "source-rejected"}]}))
    def refill(request):
        assert "source-rejected" in request["excluded_source_ids"]
        return []
    report = build_dataset(config, root=tmp_path, run_id="exclusions", judge=fixture_judge(tmp_path, []),
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer(), refill=refill)
    assert report["status"] == "incomplete"


def test_malformed_messages_are_logged_before_exact_hashing(tmp_path):
    config = fixture_config(tmp_path, [{"id": "malformed", "messages": ["not-a-message"]}])
    calls = []
    result = build_dataset(config, root=tmp_path, run_id="malformed", judge=fixture_judge(tmp_path, calls),
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer())
    assert result["status"] == "incomplete" and calls == []
    assert result["verdicts"] == {"reject": 1}


def test_repeat_audit_disagreement_removes_suspicious_candidate(tmp_path):
    config = fixture_config(tmp_path, [row(i) for i in range(22)])
    config["judge_stability"] = {"fraction": .01, "max_records": 20}
    judge = fixture_judge(tmp_path, [])
    original = judge.quality
    def quality(record, warnings=(), verification=None, *, repeat=0):
        if repeat:
            return {"verdict": "reject", "weighted_score": 2, "reason": "Independent repeat found an error."}
        return original(record, warnings, verification)
    judge.quality = quality
    report = build_dataset(config, root=tmp_path, run_id="stability", judge=judge,
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer())
    assert report["status"] == "complete"
    assert report["judge_stability"] == {"sampled": 1, "agreements": 0}
    assert report["quality_accepted"] == 21


def test_embedding_settings_and_vectors_are_audited_and_invalidate_resume(tmp_path):
    from singlish.data.similarity import SimilarityDiagnostics
    config = fixture_config(tmp_path, [row(i) for i in range(22)])
    config["embedding"] = {"provider": "openai", "contamination_threshold": .90}
    class Encoder:
        identity = {"provider": "openai", "model": "text-embedding-3-small", "dimensions": 1536}

        def encode(self, texts):
            return [[float(i == j) for j in range(len(texts))] for i in range(len(texts))]

        def report(self):
            return {"identity": self.identity, "vectors": {"fixture-key": {"checksum": "fixture-checksum", "model": "text-embedding-3-small"}},
                    "usage": {"requests": 1}, "requests": [], "returned_models": ["text-embedding-3-small"]}
    encoder = Encoder()
    screen = BenchmarkScreen(["Unrelated frozen reference."])
    screen.diagnostics = SimilarityDiagnostics()
    judge = fixture_judge(tmp_path, [])
    result = build_dataset(config, root=tmp_path, run_id="embedded", judge=judge, screen=screen, tokenizer=Tokenizer(), encoder=encoder)
    assert result["status"] == "complete"
    audit = tmp_path / "filtered/embedded"
    report = json.loads((audit / "embeddings.json").read_text())
    assert report["vectors"]["fixture-key"]["checksum"] == "fixture-checksum"
    manifest = json.loads((tmp_path / "processed/v2/manifest.json").read_text())
    assert manifest["identity"]["embedding"] == encoder.identity
    assert manifest["embedding"]["vectors_sha256"]
    assert json.loads((audit / "similarity.json").read_text())["contamination"]["threshold"] == .90
    config["deduplication"] = {"fuzzy_threshold": .93}
    with pytest.raises(ValueError, match="new --run-id"):
        build_dataset(config, root=tmp_path, run_id="embedded", judge=judge, screen=screen, tokenizer=Tokenizer(), encoder=encoder)
    judge.close()


def test_exact_fuzzy_build_audits_without_semantic_calls(tmp_path):
    rows = [row(i) for i in range(22)]
    text = " ".join(f"word{i}" for i in range(180))
    rows[0]["messages"][0]["content"] = text
    rows[20]["messages"] = deepcopy(rows[0]["messages"])
    rows[20]["messages"][-1]["content"] += "."
    rows[21]["messages"] = deepcopy(rows[0]["messages"])
    rows[21]["source_group_id"] = rows[2]["source_group_id"]
    rows[21]["split_group_hint"] = "train"
    config = fixture_config(tmp_path, rows)
    calls = []
    judge = fixture_judge(tmp_path, calls)
    class ForbiddenEncoder:
        identity = {"fixture": "must-not-encode-for-dedup"}

        def encode(self, texts):
            pytest.fail("Deduplication attempted semantic retrieval")
    report = build_dataset(config, root=tmp_path, run_id="lexical", judge=judge,
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer(),
                           encoder=ForbiddenEncoder())
    assert report["status"] == "complete"
    assert not any("a" in call for call in calls)
    audit = tmp_path / "filtered/lexical"
    logs = [json.loads(line) for line in (audit / "deduplication.jsonl").read_text().splitlines()]
    assert [item["stage"] for item in logs] == ["exact", "fuzzy"]
    assert all(item["score"] >= .91 and item["left_record"] and item["right_record"] for item in logs)
    assert all(item["run_id"] == "lexical" and item["round"] == 0 for item in logs)
    exports = [json.loads(line) for split in ("train", "val")
               for line in (tmp_path / f"processed/v2/{split}.jsonl").read_text().splitlines()]
    assert {item["split"] for item in exports if item["id"] in {"candidate-0", "candidate-2"}} == {"train"}
    assert (audit / "deduplication-round-0.jsonl").read_bytes() == (audit / "deduplication.jsonl").read_bytes()
    judge.close()


def test_refill_preserves_round_audit_history(tmp_path):
    rows = [row(i) for i in range(16)]
    rows[0]["messages"][0]["content"] = " ".join(f"word{i}" for i in range(180))
    config = fixture_config(tmp_path, rows)
    def refill(request):
        fresh = [row(i) for i in range(16, 20)]
        fresh[-1]["messages"] = deepcopy(rows[0]["messages"])
        fresh[-1]["messages"][-1]["content"] += "."
        return fresh
    judge = fixture_judge(tmp_path, [])
    report = build_dataset(config, root=tmp_path, run_id="refill-audits", judge=judge,
                           screen=BenchmarkScreen(["Unrelated frozen reference."]), tokenizer=Tokenizer(), refill=refill)
    assert report["status"] == "incomplete" and report["retained"] == 0
    audit = tmp_path / "filtered/refill-audits"
    assert (audit / "deduplication-round-0.jsonl").read_text() == ""
    logs = [json.loads(line) for line in (audit / "deduplication-round-1.jsonl").read_text().splitlines()]
    assert len(logs) == 1 and logs[0]["stage"] == "fuzzy" and logs[0]["round"] == 1
    assert logs[0]["removed_id"] == "candidate-19"
    assert (audit / "deduplication.jsonl").read_bytes() == (audit / "deduplication-round-1.jsonl").read_bytes()
    judge.close()


@pytest.mark.parametrize("target", ["positions", "inventory"])
def test_released_mix_checks_datatrove_artifacts(tmp_path, target):
    config = fixture_config(tmp_path, [row(i) for i in range(22)])
    judge = fixture_judge(tmp_path, [])
    screen = BenchmarkScreen(["Unrelated frozen reference."])
    kwargs = {"root": tmp_path, "run_id": "artifacts", "judge": judge, "screen": screen, "tokenizer": Tokenizer()}
    assert build_dataset(config, **kwargs)["status"] == "complete"
    manifest = json.loads((tmp_path / "processed/v2/manifest.json").read_text())
    assert manifest["identity"]["deduplication"]["datatrove"] == "0.10.1"
    assert manifest["deduplication_artifacts_sha256"]
    directory = tmp_path / "filtered/artifacts"
    path = directory / ("deduplication-artifacts.json" if target == "inventory" else "intermediate/early-exact/positions.jsonl")
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="[Aa]rtifact.*checksum mismatch"):
        build_dataset(config, **kwargs)
