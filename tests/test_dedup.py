import json

import pytest

from singlish.data import dedup
from singlish.data.dedup_cli import main, run
from singlish.utils.io import read_jsonl


def record(key, text=None, **extra):
    return {"id": key, "messages": [
        {"role": "user", "content": text or " ".join(f"word{i}" for i in range(180))},
        {"role": "assistant", "content": "Can lah."}], **extra}


def write_input(tmp_path, rows):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_real_lsh_fuzzy_removal_and_full_audit():
    a, b = record("a"), record("b", judge_score=5)
    b["messages"][-1]["content"] = "Can leh."
    kept, logs, links = dedup.deduplicate([a, b])
    assert [row["id"] for row in kept] == ["b"]
    assert logs[0]["left_record"] == b and logs[0]["right_record"] == a
    assert logs[0]["stage"] == "fuzzy" and logs[0]["action"] == "remove"
    assert logs[0]["score"] >= .91 and logs[0]["threshold"] == .91
    assert links == [["b", "a"]]


@pytest.mark.parametrize("intersection,removed", [(90, False), (91, True), (92, True)])
def test_fuzzy_threshold_is_inclusive(monkeypatch, intersection, removed):
    a, b = record("a"), record("b")
    monkeypatch.setattr(dedup, "shingles", lambda row, n_grams=5: set(range(100 if row["id"] == "a" else intersection)))
    kept, logs, _ = dedup.fuzzy_deduplicate([a, b])
    assert (len(kept) == 1) == removed
    if removed:
        assert logs[0]["score"] == intersection / 100


def test_exact_ranking_and_determinism():
    rows = [record("c"), record("a"), record("b", judge_score=5)]
    expected = dedup.exact_deduplicate(rows)
    assert expected == dedup.exact_deduplicate(reversed(rows))
    kept, logs, _ = expected
    assert [row["id"] for row in kept] == ["b"]
    assert all(item["kept_id"] == "b" and item["score"] == 1.0 and item["content_hash"] for item in logs)
    rows[0]["messages"][-1]["content"] = "Changed after auditing"
    assert logs[-1]["right_record"]["messages"][-1]["content"] == "Can lah."


@pytest.mark.parametrize("field", ["contrast", "system", "tools", "tool_arguments", "tool_results"])
def test_fuzzy_protections(field):
    a, b = record("a"), record("b")
    b["messages"][-1]["content"] = "Can leh."
    if field == "contrast":
        a["contrast_group_id"] = b["contrast_group_id"] = "group"
    elif field == "system":
        for row in (a, b):
            row["messages"].insert(0, {"role": "system", "content": row["id"]})
    elif field == "tools":
        b["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
    elif field == "tool_arguments":
        for row in (a, b):
            row["messages"][-1]["tool_calls"] = [{"id": "x", "function": {"name": "lookup", "arguments": {"id": row["id"]}}}]
    else:
        a["messages"].insert(1, {"role": "tool", "content": "one", "tool_call_id": "x"})
        b["messages"].insert(1, {"role": "tool", "content": "two", "tool_call_id": "x"})
    kept, logs, links = dedup.fuzzy_deduplicate([a, b])
    assert len(kept) == 2 and logs[0]["action"] == "retain"
    assert bool(links) == (field == "contrast")


def test_no_transitive_removal(monkeypatch):
    monkeypatch.setattr(dedup, "candidate_pairs", lambda *args, **kwargs: [(0, 1, {"jaccard": .95}), (1, 2, {"jaccard": .96})])
    kept, logs, _ = dedup.fuzzy_deduplicate([record("c"), record("b"), record("a")])
    assert [row["id"] for row in kept] == ["a", "c"]
    assert logs[0]["kept_id"] == "a" and logs[0]["removed_id"] == "b"


def test_empty_and_short_text():
    assert dedup.candidate_pairs([{"id": "a", "messages": []}, {"id": "b", "messages": []}]) == []
    assert dedup.shingles({"messages": [{"role": "user", "content": "Hi"}]}) == set()
    assert dedup.minhash_signature({"a", "b"}) == dedup.minhash_signature({"b", "a"})


@pytest.mark.parametrize("value", [True, 0, -1, 1.01, float("nan"), "0.91"])
def test_bad_thresholds(value):
    with pytest.raises(ValueError):
        dedup.fuzzy_deduplicate([], fuzzy_threshold=value)


def test_standalone_chaining_identity_and_audits(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    a, b, c = record("a"), record("b"), record("c")
    c["messages"][-1]["content"] = "Can leh."
    path = write_input(tmp_path, [c, b, a])
    exact, fuzzy, all_stages = (tmp_path / name for name in ("exact", "fuzzy", "all"))
    checked = run("exact", [path], exact, None, check=True)
    assert checked["status"] == "checked" and not exact.exists()
    result = run("exact", [path], exact, None)
    assert run("exact", [path], exact, None) == result
    run("fuzzy", [exact], fuzzy, None)
    run("all", [path], all_stages, None)
    assert list(read_jsonl(fuzzy / "survivors.jsonl")) == list(read_jsonl(all_stages / "survivors.jsonl"))
    logs = list(read_jsonl(fuzzy / "decisions.jsonl"))
    assert [item["stage"] for item in logs] == ["exact", "fuzzy"]
    assert [item["run_id"] for item in logs] == ["exact", "fuzzy"]
    assert len(list(read_jsonl(fuzzy / "groups.jsonl"))) == 2
    with pytest.raises(ValueError, match="different inputs/settings"):
        run("fuzzy", [path], exact, None)
    (exact / "decisions.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        run("fuzzy", [exact], tmp_path / "bad", None)


def test_cli_offline_check_and_conflicting_ids(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("experiment: offline\ndeduplication:\n  fuzzy_threshold: 0.91\n")
    path = write_input(tmp_path, [record("a")])
    output = tmp_path / "output"
    args = ["--stage", "all", "--config", str(config), "--input", str(path), "--output-dir", str(output)]
    assert main(args + ["--check"]) == 0 and not output.exists()
    assert main(args) == 0
    write_input(tmp_path, [record("a"), record("a", "Different")])
    with pytest.raises(ValueError, match="Conflicting content"):
        run("all", [path], tmp_path / "conflict", None)


def test_indexed_shard_checksum_is_verified(tmp_path):
    from singlish.data.shards import write_shards
    directory = tmp_path / "candidates"
    directory.mkdir()
    write_shards(directory, [json.dumps(record("a")) + "\n"])
    shard = directory / "part-00000.jsonl"
    shard.write_text(json.dumps(record("b")) + "\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        run("exact", [shard], tmp_path / "out", None)


def test_metadata_links_survive_a_removed_source_bridge():
    from singlish.data.mix import group_records
    a = record("a")
    b = record("b", source_group_id="shared")
    c = record("c", "Entirely different text", source_group_id="shared")
    kept, _, links = dedup.deduplicate([a, b, c])
    assert {item["id"] for item in kept} == {"a", "c"}
    assert len(group_records(kept, links)) == 1


def test_output_block_alone_is_not_fuzzy_content():
    from singlish.data.answer_format import OUTPUT_BLOCK
    rows = [{"id": key, "messages": [{"role": "user", "content": OUTPUT_BLOCK}]} for key in ("a", "b")]
    assert dedup.candidate_pairs(rows) == []


def test_contrast_protection_survives_exact_stage_chaining(tmp_path):
    a, b, c = record("a"), record("b", contrast_group_id="g"), record("c", contrast_group_id="g")
    c["messages"][-1]["content"] = "Can leh."
    path = write_input(tmp_path, [a, b, c])
    exact, fuzzy = tmp_path / "exact", tmp_path / "fuzzy"
    run("exact", [path], exact, None)
    run("fuzzy", [exact], fuzzy, None)
    kept = list(read_jsonl(fuzzy / "survivors.jsonl"))
    assert {item["id"] for item in kept} == {"a", "c"}
    assert "g" in kept[0]["contrast_group_ids"]
    assert list(read_jsonl(fuzzy / "decisions.jsonl"))[-1]["reason"] == "protected_contrast"


def test_fuzzy_survivor_inherits_contrast_protection():
    a, b, c = record("a"), record("b", contrast_group_id="g"), record("c", contrast_group_id="g")
    b["messages"][-1]["content"] = "Can leh."
    c["messages"][-1]["content"] = "Can meh."
    kept, logs, _ = dedup.fuzzy_deduplicate([a, b, c])
    assert {item["id"] for item in kept} == {"a", "c"}
    assert [item["reason"] for item in logs] == ["fuzzy_duplicate", "protected_contrast"]


def test_exact_survivor_inherits_all_contrast_memberships():
    kept, _, _ = dedup.exact_deduplicate([record("a"), record("b", contrast_group_id="g"), record("c", contrast_group_id="h")])
    assert kept[0]["contrast_group_ids"] == ["g", "h"]


def write_folder(tmp_path, count=16):
    folder = tmp_path / "combined"
    folder.mkdir()
    rows = []
    for index in reversed(range(count)):
        item = record(f"id-{index:02}", f"request{index} distinct{index} source{index}")
        (folder / f"part-{index:02}.jsonl").write_text(json.dumps(item) + "\n")
        rows.insert(0, item)
    return folder, rows


def test_folder_assembly_is_the_canonical_dedup_input(tmp_path, monkeypatch):
    from singlish.data import dedup_cli
    folder, rows = write_folder(tmp_path)
    rows[15]["messages"] = rows[0]["messages"]
    (folder / "part-15.jsonl").write_text(json.dumps(rows[15]) + "\n")
    (folder / "decisions.jsonl").write_text("ignored generated data")
    nested = folder / "nested"
    nested.mkdir()
    (nested / "other.jsonl").write_text("ignored nested data")
    output = tmp_path / "post-dedup"
    original = dedup_cli.deduplicate
    def inspect_merged(records, **kwargs):
        merged = list(tmp_path.glob(".dedup-*/release/pre-dedup-candidates.jsonl"))
        assert len(merged) == 1
        assert list(read_jsonl(merged[0])) == records == rows
        return original(records, **kwargs)
    monkeypatch.setattr(dedup_cli, "deduplicate", inspect_merged)
    checked = run("all", None, output, None, input_folder=folder, check=True)
    assert checked["input_records"] == 16 and not output.exists()
    result = run("all", None, output, None, input_folder=folder)
    assert result["input_records"] == 16 and result["retained"] == 15
    assert list(read_jsonl(output / "pre-dedup-candidates.jsonl")) == rows
    assert (output / "survivors.jsonl").read_bytes() == (output / "post-dedup-candidates.jsonl").read_bytes()
    assert len(result["identity"]["source"]["shards"]) == 16
    assert result["merged_input"]["sha256"] == result["files"]["pre-dedup-candidates.jsonl"]
    assert len(result["files"]) == 5
    assert run("all", None, output, None, input_folder=folder) == result
    logs = list(read_jsonl(output / "decisions.jsonl"))
    assert logs[0]["removed_id"] == "id-15" and logs[0]["score"] == 1
    rows[1]["messages"][-1]["content"] = "Changed data"
    (folder / "part-01.jsonl").write_text(json.dumps(rows[1]) + "\n")
    with pytest.raises(ValueError, match="different inputs/settings"):
        run("all", None, output, None, input_folder=folder)


@pytest.mark.parametrize("mode", ["missing", "empty", "count", "malformed", "invalid_schema", "repeated_id", "empty_shard"])
def test_folder_input_errors_are_actionable_and_publish_nothing(tmp_path, mode):
    folder, rows = write_folder(tmp_path)
    output = tmp_path / "output"
    if mode == "missing":
        folder = tmp_path / "missing"
        message = "does not exist"
    elif mode in {"empty", "count"}:
        for path in sorted(folder.glob("*.jsonl"))[:16 if mode == "empty" else 1]:
            path.unlink()
        message = "Expected 16"
    elif mode == "empty_shard":
        (folder / "part-00.jsonl").write_text("\n")
        message = "Empty input shard"
    elif mode == "repeated_id":
        (folder / "part-15.jsonl").write_text(json.dumps(rows[0]) + "\n")
        message = "part-15.jsonl:1: repeated record ID"
    else:
        (folder / "part-00.jsonl").write_text("\n" + ("{bad" if mode == "malformed" else '{"id":"bad"}') + "\n")
        message = "part-00.jsonl:2:"
    with pytest.raises(ValueError, match=message):
        run("all", None, output, None, input_folder=folder)
    assert not output.exists() and not list(tmp_path.glob(".dedup-*"))


def test_folder_failure_does_not_publish_partial_output(tmp_path, monkeypatch):
    folder, _ = write_folder(tmp_path)
    output = tmp_path / "output"
    def interrupted(*args, **kwargs):
        raise RuntimeError("Interrupted deduplication")
    monkeypatch.setattr("singlish.data.dedup_cli.deduplicate", interrupted)
    with pytest.raises(RuntimeError, match="Interrupted"):
        run("all", None, output, None, input_folder=folder)
    assert not output.exists() and not list(tmp_path.glob(".dedup-*"))


def test_folder_and_legacy_inputs_are_mutually_exclusive(tmp_path):
    folder, _ = write_folder(tmp_path)
    with pytest.raises(ValueError, match="either --input or --input-folder"):
        run("all", [folder / "part-00.jsonl"], tmp_path / "out", None, input_folder=folder)
    with pytest.raises(ValueError, match="outside the input folder"):
        run("all", None, folder / "out", None, input_folder=folder)


def test_folder_config_defaults_and_independent_stages(tmp_path):
    folder, rows = write_folder(tmp_path)
    config = tmp_path / "config.yaml"
    output = tmp_path / "post-dedup"
    config.write_text(f"experiment: combined\ninput_folder: {folder}\noutput_dir: {output}\nexpected_shards: 16\ndeduplication:\n  fuzzy_threshold: 0.91\n")
    args = ["--stage", "all", "--config", str(config)]
    assert main(args + ["--check"]) == 0 and not output.exists()
    assert main(args) == 0
    assert main(["--stage", "exact", "--config", str(config), "--output-dir", str(tmp_path / "exact")]) == 0
    assert main(["--stage", "fuzzy", "--config", str(config), "--input", str(tmp_path / "exact"), "--output-dir", str(tmp_path / "fuzzy")]) == 0
    assert (output / "survivors.jsonl").read_bytes() == (tmp_path / "fuzzy/survivors.jsonl").read_bytes()
    with pytest.raises(SystemExit):
        main(args + ["--input", str(folder / "part-00.jsonl"), "--input-folder", str(folder)])


def test_historical_four_file_output_remains_chainable(tmp_path):
    from singlish.data.dedup_cli import checksum
    folder = tmp_path / "historical"
    folder.mkdir()
    (folder / "survivors.jsonl").write_text(json.dumps(record("a")) + "\n")
    (folder / "decisions.jsonl").write_text("")
    (folder / "groups.jsonl").write_text("")
    files = {name: checksum(folder / name) for name in ("survivors.jsonl", "decisions.jsonl", "groups.jsonl")}
    (folder / "manifest.json").write_text(json.dumps({"status": "complete", "files": files}))
    result = run("fuzzy", [folder], tmp_path / "new", None)
    assert result["retained"] == 1


def test_combined_export_index_is_verified(tmp_path):
    from singlish.data.dedup_cli import checksum
    folder, _ = write_folder(tmp_path)
    shards = [{"path": path.name, "records": 1, "sha256": checksum(path)} for path in sorted(folder.glob("*.jsonl"))]
    (folder / "index.json").write_text(json.dumps({"records": 16, "shards": shards}))
    checked = run("all", None, tmp_path / "out", None, input_folder=folder, check=True)
    assert checked["identity"]["source"]["index_sha256"] == checksum(folder / "index.json")
    (folder / "part-00.jsonl").write_text(json.dumps(record("changed")) + "\n")
    with pytest.raises(ValueError, match="index checksum/count mismatch"):
        run("all", None, tmp_path / "out", None, input_folder=folder)


def test_new_pre_and_post_files_are_checksum_verified(tmp_path):
    folder, _ = write_folder(tmp_path)
    output = tmp_path / "out"
    run("all", None, output, None, input_folder=folder)
    (output / "post-dedup-candidates.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        run("fuzzy", [output], tmp_path / "next", None)


def test_shard_change_during_assembly_prevents_publication(tmp_path, monkeypatch):
    from singlish.data import dedup_cli
    folder, _ = write_folder(tmp_path)
    original = dedup_cli.folder_rows
    calls = {}
    def changed(path):
        calls[path] = calls.get(path, 0) + 1
        yield from original(path)
        if path.name == "part-00.jsonl" and calls[path] == 2:
            path.write_text(json.dumps(record("changed")) + "\n")
    monkeypatch.setattr(dedup_cli, "folder_rows", changed)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="changed during assembly"):
        run("all", None, output, None, input_folder=folder)
    assert not output.exists() and not list(tmp_path.glob(".dedup-*"))


def test_reasoning_is_exact_content_but_not_a_fuzzy_protection():
    a, b = record("a", judge_score=5), record("b")
    a["messages"][-1]["reasoning_content"] = "Chosen reasoning"
    b["messages"][-1]["reasoning_content"] = "Other reasoning"
    assert dedup.content_hash(a) != dedup.content_hash(b)
    assert len(dedup.exact_deduplicate([a, b])[0]) == 2
    kept, logs, _ = dedup.deduplicate([a, b])
    assert kept == [a]
    assert logs[0]["method"] == "minhash_lsh_jaccard"
    assert logs[0]["right_record"]["messages"][-1]["reasoning_content"] == "Other reasoning"


def test_system_boilerplate_is_excluded_and_short_text_is_exact_only():
    a, b = record("a", "Hi"), record("b", "Hey")
    for row in (a, b):
        row["messages"].insert(0, {"role": "system", "content": "shared instruction " * 1000})
        row["messages"][-1]["content"] = "Ok"
    assert dedup.shingles(a) == set()
    assert dedup.candidate_pairs([a, b]) == []
    assert len(dedup.deduplicate([a, b])[0]) == 2
    assert len(dedup.deduplicate([a, dict(a, id="c")])[0]) == 1


def test_complete_lsh_bucket_pairs_are_verified(tmp_path, monkeypatch):
    from datatrove.pipeline.dedup.minhash import MinhashDedupSignature
    rows = [record(key) for key in ("a", "b", "c")]
    monkeypatch.setattr(MinhashDedupSignature, "get_signature", lambda self, values: [[0] * 8 for _ in range(14)])
    monkeypatch.setattr(dedup, "shingles", lambda row, n_grams=5: {row["id"]} if row["id"] == "b" else {"shared"})
    pairs = dedup.candidate_pairs(rows, artifact_dir=tmp_path / "fuzzy")
    assert pairs == [(0, 2, {"jaccard": 1.0})]
    discovery = list(read_jsonl(tmp_path / "fuzzy" / "candidate-pairs.jsonl"))
    assert [(row["left_position"], row["right_position"]) for row in discovery] == [(0, 1), (0, 2), (1, 2)]


def test_exact_hash_collisions_are_restored(tmp_path, monkeypatch):
    from datatrove.pipeline.dedup.exact_dedup import ExactDedupSignature
    monkeypatch.setattr(ExactDedupSignature, "get_hashes", lambda self, doc, position: [(7, 1, position)])
    a, b = record("a"), record("b", "Different conversation")
    kept, logs, _ = dedup.exact_deduplicate([a, b, dict(b, id="c")], artifact_dir=tmp_path / "exact")
    assert kept == [a, b]
    assert len(logs) == 1 and logs[0]["removed_id"] == "c"
    assert json.loads((tmp_path / "exact" / "verified.json").read_text())["collision_restored_ids"] == ["b"]


def test_unicode_shingles_match_datatrove_without_number_or_accent_folding(tmp_path):
    from singlish.data.datatrove_dedup import minhash_stage
    from singlish.data.decontaminate import normalize_prompt
    stage = minhash_stage(tmp_path, n_grams=5, num_buckets=14, hashes_per_bucket=8, seed=42)
    row = record("a", "CAFÉ café 123 Tamil தமிழ் 456 中文 e\u0301 hello")
    values = dedup.shingles(row)
    assert any("123" in value and "café" in value for value in values)
    assert any("தமிழ்" in value for value in values)
    upstream = set(stage.get_shingles(normalize_prompt(dedup.lexical_text(row))).flatten())
    assert upstream == {stage._hash_func(value) for value in values}
    assert len(dedup.minhash_signature(values)) == 112


@pytest.mark.parametrize("setting,value", [("n_grams", 0), ("num_buckets", True),
    ("hashes_per_bucket", 1.5), ("seed", -1), ("seed", 2**32), ("unknown", 1)])
def test_invalid_datatrove_settings(setting, value):
    with pytest.raises(ValueError):
        dedup.validate_dedup_spec({setting: value})


def test_intermediate_artifacts_are_checked_and_stage_mapping_is_stable(tmp_path):
    from singlish.data.dedup_cli import verify_output
    rows = [record("b"), record("a")]
    path = write_input(tmp_path, rows)
    output = tmp_path / "release"
    result = run("all", [path], output, None)
    assert result["identity"]["datatrove"] == "0.10.1"
    mapping = output / "intermediate" / "exact" / "positions.jsonl"
    assert [row["id"] for row in read_jsonl(mapping)] == ["a", "b"]
    assert result["intermediates"] and verify_output(output) == result
    mapping.write_text("{}\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_output(output)


def test_shared_stage_artifacts_can_be_reproduced_but_not_replaced(tmp_path):
    directory = tmp_path / "exact"
    rows = [record("a"), record("b")]
    expected = dedup.exact_deduplicate(rows, artifact_dir=directory)
    assert dedup.exact_deduplicate(reversed(rows), artifact_dir=directory) == expected
    with pytest.raises(ValueError, match="fresh run directory"):
        dedup.exact_deduplicate([record("different")], artifact_dir=directory)
