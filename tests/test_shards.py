import json

import pytest

from singlish.data.mix import candidate_paths, load_candidates
from singlish.data.shards import candidate_files, read_candidates, write_shards


def lines(count):
    return [json.dumps({"id": f"candidate-{index}"}) + "\n" for index in range(count)]


@pytest.mark.parametrize("count, shards", [(0, 0), (1, 1), (24, 1), (1000, 1), (1001, 2), (2500, 3)])
def test_shard_count_is_ceiling_of_records_over_size(tmp_path, count, shards):
    index = write_shards(tmp_path / "kimi/candidates", lines(count), 1000)
    files = candidate_files(tmp_path / "kimi")
    assert len(files) == len(index["shards"]) == shards and index["records"] == count
    assert all(len(path.read_text().splitlines()) <= 1000 for path in files)
    assert [row["id"] for row in read_candidates(tmp_path / "kimi")] == [f"candidate-{i}" for i in range(count)]


def test_index_records_counts_and_checksums(tmp_path):
    from hashlib import sha256
    index = write_shards(tmp_path / "candidates", lines(25), 10)
    assert [shard["records"] for shard in index["shards"]] == [10, 10, 5]
    for shard in index["shards"]:
        assert sha256((tmp_path / "candidates" / shard["path"]).read_bytes()).hexdigest() == shard["sha256"]
    assert json.loads((tmp_path / "candidates/index.json").read_text()) == index


def test_reexport_removes_stale_shards(tmp_path):
    write_shards(tmp_path / "candidates", lines(25), 10)
    write_shards(tmp_path / "candidates", lines(5), 10)
    assert sorted(path.name for path in (tmp_path / "candidates").iterdir()) == ["index.json", "part-00000.jsonl"]


def test_missing_shard_is_reported(tmp_path):
    write_shards(tmp_path / "candidates", lines(25), 10)
    (tmp_path / "candidates/part-00001.jsonl").unlink()
    with pytest.raises(ValueError, match="missing"):
        candidate_files(tmp_path)


@pytest.mark.parametrize("change", ["modify", "truncate"])
def test_corrupt_shard_is_rejected(tmp_path, change):
    write_shards(tmp_path / "candidates", lines(25), 10)
    path = tmp_path / "candidates/part-00001.jsonl"
    data = path.read_bytes()
    path.write_bytes(data + b" " if change == "modify" else data[:-1])
    with pytest.raises(ValueError, match="Checksum mismatch.*part-00001"):
        candidate_files(tmp_path)


@pytest.mark.parametrize("checksum", [None, "bad", 123])
def test_invalid_checksum_is_rejected(tmp_path, checksum):
    write_shards(tmp_path / "candidates", lines(1), 10)
    path = tmp_path / "candidates/index.json"
    index = json.loads(path.read_text())
    if checksum is None:
        del index["shards"][0]["sha256"]
    else:
        index["shards"][0]["sha256"] = checksum
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Invalid checksum.*part-00000"):
        candidate_files(tmp_path)


def test_mix_rejects_corrupt_main_shard(tmp_path):
    for run in ("pilot", "main"):
        directory = tmp_path / "generated" / run / "kimi"
        write_shards(directory / "candidates", lines(2), 1)
        (directory / "manifest.json").write_text(json.dumps({"mode": run}))
    (tmp_path / "generated/main/kimi/candidates/part-00001.jsonl").write_text("corrupt\n")
    with pytest.raises(ValueError, match="Checksum mismatch.*part-00001"):
        candidate_paths({"generation_runs": ["generated/pilot", "generated/main"]}, tmp_path)


def test_legacy_single_file_still_reads(tmp_path):
    (tmp_path / "candidates.jsonl").write_text("".join(lines(3)))
    assert candidate_files(tmp_path) == [tmp_path / "candidates.jsonl"]
    assert len(list(read_candidates(tmp_path))) == 3
    assert candidate_files(tmp_path / "absent") == []


@pytest.mark.parametrize("size", [0, -1, 1.5, None])
def test_shard_size_must_be_positive_integer(tmp_path, size):
    with pytest.raises(ValueError, match="shard_size"):
        write_shards(tmp_path, lines(1), size)


def test_mix_reads_sharded_and_legacy_runs(tmp_path):
    sharded = tmp_path / "generated/pilot/kimi"
    write_shards(sharded / "candidates", lines(25), 10)
    (sharded / "manifest.json").write_text(json.dumps({"mode": "pilot"}))
    legacy = tmp_path / "generated/old/kimi"
    legacy.mkdir(parents=True)
    (legacy / "candidates.jsonl").write_text(json.dumps({"id": "old-1"}) + "\n")
    paths = candidate_paths({"generation_runs": ["generated/pilot", "generated/old"]}, tmp_path)
    assert len(paths) == 4
    assert len(load_candidates(paths)) == 26
    (tmp_path / "generated/empty").mkdir()
    with pytest.raises(ValueError, match="No candidates"):
        candidate_paths({"generation_runs": ["generated/empty"]}, tmp_path)
