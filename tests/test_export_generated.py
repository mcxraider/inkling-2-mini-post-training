import json

import pytest

from singlish.data.export_generated import export_generated
from singlish.data.shards import write_shards


def test_export_copies_and_renumbers_shards(tmp_path):
    root = tmp_path / "generated"
    for run in ("pilot", "main", "spike"):
        write_shards(root / run / "kimi/candidates", [json.dumps({"run": run}) + "\n"] * 2, 1)
    output = root / "combined"
    index = export_generated(root, output, exclude=["spike"])
    assert index["records"] == 4
    assert [s["source_run"] for s in index["shards"]] == ["main", "main", "pilot", "pilot"]
    for i, shard in enumerate(index["shards"]):
        assert shard["path"] == f"part-{i:05d}.jsonl"
        assert (output / shard["path"]).read_bytes() == (root / shard["source_run"] / shard["source_path"]).read_bytes()
    assert json.loads((output / "index.json").read_text()) == index
    with pytest.raises(FileExistsError):
        export_generated(root, output)


def test_export_rejects_corrupt_source_without_publishing(tmp_path):
    root = tmp_path / "generated"
    candidates = root / "main/kimi/candidates"
    write_shards(candidates, ['{}\n'])
    (candidates / "part-00000.jsonl").write_text('changed\n')
    with pytest.raises(ValueError, match="Checksum mismatch"):
        export_generated(root, root / "combined")
    assert not (root / "combined").exists()
