"""Local-only split release and screening publication; never used to sample on Modal."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from singlish.data.decontaminate import load_benchmarks, normalize_prompt
from singlish.eval.multilingual_bench import MMLU_FIELDS, encode_jsonl, read_table, write_frozen
from singlish.utils.io import read_jsonl


def exposure_inventory(config, data_root, root, seat_rows):
    """Resolve historical inputs against the pinned pool; unrecognised inputs fail closed."""
    from singlish.data import eval_prepare as ep

    files, records = {}, []
    for relative in config["exposure"]["eval_sets"]:
        directory = Path(data_root) / relative
        manifest = ep.verify_eval_set(directory)
        files[str(directory / "manifest.json")] = ep.file_hash(directory / "manifest.json")
        for name, rows in ep.load_eval_set(directory, manifest).items():
            records.extend((name, row) for row in rows)
    for relative in config["exposure"]["run_roots"]:
        directory = Path(root) / relative
        for filename in ("responses.jsonl", "prepared_inputs.jsonl"):
            for path in sorted(directory.rglob(filename)):
                files[str(path)] = ep.file_hash(path)
                for row in read_jsonl(path):
                    task = row.get("task")
                    name = "seat_en2sg" if task in {"seat", "translation"} else "gmmlu" if task in {"global_mmlu", "mcq"} else None
                    if name is None:
                        raise ValueError(f"Unrecognised historical eval input in {path}")
                    records.append((name, row))
    seat, mmlu = set(), set()
    references = []
    for name, row in records:
        verification = row.get("verification") or {}
        meta = row.get("meta") or {}
        prompt = row.get("prompt", "")
        if name.startswith("seat"):
            source = row.get("source_text") or verification.get("source_text") or meta.get("source_text")
            if source:
                seat.add(normalize_prompt(source))
            else:
                # Historical prompts predate source_text metadata. Match entire source spans.
                matches = [(len(text), r) for r in seat_rows for text in (str(r["english"]).strip(), str(r["singlish"]).strip())
                           if text and prompt.rstrip().endswith(text)]
                if not matches:
                    raise ValueError(f"Cannot resolve historical SEAT input {row.get('sample_id', row.get('id'))}")
                seat.update(normalize_prompt(r["english"]) for length, r in matches if length == max(n for n, _ in matches))
        else:
            sid = row.get("sample_id")
            if not isinstance(sid, str) or not sid:
                raise ValueError("Historical MMLU input lacks aligned sample_id")
            mmlu.add(sid)
        references.append({"id": str(row.get("sample_id", row.get("id", ""))),
                           "prompt": prompt or row.get("question", ""),
                           "source_text": row.get("source_text") or verification.get("source_text") or meta.get("source_text", ""),
                           "target": row.get("reference") or verification.get("reference", "")})
    # Retain input identities and checksums, never model responses.
    return {"seat_normalized_sources": sorted(seat), "mmlu_sample_ids": sorted(mmlu),
            "files": dict(sorted(files.items())), "references": [json.loads(value) for value in sorted({json.dumps(r, sort_keys=True, ensure_ascii=False) for r in references})]}


def build_release(config, data_root, fetch, root):
    from singlish.data import eval_prepare as ep

    if "eval_split" in config:
        config = deepcopy(config)
        config["eval_set_root"] = config.pop("release_root")
        config.pop("eval_split")
        for name, count in config.pop("release_counts").items():
            config["datasets"][name]["n_samples"] = count
    base = Path(data_root) / config["eval_set_root"]
    # A published release is frozen, including its historical exposure snapshot.
    if (base / "manifest.json").exists():
        release = ep.verify_eval_set(base, ep.data_identity({**config, "eval_split": None}, root))
        for split in ("dev", "test"):
            ep.verify_eval_set(base / split, ep.data_identity(ep.select_eval_split(config, split), root))
        return release
    seat_spec, mmlu_spec = config["datasets"]["seat"], config["datasets"]["global_mmlu"]
    seat_path = fetch(seat_spec["dataset_id"], seat_spec["filename"], seat_spec["revision"])
    seat_pool = read_table(seat_path)
    sources = {ep.SEAT_NAME: ep.file_hash(seat_path)}
    inventory = exposure_inventory(config, data_root, root, seat_pool)
    excluded_seat = set(inventory["seat_normalized_sources"])
    excluded_mmlu = set(inventory["mmlu_sample_ids"])
    tables = {}
    for code in sorted(mmlu_spec["languages"]):
        path = fetch(mmlu_spec["dataset_id"], mmlu_spec["file_pattern"].format(code=code, split=mmlu_spec["split"]), mmlu_spec["revision"])
        rows = read_table(path)
        tables[code] = {row["sample_id"]: row for row in rows}
        if len(tables[code]) != len(rows):
            raise ValueError(f"Global-MMLU {code} has duplicate sample_id values.")
        sources[ep.mmlu_name(code)] = ep.file_hash(path)
    # Compute both selections before publishing anything, so quota failures leave no release.
    selections = {}
    for split in ("test", "dev"):
        selected = ep.select_eval_split(config, split)
        try:
            seat, seat_info = ep.select_seat(seat_pool, selected["datasets"]["seat"], config["seed"], excluded_seat, normalize_sources=True)
            eligible = {code: {sid: row for sid, row in table.items() if sid not in excluded_mmlu} for code, table in tables.items()}
            mmlu, mmlu_info = ep.select_mmlu(eligible, selected["datasets"]["global_mmlu"], config["seed"])
        except ValueError as exc:
            raise ValueError(f"Fresh {split} selection failed: {exc}") from exc
        selections[split] = (selected, seat, seat_info, mmlu, mmlu_info)
        excluded_seat.update(normalize_prompt(row["source_text"]) for row in seat)
        excluded_mmlu.update(mmlu_info["sample_ids"])
    base.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".eval-release-", dir=base.parent) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        exposure_bytes = (json.dumps(inventory, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
        exposure_hash = write_frozen(stage / "exposure.json", exposure_bytes)
        files = {"exposure": {"path": "exposure.json", "sha256": exposure_hash}}
        counts = {}
        for split, (selected, seat, seat_info, mmlu, mmlu_info) in selections.items():
            write_frozen(stage / split / "exposure.json", exposure_bytes)
            local = {**selected, "eval_set_root": str(stage / split)}
            manifest = ep.publish_eval_set(local, data_root, seat, seat_info, mmlu, mmlu_info, sources, root,
                extra_files={"exposure": {"path": "exposure.json", "sha256": exposure_hash}})
            counts[split] = manifest["counts"]
            files[split] = {"path": f"{split}/manifest.json", "sha256": ep.file_hash(stage / split / "manifest.json")}
        release = {"identity": ep.data_identity({**config, "eval_split": None}, root), "files": files, "counts": counts,
                   "exposure_sha256": exposure_hash, "historical_release_status": "v1 exposed by prior tuning"}
        ep.frozen_json(stage / "manifest.json", release)
        if base.exists():
            raise ValueError(f"Unpublished content already exists at {base}; inspect it and choose a fresh release root.")
        stage.rename(base)
    return release


def screening_records(name, rows):
    for row in rows:
        yield {"id": row["sample_id"], "source_text": row.get("source_text", ""),
               "user_turns": [str(row[field]) for field in MMLU_FIELDS if field != "answer" and row.get(field)],
               "prompt": row["prompt"], "target": row["reference"]}


def publish_screening(config, data_root, fetch=None, root=None):
    """Explicit new-release operation: immutable exports first, atomic CHECKSUMS last."""
    from singlish.data import eval_prepare as ep
    from singlish.eval.multilingual_bench import hf_fetch
    from singlish.utils.run import PROJECT_ROOT

    root = Path(root or PROJECT_ROOT)
    if "splits" not in config:
        raise ValueError("Screening publication requires a split release.")
    benchmark_root = Path(data_root) / "benchmarks"
    base = Path(data_root) / config.get("release_root", config["eval_set_root"])
    ep.verify_eval_set(base, ep.data_identity({**config, "eval_split": None}, root))
    checksum_path = benchmark_root / "CHECKSUMS"
    existing = {}
    if checksum_path.exists():
        load_benchmarks(benchmark_root)  # Validate every existing reference before changing the index.
        for line in checksum_path.read_text().splitlines():
            if line.strip():
                checksum, relative = line.split(maxsplit=1)
                relative = relative.lstrip(" *")
                if relative in existing:
                    raise ValueError(f"Duplicate CHECKSUMS entry: {relative}")
                existing[relative] = checksum.lower()
    payloads = {}
    for split in ("dev", "test"):
        selected = ep.select_eval_split(config, split)
        manifest = ep.verify_eval_set(base / split, ep.data_identity(selected, root))
        for name, rows in ep.load_eval_set(base / split, manifest).items():
            family = "seat" if name == ep.SEAT_NAME else "global_mmlu"
            payloads[f"eval/{config['release']}/{family}/{split}/{name}.jsonl"] = encode_jsonl(screening_records(name, rows))
    inventory = json.loads((base / "exposure.json").read_text())
    payloads[f"eval/{config['release']}/exposed/references.jsonl"] = encode_jsonl(inventory["references"])
    spec = config["datasets"]["seat"]
    full_seat = read_table((fetch or hf_fetch)(spec["dataset_id"], spec["filename"], spec["revision"]))
    payloads[f"eval/{config['release']}/seat/full/seat.jsonl"] = encode_jsonl(
        {"id": f"seat_{i}", "source_text": row["english"], "target": row["singlish"]} for i, row in enumerate(full_seat))
    # Validate all conflicts before any write. A failed publication cannot activate a partial export.
    for relative, payload in payloads.items():
        checksum = sha256(payload).hexdigest()
        if relative in existing and existing[relative] != checksum:
            raise ValueError(f"Conflicting CHECKSUMS entry: {relative}")
        path = benchmark_root / relative
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Changed published screening file: {relative}")
    for relative, payload in payloads.items():
        existing[relative] = write_frozen(benchmark_root / relative, payload)
    index = "".join(f"{checksum}  {relative}\n" for relative, checksum in sorted(existing.items())).encode()
    if not checksum_path.exists() or checksum_path.read_bytes() != index:
        from singlish.serve.replay_run import atomic_write_bytes
        atomic_write_bytes(checksum_path, index)
    return {"files": sorted(payloads), "checksums_sha256": ep.file_hash(checksum_path),
            "note": "Other required benchmark suites must also be supplied; use fresh ingestion and mix releases."}
