"""DataTrove stages and reproducible local discovery artifacts."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations, groupby
from importlib.metadata import version
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from datatrove.data import Document
from datatrove.pipeline.dedup.exact_dedup import ExactDedupConfig, ExactDedupFilter, ExactDedupSignature, ExactFindDedups
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupSignature
from datatrove.utils.hashing import HashConfig
from datatrove.utils.text import TextNormConfig
from datatrove.utils.word_tokenizers import WordTokenizer
import regex


VERSION = version("datatrove")
ALGORITHM = "datatrove-verified-conversation-v1"


class UnicodeWords(WordTokenizer):
    def word_tokenize(self, text):
        return regex.findall(r"[\p{L}\p{N}\p{M}_]+", text)

    def sent_tokenize(self, text):
        return [text] if text else []

    def span_tokenize(self, text):
        return [(0, len(text))] if text else []


def minhash_stage(output_folder, **settings):
    return MinhashDedupSignature(
        output_folder=str(output_folder),
        config=MinhashConfig(**settings, hash_config=HashConfig(precision=64), norm_config=TextNormConfig(
            lowercase=False, norm_whitespace=False, remove_punctuation=False,
            norm_unicode_diacritics=False, norm_numbers=False)),
        language=UnicodeWords(),
    )


def checksums(directory):
    return {str(path.relative_to(directory)): sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


@contextmanager
def workspace(output):
    output = Path(output) if output is not None else None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".datatrove-", dir=output.parent if output is not None else None) as temporary:
        directory = Path(temporary) / "stage"
        directory.mkdir()
        yield directory
        if output is not None:
            inventory = checksums(directory)
            (directory / "manifest.json").write_text(json.dumps({"algorithm": ALGORITHM, "datatrove": VERSION,
                "files": inventory}, indent=2) + "\n", encoding="utf-8")
            if output.exists():
                if checksums(output) != checksums(directory):
                    raise ValueError(f"Deduplication artifacts differ; choose a fresh run directory: {output}")
            else:
                directory.rename(output)


def write_mapping(directory, records, settings):
    with (directory / "positions.jsonl").open("w", encoding="utf-8") as stream:
        for position, record in enumerate(records):
            stream.write(json.dumps({"rank": 0, "position": position, "id": record["id"],
                "record_sha256": sha256(json.dumps(record, sort_keys=True, ensure_ascii=False,
                    allow_nan=False).encode()).hexdigest()}, ensure_ascii=False) + "\n")
    (directory / "settings.json").write_text(json.dumps(settings, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def document_content(doc) -> str:
    return doc.text


def exact_survivors(records, contents, artifact_dir=None):
    with workspace(artifact_dir) as directory:
        write_mapping(directory, records, {"stage": "exact", "canonical_equality": True, "hash_bits": 64})
        docs = [Document(id=record["id"], text=text, metadata={"record": record})
                for record, text in zip(records, contents)]
        config = ExactDedupConfig(content_getter=document_content)
        signatures = directory / "signatures"
        discovered = directory / "discovered"
        ExactDedupSignature(str(signatures), config).run(iter(docs))
        ExactFindDedups(str(signatures), str(discovered), config).run()
        proposed = {doc.id for doc in ExactDedupFilter(str(discovered), config).run(iter(docs))}
        verified, seen, restored = [], set(), []
        for position, (doc, content) in enumerate(zip(docs, contents)):
            if doc.id in proposed:
                if content in seen:
                    raise ValueError("DataTrove retained identical canonical content unexpectedly.")
                verified.append(position)
                seen.add(content)
            elif content not in seen:
                verified.append(position)
                seen.add(content)
                restored.append(doc.id)
        (directory / "verified.json").write_text(json.dumps({"survivor_positions": verified,
            "collision_restored_ids": restored}, indent=2) + "\n", encoding="utf-8")
        return set(verified)


def fuzzy_candidates(records, texts, settings, artifact_dir=None):
    with workspace(artifact_dir) as directory:
        write_mapping(directory, records, {"stage": "fuzzy", **settings,
            "hash_bits": 64, "tokenizer": "unicode-LNM-underscore-v1", "normalization": "NFKC-casefold"})
        stage = minhash_stage(directory / "signatures", **settings)
        docs = (Document(id=record["id"], text=text, metadata={"record": record})
                for record, text in zip(records, texts))
        stage.run(docs)
        candidates = set()
        row_format = struct.Struct(f"<{settings['hashes_per_bucket']}QI")
        for band in range(settings["num_buckets"]):
            path = directory / "signatures" / f"bucket_{band:03d}" / "00000.minhash.sig"
            rows = row_format.iter_unpack(path.read_bytes())
            for _, matches in groupby(rows, key=lambda row: row[:-1]):
                positions = sorted(row[-1] for row in matches)
                candidates.update(combinations(positions, 2))
        with (directory / "candidate-pairs.jsonl").open("w", encoding="utf-8") as stream:
            for a, b in sorted(candidates):
                stream.write(json.dumps({"left_position": a, "right_position": b,
                    "left_id": records[a]["id"], "right_id": records[b]["id"]}) + "\n")
        return sorted(candidates)


def signature(values, settings):
    stage = minhash_stage(".", **settings)
    encoded = np.array([stage._hash_func(value) for value in sorted(values)], dtype=np.uint64).reshape((-1, 1))
    return tuple(value for band in stage.get_signature(encoded) for value in band) if values else ()
