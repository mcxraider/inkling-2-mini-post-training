"""Shared, evidence-preserving screening against frozen benchmark material."""

from collections.abc import Iterable
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path
import re
from unicodedata import normalize

from singlish.data.answer_format import strip_output_block


def normalize_prompt(prompt: str) -> str:
    return " ".join(normalize("NFKC", prompt).casefold().split())


def remove_benchmark_overlaps(training_prompts: Iterable[str], benchmark_prompts: Iterable[str]) -> list[str]:
    blocked = {normalize_prompt(prompt) for prompt in benchmark_prompts}
    return [prompt for prompt in training_prompts if normalize_prompt(prompt) not in blocked]


def word_ngrams(text, size=13):
    words = re.findall(r"\w+", normalize_prompt(text))
    return {tuple(words[start:start + size]) for start in range(len(words) - size + 1)}


def record_texts(record):
    """Every API-visible/trainable span, including tool schemas and reasoning."""
    if isinstance(record, str):
        return [{"location": "text", "text": record}]
    spans = []
    for key in ("prompt", "source_text", "context", "reference_answer", "answer", "target", "completion", "response", "solution", "text"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            spans.append({"location": key, "text": value, "role": "assistant" if key in {"reference_answer", "answer", "target", "completion", "response", "solution"} else "user"})
    for index, value in enumerate(record.get("user_turns", [])):
        if isinstance(value, str) and value.strip():
            spans.append({"location": f"user_turns:{index}", "text": value})
    for index, message in enumerate(record.get("messages", [])):
        for key in ("content", "reasoning_content"):
            value = message.get(key)
            if key == "content" and message.get("role") == "user" and isinstance(value, str):
                # Without the shared OUTPUT_BLOCK suffix, a copied benchmark prompt still matches exactly.
                value = strip_output_block(value)
            if isinstance(value, str) and value.strip():
                spans.append({"location": f"messages:{index}:{key}", "text": value, "role": message.get("role")})
        if message.get("tool_calls"):
            spans.append({"location": f"messages:{index}:tool_calls", "text": json.dumps(message["tool_calls"], ensure_ascii=False, sort_keys=True)})
    if record.get("tools"):
        spans.append({"location": "tools", "text": json.dumps(record["tools"], ensure_ascii=False, sort_keys=True)})
    return spans


def load_benchmarks(root, required_splits=()):
    """Load only checksummed files; missing/mutated required splits fail closed."""
    root = Path(root)
    checksum_file = root / "CHECKSUMS"
    if not checksum_file.is_file():
        raise ValueError("missing data/benchmarks/CHECKSUMS")
    references, seen = [], set()
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)", line)
        if not match:
            raise ValueError("invalid benchmark CHECKSUMS entry")
        expected, name = match.groups()
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"missing or invalid benchmark file: {name}")
        if sha256(path.read_bytes()).hexdigest() != expected.lower():
            raise ValueError(f"benchmark checksum mismatch: {name}")
        if path.suffix != ".jsonl":
            continue
        before = len(references)
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"invalid benchmark object: {name}:{index + 1}")
            for span in record_texts(row):
                references.append({"id": f"{name}:{index + 1}:{span['location']}", "text": span["text"], "split": Path(name).parent.as_posix(), "role": span.get("role")})
        if len(references) > before:
            seen.add(Path(name).parent.as_posix())
    missing = set(required_splits) - seen
    if missing:
        raise ValueError("missing nonempty benchmark splits: " + ", ".join(sorted(missing)))
    if not references:
        raise ValueError("benchmark references are empty")
    return references, sha256(checksum_file.read_bytes()).hexdigest()


def unit(vector):
    if any(not isfinite(float(value)) for value in vector):
        raise ValueError("embedding contains non-finite values")
    length = sqrt(sum(float(value) ** 2 for value in vector))
    if not length or not isfinite(length):
        raise ValueError("embedding has zero norm")
    return [float(value) / length for value in vector]


def encode_texts(encoder, texts):
    """Encoder contract: one vector per input (long-text pooling is its job)."""
    if not texts:
        return []
    vectors = encoder.encode(texts) if hasattr(encoder, "encode") else encoder(texts)
    if len(vectors) != len(texts):
        raise ValueError("encoder must return one vector per text")
    result = [unit(vector) for vector in vectors]
    if len({len(vector) for vector in result}) != 1:
        raise ValueError("embedding dimensions differ")
    return result


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("embedding dimensions differ")
    return sum(x * y for x, y in zip(a, b, strict=True))


class BenchmarkScreen:
    def __init__(self, references, encoder=None, threshold=0.90, diagnostics=None):
        if not 0 < threshold <= 1:
            raise ValueError("invalid contamination similarity threshold")
        self.references = [{"id": f"benchmark:{index}", "text": ref} if isinstance(ref, str) else dict(ref) for index, ref in enumerate(references)]
        if not self.references:
            raise ValueError("benchmark references are empty")
        self.threshold, self.encoder = threshold, encoder
        self.diagnostics = diagnostics
        self.exact, self.grams = {}, {}
        for index, ref in enumerate(self.references):
            if not isinstance(ref.get("text"), str) or not ref["text"].strip():
                raise ValueError("benchmark reference text is empty")
            self.exact.setdefault(normalize_prompt(ref["text"]), []).append(index)
            for gram in word_ngrams(ref["text"]):
                self.grams.setdefault(gram, []).append(index)
        self.vectors = None
        if encoder:
            import numpy as np
            self.vectors = np.asarray(encode_texts(encoder, [ref["text"] for ref in self.references]), dtype=np.float32)

    def matches(self, record):
        spans = record_texts(record)
        matches = []
        vectors = encode_texts(self.encoder, [span["text"] for span in spans]) if self.encoder and spans else None
        for position, span in enumerate(spans):
            normalized = normalize_prompt(span["text"])
            found = {index: ("exact", 1.0) for index in self.exact.get(normalized, [])}
            # Common boilerplate n-grams are diagnostic rather than proof of leakage.
            for gram in word_ngrams(normalized):
                indices = self.grams.get(gram, [])
                if len(set(indices)) <= 3:
                    for index in indices:
                        found.setdefault(index, ("13gram", None))
            if vectors:
                # Stream one query against references; never allocate a query-by-reference matrix.
                import numpy as np
                query = np.asarray(vectors[position], dtype=np.float32)
                for start in range(0, len(self.vectors), 1024):
                    block = self.vectors[start:start + 1024] @ query
                    if self.diagnostics is not None:
                        left_id = f"{record.get('id', 'record') if isinstance(record, dict) else 'text'}:{span['location']}:{sha256(span['text'].encode()).hexdigest()}"
                        self.diagnostics.observe("contamination", block.reshape(1, -1), [left_id],
                                                 [ref["id"] for ref in self.references[start:start + 1024]])
                    for offset in np.flatnonzero(block > self.threshold):
                        found.setdefault(start + int(offset), ("semantic", float(block[offset])))
            for index, (kind, similarity) in found.items():
                ref = self.references[index]
                if kind == "exact" and (span.get("role") == "assistant" or ref.get("role") == "assistant") and len(re.findall(r"\w+", normalized)) < 6:
                    kind = "exact_short"
                matches.append({"kind": kind, "location": span["location"], "text": span["text"], "reference_id": ref["id"], "reference_text": ref["text"], "similarity": similarity})
        return matches

    def rejection(self, prompts):
        """Compatibility with ingestion: unresolved flags remain excluded, never called proof."""
        matches = [match for prompt in prompts for match in self.matches(prompt)]
        if any(match["kind"] == "exact" for match in matches):
            return "benchmark_exact"
        if matches:
            return "benchmark_unresolved"
        return None


class E5Encoder:
    """Pinned multilingual E5, pooling overlapping chunks into one vector per text."""

    def __init__(self, spec):
        from huggingface_hub import hf_hub_download
        import onnxruntime
        from tokenizers import Tokenizer
        if not spec.get("revision"):
            raise ValueError("An immutable embedding revision is required.")
        download = lambda name: hf_hub_download(spec["repo"], name, revision=spec["revision"])
        self.tokenizer = Tokenizer.from_file(download("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512, stride=64)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>", length=512)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(download("onnx/model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}

    def encode(self, texts):
        import numpy as np
        vectors = []
        # Bound padding and inference memory to one long source at a time.
        for text in texts:
            encoded = self.tokenizer.encode(f"query: {text}")
            chunks = [encoded, *encoded.overflowing]
            aggregate = None
            total = 0
            for start in range(0, len(chunks), 16):
                group = chunks[start:start + 16]
                length = max(sum(item.attention_mask) for item in group)
                mask = np.asarray([item.attention_mask[:length] for item in group], dtype=np.int64)
                inputs = {"input_ids": np.asarray([item.ids[:length] for item in group], dtype=np.int64), "attention_mask": mask, "token_type_ids": np.asarray([item.type_ids[:length] for item in group], dtype=np.int64)}
                hidden = self.session.run(["last_hidden_state"], {name: inputs[name] for name in self.inputs})[0]
                pooled = (hidden * mask[:, :, None]).sum(axis=1)
                batch_sum = pooled.sum(axis=0)
                aggregate = batch_sum if aggregate is None else aggregate + batch_sum
                total += int(mask.sum())
            mean = aggregate / total
            vectors.append((mean / np.linalg.norm(mean)).astype(np.float32))
        return np.asarray(vectors)
