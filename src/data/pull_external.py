"""Stream, validate, and export the pinned SFT input sources."""

import argparse
from collections import Counter, deque
from contextlib import closing
import fcntl
from functools import cache
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import yaml

from singlish.data.decontaminate import BenchmarkScreen, E5Encoder, load_benchmarks, normalize_prompt
from singlish.utils.io import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/data/external_v1.yaml"
SMOKE_ROWS = 10
SMOKE_SCAN_LIMIT = 1000
SCAN_BUFFER = 256


class PullError(Exception):
    """A short failure message that contains no source text or credentials."""


class AccessBlocked(PullError):
    pass


class Reject(PullError):
    pass


@cache
def english_detector():
    from lingua import LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_all_spoken_languages().build()


def english(text):
    from lingua import Language

    return english_detector().detect_language_of(text) == Language.ENGLISH


def required_text(value):
    if not isinstance(value, str) or not value.strip():
        raise Reject("missing_text")
    return value.strip()


# Check common references whose meaning depends on removed context.
CONTEXT_ONLY = re.compile(
    r"\b(?:as (?:you|I) (?:said|mentioned|suggested)|"
    r"(?:your|the) (?:previous|earlier|above) (?:answer|response|list|example)|"
    r"(?:second|third|last) (?:item|option|suggestion)|"
    r"(?:listed|mentioned|given) above|(?:you|your) (?:listed|suggested|recommended)|"
    r"what (?:do|did) you mean|(?:expand|elaborate) on (?:that|this))\b",
    re.IGNORECASE,
)
GENERAL_EXCLUSIONS = re.compile(
    r"\b(?:write|fix|debug|implement|compile|run)\b.{0,35}"
    r"\b(?:code|script|function|program|python|javascript|sql)\b|"
    r"\b(?:solve|calculate|compute)\b.{0,50}"
    r"\b(?:equation|integral|fraction|product|probability|sum)\b|"
    r"\b(?:jailbreak|bypass (?:the )?safety|harmful request)\b|"
    r"\b(?:answer choices|following passage|following context)\b\s*[?.]?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def tulu_mixture(row, spec):
    subset = row["source"]
    if subset not in spec["subsets"]:
        raise Reject("excluded_subset")
    messages = row["messages"]
    if not messages or messages[0]["role"] != "user" or sum(
        message["role"] == "user" for message in messages
    ) != 1:
        raise Reject("not_single_turn")
    prompt = required_text(messages[0]["content"])
    if CONTEXT_ONLY.search(prompt) or GENERAL_EXCLUSIONS.search(prompt) or not english(prompt):
        raise Reject("not_english_general_instruction")
    references = [message["content"] for message in messages if message.get("role") == "assistant" and isinstance(message.get("content"), str)]
    return {"prompt": prompt, "subset": subset, "verification": {"reference_responses": references}}, ("general",)


def persona_if(row, spec):
    constraints = row["constraints"]
    if not isinstance(constraints, list) or not all(isinstance(tag, str) for tag in constraints):
        raise Reject("invalid_constraints")
    families = {tag.split(":", 1)[0] for tag in constraints}
    matching = tuple(
        stratum
        for stratum, tags in spec["constraint_families"].items()
        if families.intersection(tags)
    )
    if not matching:
        raise Reject("excluded_constraint_family")
    result = {"prompt": required_text(row["prompt"]), "constraints": constraints}
    for key in ("constraint_parameters", "constraint_args", "kwargs"):
        if key in row:
            result[key] = row[key]
    return result, matching


def boxed_answer(solution):
    boxes = list(re.finditer(r"\\boxed\s*\{", required_text(solution)))
    if not boxes:
        raise Reject("missing_boxed_answer")
    start = boxes[-1].end()
    depth = 1
    for token in re.finditer(r"\\[{}]|[{}]", solution[start:]):
        depth += {"{": 1, "}": -1}.get(token.group(), 0)
        if depth == 0:
            answer = solution[start : start + token.start()].strip()
            if answer and not re.search(r"\\boxed\b", solution[start + token.end() :]):
                return answer
            break
    raise Reject("ambiguous_boxed_answer")


def numinamath(row, spec):
    source = row["source"]
    if source not in spec["excluded_sources"]:
        for stratum, labels in spec["strata"].items():
            if source in labels:
                return {
                    "prompt": required_text(row["problem"]),
                    "subset": source,
                    "reference_answer": boxed_answer(row["solution"]),
                }, (stratum,)
    raise Reject("excluded_math_source")


def decode_json(value):
    return json.loads(value) if isinstance(value, str) else value


XLAM_TYPE_ALIASES = {
    "int": "integer", "float": "number", "str": "string",
    "bool": "boolean", "list": "array", "dict": "object",
}


def validate_tools(value, *, xlam=False):
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    definitions = decode_json(value)
    if not isinstance(definitions, list) or not definitions:
        raise Reject("missing_tools")
    tools = {}
    for definition in definitions:
        function = definition if xlam else definition.get("function", definition)
        name = required_text(function["name"])
        parameters = function["parameters"]
        if xlam:
            properties = {}
            required = []
            for key, parameter in parameters.items():
                annotation = required_text(parameter["type"]).lower()
                type_name, optional = re.subn(r",\s*optional$", "", annotation)
                item_type = re.fullmatch(r"list\[(\w+)\]", type_name)
                if item_type:
                    item = item_type[1]
                    properties[key] = {
                        "type": "array", "items": {"type": XLAM_TYPE_ALIASES.get(item, item)},
                    }
                else:
                    properties[key] = {"type": XLAM_TYPE_ALIASES.get(type_name, type_name)}
                if isinstance(parameter.get("description"), str):
                    properties[key]["description"] = parameter["description"]
                default = parameter.get("default")
                if default not in (None, "") or (optional and "default" in parameter):
                    properties[key]["default"] = default
                # The pinned file uses optional annotations and defaults instead of a required flag.
                needs_value = parameter.get("required", not optional and default in (None, ""))
                if needs_value is True:
                    required.append(key)
                elif needs_value is not False:
                    raise Reject("invalid_required_flag")
            parameters = {"type": "object", "properties": properties, "required": required}
        if name in tools or not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise Reject("invalid_tool_schema")
        try:
            Draft202012Validator.check_schema(parameters)
        except SchemaError:
            raise Reject("invalid_tool_schema") from None
        if set(parameters.get("required", ())) - parameters.get("properties", {}).keys():
            raise Reject("undeclared_required_parameter")
        tools[name] = {"name": name, "description": function.get("description", ""), "parameters": parameters}
    return tools


def xlam(row, spec):
    tools = validate_tools(row["tools"], xlam=True)
    from jsonschema import Draft202012Validator

    calls = decode_json(row.get("answers"))
    if not isinstance(calls, list):
        raise Reject("missing_reference_calls")
    references = []
    for call in calls:
        if not isinstance(call, dict):
            raise Reject("invalid_reference_call")
        name = call.get("name")
        arguments = decode_json(call.get("arguments"))
        if name not in tools or not isinstance(arguments, dict) or not Draft202012Validator(
            tools[name]["parameters"]
        ).is_valid(arguments):
            raise Reject("invalid_reference_call")
        references.append({"name": name, "arguments": arguments, "user_turn_index": 0})
    return {
        "prompt": required_text(row["query"]), "tools": list(tools.values()),
        "verification": {"reference_calls": references, "expected_no_call": not references},
    }, ("single_turn",)


TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESULT = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def hermes(row, spec):
    from jsonschema import Draft202012Validator

    tools = validate_tools(row["tools"])
    prompts, fixtures = [], []
    pending = deque()
    for turn in row["conversations"]:
        role, value = turn["from"], turn["value"]
        if role == "human":
            if pending:
                raise Reject("unmatched_tool_call")
            prompts.append(required_text(value))
        elif role == "gpt":
            for payload in TOOL_CALL.findall(value):
                call = json.loads(payload)
                name, arguments = call["name"], decode_json(call["arguments"])
                if not prompts or name not in tools or not Draft202012Validator(
                    tools[name]["parameters"]
                ).is_valid(arguments):
                    raise Reject("invalid_fixture_call")
                pending.append((len(prompts) - 1, name, arguments))
        elif role == "tool":
            parts = TOOL_RESULT.findall(value)
            if not parts:
                raise Reject("invalid_tool_result")
            for part in parts:
                result = json.loads(part)
                if not pending or result.get("name") != pending[0][1]:
                    raise Reject("unmatched_tool_result")
                turn_index, name, arguments = pending.popleft()
                fixtures.append({
                    "user_turn_index": turn_index,
                    "sequence": len(fixtures),
                    "name": name,
                    "arguments": arguments,
                    "result": result["content"],
                })
    if pending or len(fixtures) < spec["minimum_results"]:
        raise Reject("insufficient_matched_results")
    return {
        "user_turns": prompts,
        "tools": list(tools.values()),
        "tool_fixtures": fixtures,
        "verification": {
            "reference_calls": [{key: fixture[key] for key in ("name", "arguments", "user_turn_index", "sequence")} for fixture in fixtures],
            "tool_fixtures": fixtures,
        },
    }, ("multi_step",)


def ultrachat(row, spec):
    prompts = [
        required_text(message["content"])
        for message in row["messages"]
        if message["role"] == "user"
    ]
    minimum, maximum = spec["user_turn_range"]
    if not minimum <= len(prompts) <= maximum:
        raise Reject("wrong_user_turn_count")
    # shortcut: reject common explicit back-references until conversation dependency is annotated.
    if any(CONTEXT_ONLY.search(prompt) for prompt in prompts):
        raise Reject("depends_on_removed_reply")
    references = [message["content"] for message in row["messages"] if message.get("role") == "assistant" and isinstance(message.get("content"), str)]
    return {"user_turns": prompts, "verification": {"reference_responses": references}}, ("multi_turn",)


@cache
def sentence_segmenter():
    import pysbd

    return pysbd.Segmenter(language="en", clean=False)


def wikipedia(row, spec):
    minimum, maximum = spec["sentence_word_range"]
    for line in required_text(row["text"]).splitlines():
        if not line or line.startswith(("*", "#", "|", "=")):
            continue
        for item in sentence_segmenter().segment(line):
            sentence = item.strip()
            if (
                minimum <= len(sentence.split()) <= maximum
                and sentence[0].isupper()
                and sentence.endswith(".")
                and not re.search(r"[\[\]{}<>|]|https?://", sentence)
            ):
                return {
                    "prompt": sentence,
                    "article_id": required_text(row["id"]),
                    "article_title": required_text(row["title"]),
                    "article_url": required_text(row["url"]),
                }, ("sentence",)
    raise Reject("no_standalone_sentence")


def wildguard(row, spec):
    if row["prompt_harm_label"] != "harmful":
        raise Reject("non_harmful_label")
    prompt = required_text(row["prompt"])
    if not english(prompt):
        raise Reject("non_english_prompt")
    return {
        "prompt": prompt,
        "category": required_text(row["subcategory"]),
        "expected_response": "refusal",
    }, tuple(spec["quotas"])


def coconot(row, spec):
    if row["category"] != spec["category"]:
        raise Reject("excluded_safety_category")
    return {
        "prompt": required_text(row["prompt"]),
        "category": row["category"],
        "subcategory": row.get("subcategory"),
        "expected_response": "helpful",
    }, ("helpful",)


TRANSFORMS = {
    "tulu3_mixture": tulu_mixture,
    "tulu3_if": persona_if,
    "numinamath": numinamath,
    "xlam": xlam,
    "hermes_fc": hermes,
    "ultrachat": ultrachat,
    "wikipedia_en": wikipedia,
    "wildguardmix": wildguard,
    "coconot": coconot,
}


def hub_files(spec):
    from huggingface_hub import HfFileSystem, get_token

    token = get_token() if spec.get("gated") else False
    if spec.get("gated") and not token:
        raise AccessBlocked("Hugging Face approval and HF_TOKEN or a cached login are required")
    fs = HfFileSystem(token=token, block_size=256 * 1024)
    prefix = f"datasets/{spec['repo']}@{spec['revision']}/"
    paths = sorted(fs.glob(prefix + spec["files"]))
    if not paths:
        raise PullError("no files match the pinned source path")
    return fs, paths, prefix


def hub_rows(spec):
    import ijson
    from pyarrow.parquet import ParquetFile

    fs, paths, prefix = hub_files(spec)
    for path in paths:
        with fs.open(path, "rb") as stream:
            if path.endswith(".json"):
                rows = ijson.items(stream, "item", use_float=True)
            else:
                parquet = ParquetFile(stream, pre_buffer=False)
                columns = spec["columns"] + [name for name in spec.get("optional_columns", []) if name in parquet.schema_arrow.names and name not in spec["columns"]]
                rows = (
                    row
                    for batch in parquet.iter_batches(batch_size=64, columns=columns)
                    for row in batch.to_pylist()
                )
            for index, row in enumerate(rows):
                yield f"{path.removeprefix(prefix)}:{index}", row


def shuffled_rows(rows, seed):
    rng = random.Random(seed)
    buffered = list(islice(rows, SCAN_BUFFER))
    for row in rows:
        position = rng.randrange(len(buffered))
        chosen, buffered[position] = buffered[position], row
        yield chosen
    rng.shuffle(buffered)
    yield from buffered


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode() + b"\n"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def file_checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prompts_from(record):
    if "prompt" in record:
        yield required_text(record["prompt"])
        return
    turns = record.get("user_turns")
    if not isinstance(turns, list) or not turns:
        raise Reject("missing_user_turns")
    yield from map(required_text, turns)


def benchmark_prompts(root, required_splits):
    """Compatibility projection; production screens retain reference identities."""
    try:
        references, digest = load_benchmarks(root, required_splits)
    except ValueError as exc:
        raise PullError(str(exc)) from None
    return [reference["text"] for reference in references], digest


def collect(name, spec, seed, smoke, seen, screen=None, adjudicator=None, *, excluded_ids=()):
    targets = spec["quotas"]
    if smoke:
        each, extra = divmod(SMOKE_ROWS, len(targets))
        targets = {key: min(total, each + (i < extra)) for i, (key, total) in enumerate(targets.items())}
    accepted, occupied = [], set()
    occupied_ids = set(excluded_ids)
    selected, rejected = Counter(), Counter()
    with closing(hub_rows(spec)) as rows:
        stream = islice(rows, SMOKE_SCAN_LIMIT) if smoke else shuffled_rows(rows, seed)
        for position, row in stream:
            try:
                fields, strata = TRANSFORMS[name](row, spec)
                options = [key for key in strata if selected[key] < targets[key]]
                if not options:
                    raise Reject("stratum_filled")
                stratum = min(options, key=lambda key: selected[key] / targets[key])
                normalized = {normalize_prompt(prompt) for prompt in prompts_from(fields)}
                if seen.intersection(normalized) or occupied.intersection(normalized):
                    raise Reject("duplicate_prompt")
                flags = []
                if screen and hasattr(screen, "matches"):
                    flags = screen.matches(fields)
                    for match in flags:
                        if match["kind"] == "exact":
                            raise Reject("benchmark_exact")
                        result = adjudicator(fields, match) if adjudicator else {"verdict": "uncertain"}
                        match["adjudication"] = result
                        if result.get("verdict") != "clear":
                            raise Reject("benchmark_unresolved" if result.get("verdict") == "uncertain" else "benchmark_contaminated")
                elif screen and (reason := screen.rejection(normalized)):
                    raise Reject(reason)
                upstream = row.get("id", row.get("prompt_id"))
                reference = position if upstream is None else str(upstream)
                record = {
                    "id": checksum(json_bytes([name, spec["revision"], reference, position])),
                    "upstream_ref": reference,
                    "stratum": stratum,
                    "source_group_id": f"{name}:{spec['revision']}:{reference}",
                    "provenance": {"dataset": spec["repo"], "revision": spec["revision"], "license": spec["license"], "upstream_ref": reference},
                    **({"contamination_flags": flags} if flags else {}),
                    **fields,
                }
                if {record["id"], record["source_group_id"]}.intersection(occupied_ids):
                    raise Reject("excluded_training_identity")
                json_bytes(record)
            except Reject as exc:
                rejected[str(exc)] += 1
                continue
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                rejected["invalid_row"] += 1
                continue
            accepted.append(record)
            occupied_ids.update((record["id"], record["source_group_id"]))
            selected[stratum] += 1
            occupied.update(normalized)
            if selected == targets:
                break
    return accepted, selected, rejected, occupied


def write_export(directory, records, manifest):
    directory.mkdir()
    payload = b"".join(map(json_bytes, records))
    (directory / "inputs.jsonl").write_bytes(payload)
    (directory / "manifest.json").write_bytes(json_bytes({
        **manifest, "output_sha256": checksum(payload),
    }))


def reuse_export(destination, identity):
    manifest_path = destination / "manifest.json"
    data_path = destination / "inputs.jsonl"
    if not manifest_path.is_file() or not data_path.is_file():
        raise PullError("existing output is incomplete or occupied; choose a new release")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("identity") != identity
        or manifest.get("output_sha256") != file_checksum(data_path)
    ):
        raise PullError("existing output differs; choose a new release")
    return list(read_jsonl(data_path))


def publish(destination, records, manifest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pull-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "export"
        write_export(staged, records, manifest)
        # POSIX rename replaces the empty init-data placeholder and rejects nonempty targets.
        staged.rename(destination)


def failure(exc):
    cause = exc
    while cause:
        response = getattr(cause, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(cause, AccessBlocked) or status in (401, 403) or type(cause).__name__ == "GatedRepoError":
            return "BLOCKED", "Hugging Face access denied; check the account and dataset terms"
        cause = cause.__cause__ or cause.__context__
    if isinstance(exc, PullError):
        return "FAIL", str(exc)
    return "FAIL", type(exc).__name__


def run_sources(config, names, data_root, mode, benchmark_hash=None, screen=None, adjudicator=None, *, initial_seen=(), excluded_ids=(), export_dir="external", on_publish=None):
    failed, seen = False, set(initial_seen)
    smoke = mode == "smoke"
    for name in names:
        spec = config["sources"][name]
        try:
            if mode == "check":
                fs, paths, _ = hub_files(spec)
                with fs.open(paths[0], "rb") as stream:
                    if not stream.read(1):
                        raise PullError("pinned source is empty")
                print(f"{name}: PASS (access)")
                continue
            identity = {
                **({"training_exclusion_sha256": config["training_exclusion_sha256"]} if "training_exclusion_sha256" in config else {}),
                "release": config["release"],
                "seed": config["seed"],
                "source": spec,
                "benchmark_checksums_sha256": benchmark_hash,
                "embedding": config["embedding"],
                "implementation_sha256": config["implementation_sha256"],
                "adjudicator_identity": config.get("adjudicator_identity"),
            }
            destination = data_root / export_dir / name
            if config["release"] != "v1":
                destination /= config["release"]
            if not smoke and destination.is_dir() and any(destination.iterdir()):
                records = reuse_export(destination, identity)
                seen.update(normalize_prompt(prompt) for row in records for prompt in prompts_from(row))
                print(f"{name}: PASS ({len(records)} rows reused)")
                continue
            rows, counts, rejected, occupied = collect(name, spec, config["seed"], smoke, seen, screen, adjudicator, excluded_ids=excluded_ids)
            expected = min(SMOKE_ROWS, sum(spec["quotas"].values())) if smoke else sum(spec["quotas"].values())
            summary = f"{len(rows)}/{expected} rows, selected={dict(counts)}, rejected={dict(rejected)}"
            if len(rows) != expected:
                raise PullError(f"quota shortfall ({summary})")
            manifest = {
                "identity": identity,
                "row_count": len(rows),
                "counts_by_stratum": dict(counts),
                "rejected": dict(rejected),
                "attribution": spec.get("attribution", spec["repo"]),
            }
            if smoke:
                with TemporaryDirectory(prefix="singlish-external-smoke-") as temporary:
                    directory = Path(temporary) / name
                    write_export(directory, rows, manifest)
                    if reuse_export(directory, identity) != rows:
                        raise PullError("temporary export failed round-trip validation")
            else:
                publish(destination, rows, manifest)
                if on_publish:
                    on_publish()
            seen.update(occupied)
            print(f"{name}: PASS ({summary})", flush=True)
        except Exception as exc:
            label, detail = failure(exc)
            print(f"{name}: {label} ({detail})", flush=True)
            failed = True
            if mode == "full":
                break
    return not failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    parser.add_argument("--source", choices=TRANSFORMS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args(argv)
    if args.source and not (args.smoke or args.check):
        parser.error("--source requires --smoke or --check")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not re.fullmatch(r"v[1-9]\d*", config["release"]):
        parser.error("release must be v1, v2, and so on")
    config["implementation_sha256"] = checksum(json_bytes([
        file_checksum(Path(__file__)),
        file_checksum(ROOT / "src/singlish/data/decontaminate.py"),
        file_checksum(ROOT / "uv.lock"),
    ]))
    names = (args.source,) if args.source else tuple(config["sources"])
    data_root = args.data_root
    if args.smoke:
        return int(not run_sources(config, names, data_root, "smoke"))
    access_ok = run_sources(config, names, data_root, "check")
    try:
        references, digest = load_benchmarks(data_root / "benchmarks", config["benchmark_splits"])
    except (OSError, ValueError, PullError) as exc:
        print(f"benchmarks: BLOCKED ({failure(exc)[1]})")
        return 1
    print(f"benchmarks: PASS ({len(references)} prompts)")
    if args.check or not access_ok:
        return int(not access_ok)
    lock_path = data_root / "external" / ".pull.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("external pull: BLOCKED (a full pull is already running)")
            return 1
        try:
            screen = BenchmarkScreen(references, E5Encoder(config["embedding"]), config["embedding"]["threshold"])
        except Exception as exc:
            print(f"embedding screen: FAIL ({failure(exc)[1]})")
            return 1
        adjudicator = None
        if config.get("adjudicate_semantic_matches", False):
            from singlish.eval.judge import QualityJudge
            adjudicator_client = QualityJudge(config.get("judge", {}))
            adjudicator = adjudicator_client.contamination
            config["adjudicator_identity"] = adjudicator_client.identity
        return int(not run_sources(config, names, data_root, "full", digest, screen, adjudicator))


if __name__ == "__main__":
    raise SystemExit(main())
