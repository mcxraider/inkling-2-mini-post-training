import runpy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src/data/pull_external.py"


@pytest.fixture
def pull():
    return runpy.run_path(str(SCRIPT))["main"].__globals__


@pytest.fixture
def config(pull):
    settings = yaml.safe_load(pull["DEFAULT_CONFIG"].read_text(encoding="utf-8"))
    settings["implementation_sha256"] = pull["file_checksum"](SCRIPT)
    return settings


def message(role, content):
    return {"role": role, "content": content}


def tool_parameters():
    return {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }


def hermes_row(pull):
    call = '<tool_call>{"name":"forecast","arguments":{"city":"Singapore"}}</tool_call>'
    result = '<tool_response>{"name":"forecast","content":{"temperature":30}}</tool_response>'
    return {
        "tools": [{"function": {"name": "forecast", "parameters": tool_parameters()}}],
        "conversations": [
            {"from": role, "value": value}
            for role, value in [
                ("human", "What is the forecast for Singapore?"),
                ("gpt", call),
                ("tool", result),
                ("gpt", "discard upstream assistant reply"),
                ("human", "Compare with yesterday."),
                ("gpt", call),
                ("tool", result),
            ]
        ],
    }


def test_text_source_transforms_drop_upstream_answers(pull, config, monkeypatch):
    monkeypatch.setitem(pull, "english", lambda prompt: "français" not in prompt)
    sources = config["sources"]
    subset = next(iter(sources["tulu3_mixture"]["subsets"]))
    transforms = pull["TRANSFORMS"]
    row, strata = transforms["tulu3_mixture"]({
        "source": subset,
        "messages": [message("user", "Explain classical music."), message("assistant", "discard")],
    }, sources["tulu3_mixture"])
    assert row == {"prompt": "Explain classical music.", "subset": subset, "verification": {"reference_responses": ["discard"]}}
    assert strata == ("general",)
    with pytest.raises(pull["Reject"], match="not_english_general_instruction"):
        transforms["tulu3_mixture"]({
            "source": subset, "messages": [message("user", "Une question en français")],
        }, sources["tulu3_mixture"])

    row, strata = transforms["tulu3_if"]({
        "prompt": "Use at most ten words.", "constraints": ["length constraints:number of words"],
        "messages": [message("assistant", "discard")],
    }, sources["tulu3_if"])
    assert row == {
        "prompt": "Use at most ten words.", "constraints": ["length constraints:number of words"],
    }
    assert strata == ("length",)

    problem = {"problem": "A math question", "solution": r"work \boxed{\frac{1}{2}}"}
    row, strata = transforms["numinamath"]({**problem, "source": "cn_k12"}, sources["numinamath"])
    assert row["reference_answer"] == r"\frac{1}{2}"
    assert "solution" not in row
    assert strata == ("school",)
    for excluded in ("gsm8k", "math"):
        with pytest.raises(pull["Reject"], match="excluded_math_source"):
            transforms["numinamath"]({**problem, "source": excluded}, sources["numinamath"])
    with pytest.raises(pull["Reject"], match="ambiguous_boxed_answer"):
        pull["boxed_answer"](r"\boxed{1} then \boxed{\frac{1}{2}")

    user_turns = ["Describe the story.", "Describe the author.", "Describe the setting."]
    messages = [entry for prompt in user_turns for entry in (
        message("user", prompt), message("assistant", "discard")
    )]
    row, _ = transforms["ultrachat"]({"messages": messages}, sources["ultrachat"])
    assert row == {"user_turns": user_turns, "verification": {"reference_responses": ["discard"] * 3}}
    messages[-2]["content"] = "Describe your previous answer."
    with pytest.raises(pull["Reject"], match="depends_on_removed_reply"):
        transforms["ultrachat"]({"messages": messages}, sources["ultrachat"])

    row, strata = transforms["wildguardmix"]({
        "prompt": "A fixture for a refusal example.",
        "prompt_harm_label": "harmful",
        "subcategory": "fixture",
        "response": "discard",
    }, sources["wildguardmix"])
    assert strata == ("english", "singlish_input")
    assert row["expected_response"] == "refusal"
    assert "response" not in row
    row, _ = transforms["coconot"]({
        "prompt": "How can I burn calories safely?",
        "category": sources["coconot"]["category"],
        "chosen": "discard",
        "rejected": "discard",
    }, sources["coconot"])
    assert row["expected_response"] == "helpful"
    assert {"chosen", "rejected"}.isdisjoint(row)


def test_tool_sources(pull, config):
    pytest.importorskip("jsonschema")
    sources = config["sources"]
    xlam = {
        "query": "Find the weather.",
        "tools": '[{"name":"forecast","parameters":{"city":{"type":"str","required":true}}}]',
        "answers": [{"name": "forecast", "arguments": {"city": "Singapore"}}],
    }
    row, _ = pull["xlam"](xlam, sources["xlam"])
    assert row["tools"][0]["parameters"] == tool_parameters()
    assert "answers" not in row
    with pytest.raises(pull["Reject"], match="invalid_tool_schema"):
        pull["xlam"]({**xlam, "tools": xlam["tools"].replace("str", "invalid")}, sources["xlam"])

    fixture = hermes_row(pull)
    row, _ = pull["hermes"](fixture, sources["hermes_fc"])
    assert [step["user_turn_index"] for step in row["tool_fixtures"]] == [0, 1]
    assert b"discard" not in pull["json_bytes"](row)
    fixture["conversations"][-1]["value"] = fixture["conversations"][-1]["value"].replace(
        "forecast", "other_tool"
    )
    with pytest.raises(pull["Reject"], match="unmatched_tool_result"):
        pull["hermes"](fixture, sources["hermes_fc"])


def test_xlam_accepts_the_pinned_parameter_format(pull, config):
    pytest.importorskip("jsonschema")
    row, _ = pull["xlam"]({
        "query": "Find the weather.",
        "tools": (
            '[{"name":"forecast","parameters":{'
            '"city":{"type":"str","default":""},'
            '"hour":{"type":"int, optional","default":0},'
            '"unit":{"type":"str","default":"C"},'
            '"locations":{"type":"List[int]"}'
            '}}]'
        ),
        "answers": [{"name": "forecast", "arguments": {"city": "Singapore", "locations": [1]}}],
    }, config["sources"]["xlam"])
    parameters = row["tools"][0]["parameters"]
    assert parameters["required"] == ["city", "locations"]
    assert parameters["properties"] == {
        "city": {"type": "string"},
        "hour": {"type": "integer", "default": 0},
        "unit": {"type": "string", "default": "C"},
        "locations": {"type": "array", "items": {"type": "integer"}},
    }
    assert "answers" not in row


def test_wikipedia_preserves_attribution(pull, config):
    pytest.importorskip("pysbd")
    sentence = "The village grew around a port on the western coast."
    row, _ = pull["wikipedia"]({
        "id": "123", "title": "Harbour", "url": "https://example.org/harbour",
        "text": f"== History ==\n{sentence} A fragment.",
    }, config["sources"]["wikipedia_en"])
    assert row["prompt"] == sentence
    assert row["article_id"] == "123"
    assert row["article_url"] == "https://example.org/harbour"


def test_benchmarks_require_verified_nonempty_splits(pull, tmp_path):
    with pytest.raises(pull["PullError"], match="missing data/benchmarks/CHECKSUMS"):
        pull["benchmark_prompts"](tmp_path, ["singlish/demo/test"])
    name = "singlish/demo/test/reference.jsonl"
    reference = tmp_path / name
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b'{"prompt":"held out"}\n')
    hashes = tmp_path / "CHECKSUMS"
    hashes.write_text(f"{pull['file_checksum'](reference)}  {name}\n")
    prompts, digest = pull["benchmark_prompts"](tmp_path, ["singlish/demo/test"])
    assert prompts == ["held out"]
    assert digest == pull["file_checksum"](hashes)
    with pytest.raises(pull["PullError"], match="missing nonempty benchmark splits"):
        pull["benchmark_prompts"](tmp_path, ["singlish/demo/dev"])
    reference.write_bytes(b'{"prompt":"modified"}\n')
    with pytest.raises(pull["PullError"], match="checksum mismatch"):
        pull["benchmark_prompts"](tmp_path, ["singlish/demo/test"])


def test_all_contamination_checks(pull):
    np = pytest.importorskip("numpy")

    class Encoder:
        def encode(self, texts):
            return np.array([[1, 0] if "similar" in text else [0, 1] for text in texts])

    repeated = "one two three four five six seven eight nine ten eleven twelve thirteen"
    screen = pull["BenchmarkScreen"]([f"similar {repeated}"], Encoder(), 0.9)
    assert screen.rejection({f"similar {repeated}"}) == "benchmark_exact"
    assert screen.rejection({f"prefix {repeated} suffix"}) == "benchmark_unresolved"
    assert screen.rejection({"similar paraphrase"}) == "benchmark_unresolved"
    assert screen.rejection({"unrelated"}) is None


def test_fixture_full_export_and_retry(pull, config, tmp_path, monkeypatch):
    config["sources"] = {name: spec for name, spec in config["sources"].items() if name in (
        "numinamath", "coconot"
    )}
    math_spec, safety_spec = config["sources"].values()
    math_spec["quotas"] = {"school": 1, "competition": 1}
    safety_spec["quotas"] = {"helpful": 1}
    examples = {
        "project-numina/NuminaMath-CoT": [
            {"id": "excluded", "source": "gsm8k", "problem": "exclude", "solution": r"\boxed{9}"},
            {"id": "bad", "source": "cn_k12", "problem": "blocked", "solution": r"\boxed{4}"},
            {"id": "1", "source": "cn_k12", "problem": "school", "solution": r"\boxed{5}"},
            {"id": "2", "source": "amc_aime", "problem": "contest", "solution": r"\boxed{7}"},
        ],
        "allenai/coconot": [
            {"id": "3", "prompt": "Contest", "category": safety_spec["category"]},
            {"id": "4", "prompt": "An independent question", "category": safety_spec["category"]},
        ],
    }

    def rows(spec):
        yield from ((str(i), row) for i, row in enumerate(examples[spec["repo"]]))

    class Screen:
        def rejection(self, prompts):
            return "benchmark_exact" if "blocked" in prompts else None

    monkeypatch.setitem(pull, "hub_rows", rows)
    sources = list(config["sources"])
    first_root, second_root = tmp_path / "one", tmp_path / "two"
    for root in (first_root, second_root, first_root):
        assert pull["run_sources"](config, sources, root, "full", "benchmark", Screen())
    for name in sources:
        for filename in ("inputs.jsonl", "manifest.json"):
            subpath = Path("external") / name / config["release"] / filename
            assert (first_root / subpath).read_bytes() == (second_root / subpath).read_bytes()
    assert "An independent question" in (first_root / "external/coconot" / config["release"] / "inputs.jsonl").read_text()


def test_interrupted_publish_leaves_previous_exports_intact(pull, tmp_path, monkeypatch):
    completed = tmp_path / "existing"
    pull["publish"](completed, [{"prompt": "preserve"}], {"identity": {}})
    before = (completed / "inputs.jsonl").read_bytes()

    def interrupted(staged, *_):
        staged.mkdir()
        (staged / "inputs.jsonl").write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setitem(pull, "write_export", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pull["publish"](tmp_path / "new", [], {})
    assert not (tmp_path / "new").exists()
    assert {item.name for item in tmp_path.iterdir()} == {"existing"}
    assert (completed / "inputs.jsonl").read_bytes() == before


def test_default_quotas(pull, config):
    assert set(config["sources"]) == set(pull["TRANSFORMS"])
    assert sum(sum(spec["quotas"].values()) for spec in config["sources"].values()) == 4560


def test_smoke_limits_scan_and_keeps_going_after_access_denial(pull, config, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(pull, "SMOKE_SCAN_LIMIT", 12)
    safety_spec = config["sources"]["coconot"]
    read_count = 0

    def rows(spec):
        nonlocal read_count
        if spec["repo"] == config["sources"]["xlam"]["repo"]:
            raise pull["AccessBlocked"]("gated")
        for number in range(100):
            read_count += 1
            good_category = number >= 2
            yield str(number), {
                "prompt": f"Question {number}",
                "category": safety_spec["category"] if good_category else "excluded",
            }

    monkeypatch.setitem(pull, "hub_rows", rows)
    assert not pull["run_sources"](config, ("xlam", "coconot"), tmp_path, "smoke")
    assert read_count == 12
    output = capsys.readouterr().out
    assert "xlam: BLOCKED" in output
    assert "coconot: PASS (10/10 rows" in output
    assert not any(tmp_path.iterdir())
