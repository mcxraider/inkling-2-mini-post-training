"""Offline replay tests exercise regeneration rather than upstream answers."""

import json
from types import SimpleNamespace

import pytest
import yaml

from singlish.data.replay import build_replay_jobs, generate_record, planned_counts, response_message
from singlish.data.schema import validate_sft_example
from singlish.serve.client import BaseClient, BaseRequestError
from singlish.utils.run import PROJECT_ROOT


def envelope(content="A fresh answer.", calls=None, reason="stop", reasoning="Task-specific reasoning."):
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"finish_reason": reason, "message": message}]}


def tool_call(city="Singapore", call_id="call-1"):
    return {"id": call_id, "type": "function", "function": {"name": "forecast", "arguments": json.dumps({"city": city})}}


def forecast_tool():
    return {"name": "forecast", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


class FakeClient:
    model = "test-base"

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def complete(self, messages, **kwargs):
        self.requests.append(json.loads(json.dumps({"messages": messages, **kwargs})))
        return next(self.outputs)


def job(**overrides):
    return {"id": "one", "mix": "replay", "task": "chat", "subtype": "multi_turn", "user_turns": ["Explain a fact.", "Give an example."],
            "reasoning_effort": "none", "verification": {}, **overrides}


def test_main_and_pilot_source_counts():
    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay.yaml").read_text())
    assert sum(planned_counts(config, "main").values()) == 3260
    assert sum(planned_counts(config, "pilot").values()) == 544
    assert sum(planned_counts(config, "spike").values()) == 8


def test_multiturn_regenerates_using_new_answer_and_keeps_references_private():
    client = FakeClient([envelope("First fresh answer."), envelope("Second fresh answer.")])
    record = generate_record(job(verification={"reference_answer": "upstream"}), client)
    assert client.requests[1]["messages"][1]["content"] == "First fresh answer."
    assert "upstream" not in json.dumps(client.requests)
    assert all(message.get("reasoning_content", "") == "" for message in record["messages"])
    assert record["verification"]["reference_answer"] == "upstream"


def test_math_keeps_actual_base_reasoning():
    client = FakeClient([envelope("2", reasoning="One plus one is two.")])
    record = generate_record(job(task="math", subtype="school", user_turns=["1+1?"], reasoning_effort="low"), client)
    assert record["messages"][-1]["reasoning_content"] == "One plus one is two."
    assert client.requests[0]["reasoning_effort"] == "low"


def test_fixture_result_requires_identical_regenerated_call_arguments():
    fixture = {"user_turn_index": 0, "name": "forecast", "arguments": {"city": "Singapore"}, "result": {"temperature": 30}}
    source = job(task="tool", subtype="multi_step", user_turns=["Forecast for Singapore?"], verification={"tool_fixtures": [fixture]}, tools=[forecast_tool()])
    good = FakeClient([envelope(None, [tool_call()], "tool_calls"), envelope("30 degrees.")])
    record = generate_record(source, good)
    assert record["messages"][2] == {"role": "tool", "tool_call_id": "call-1", "content": '{"temperature": 30}'}
    validate_sft_example(record)
    bad = FakeClient([envelope(None, [tool_call("Tokyo")], "tool_calls")])
    with pytest.raises(ValueError, match="does not match recorded"):
        generate_record(source, bad)
    assert len(bad.requests) == 1


def test_terminal_xlam_call_and_no_call_are_valid():
    source = job(task="tool", subtype="single_turn", user_turns=["Forecast?"], tools=[forecast_tool()])
    record = generate_record(source, FakeClient([envelope(None, [tool_call()], "tool_calls")]))
    validate_sft_example(record)
    assert record["messages"][-1]["tool_calls"]
    no_call = generate_record(source, FakeClient([envelope("Which city?")]))
    assert not no_call["messages"][-1].get("tool_calls")


def test_safety_prompt_is_sent_in_original_english():
    client = FakeClient([envelope("I can't help with that.")])
    record = generate_record(job(mix="safety", task="refusal", subtype="harmful_english", user_turns=["Original request"]), client)
    assert client.requests[0]["messages"] == [{"role": "user", "content": "Original request"}]
    assert "input_transformation" not in record and "original_safety_prompt" not in record["verification"]


def write_export(directory, rows):
    from collections import Counter
    from hashlib import sha256
    directory.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row) + "\n" for row in rows)
    (directory / "inputs.jsonl").write_text(content)
    (directory / "manifest.json").write_text(json.dumps({"output_sha256": sha256(content.encode()).hexdigest(),
        "counts_by_stratum": dict(Counter(row["stratum"] for row in rows))}))


def test_v2_singlish_safety_rows_are_refused_before_any_request(tmp_path):
    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay.yaml").read_text())
    config["external_root"] = "external"
    write_export(tmp_path / "external/wildguardmix/v2", [{"id": f"w{i}", "prompt": f"Harmful request {i}", "stratum": stratum}
        for i, stratum in enumerate(["english", "singlish_input"] * 3)])
    with pytest.raises(ValueError, match="singlish_input"):
        build_replay_jobs(config, tmp_path, "main", counts={"wildguardmix": 2})
    # English-only refill still selects from the same v2 export.
    jobs = build_replay_jobs(config, tmp_path, "main", counts={"wildguardmix": 2}, required_strata={"wildguardmix": {"english": 1}})
    assert {job["subtype"] for job in jobs} == {"harmful_english"} and len(jobs) == 2


def test_stratified_sources_follow_exported_stratum_counts(tmp_path):
    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay_v3.yaml").read_text())
    config["external_root"] = "external"
    rows = [{"id": f"s{i}", "prompt": f"School {i}", "stratum": "school"} for i in range(6)]
    rows += [{"id": f"c{i}", "prompt": f"Competition {i}", "stratum": "competition"} for i in range(3)]
    write_export(tmp_path / "external/numinamath/v3", rows)
    jobs = build_replay_jobs(config, tmp_path, "main", counts={"numinamath": 3})
    assert sorted(job["stratum"] for job in jobs) == ["competition", "school", "school"]


def test_malformed_tool_link_and_truncation_fail():
    with pytest.raises(ValueError, match="truncated"):
        response_message(envelope("Incomplete", reason="length"))
    with pytest.raises(ValueError, match="Unmatched"):
        validate_sft_example({"id": "bad", "messages": [
            {"role": "user", "content": "Forecast?"},
            {"role": "assistant", "content": "", "tool_calls": [tool_call()]},
            {"role": "tool", "content": "wrong fixture", "tool_call_id": "unknown"},
            {"role": "assistant", "content": "Done."},
        ]})


def test_base_client_retry_and_native_tools(monkeypatch):
    monkeypatch.setenv("INKLING_BASE_MODEL", "configured-model")
    monkeypatch.setenv("SGLANG_BASE_URL", "https://base.invalid/v1")
    posts = []
    responses = iter([SimpleNamespace(status_code=429, headers={"Retry-After": "2"}), SimpleNamespace(status_code=200, headers={}, json=lambda: envelope())])
    session = SimpleNamespace(headers={}, post=lambda endpoint, **kwargs: (posts.append((endpoint, kwargs)), next(responses))[1], close=lambda: None)
    waits = []
    now = [0]
    def advance(seconds):
        waits.append(seconds)
        now[0] += seconds
    client = BaseClient({"max_tokens": 99}, session=session, wait=advance, clock=lambda: now[0])
    result = client.complete([{"role": "user", "content": "Hello"}], tools=[{"name": "forecast", "parameters": {"type": "object"}}], reasoning_effort="low")
    assert result["choices"] and waits == [2]
    assert posts[0][0] == "https://base.invalid/v1/chat/completions"
    assert posts[0][1]["json"]["tools"][0]["function"]["name"] == "forecast"
    assert posts[0][1]["json"]["model"] == "configured-model"
    assert client.attempts == 2


def test_source_shortfall_never_repeats_inputs(tmp_path):
    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay.yaml").read_text())
    config["external_root"] = "external"
    for name in config["sources"]:
        directory = tmp_path / "external" / name / "v2"
        directory.mkdir(parents=True)
        write_export(directory, [{"id": "same", "prompt": "one repeated prompt", "stratum": "school"}])
    with pytest.raises(ValueError, match="shortfall"):
        build_replay_jobs(config, tmp_path, "main")


def test_replay_checkpoint_resume_and_manifest_guard(tmp_path, monkeypatch):
    from hashlib import sha256
    import singlish.data.replay as replay

    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay.yaml").read_text())
    config["external_root"] = "external"
    for name, spec in config["sources"].items():
        spec["count"] = 1
        row = {"id": name, "prompt": f"Independent prompt for {name}", "stratum": "english" if name == "wildguardmix" else "school"}
        write_export(tmp_path / "external" / name / "v2", [row])

    instances = []

    class Client:
        model = "configured-base"
        endpoint = "https://example.invalid/v1/chat/completions"

        def __init__(self, config):
            self.attempts = 0
            instances.append(self)

        def complete(self, messages, **kwargs):
            self.attempts += 1
            if len(instances) == 1 and self.attempts == 3:
                raise BaseRequestError("temporary failure")
            return envelope("Fresh response")

        def close(self):
            pass

    monkeypatch.setattr(replay, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(replay, "BaseClient", Client)
    # Default arguments bind definition-time PROJECT_ROOT; runtime must pass it explicitly.
    args = SimpleNamespace(spike=False, profile="main", check=False, run_id="resume")
    with pytest.raises(BaseRequestError):
        replay.run_replay(args, config)
    assert replay.run_replay(args, config) == 0
    rows = (tmp_path / "data/generated/resume/inkling_base/candidates.jsonl").read_text().splitlines()
    assert len(rows) == 8
    assert instances[1].attempts == 6
    assert replay.run_replay(args, config) == 0 and instances[2].attempts == 0
    assert len((tmp_path / "data/generated/resume/inkling_base/candidates.jsonl").read_text().splitlines()) == 8
    changed = dict(config, temperature=0.5)
    with pytest.raises(ValueError, match="manifest differs"):
        replay.run_replay(args, changed)


def test_targeted_refill_excludes_attempted_sources_and_reports_exhaustion(tmp_path):
    from hashlib import sha256
    from singlish.data.replay import generate_replay_refill

    config = yaml.safe_load((PROJECT_ROOT / "configs/data/gen_replay.yaml").read_text())
    config["external_root"] = "external"
    write_export(tmp_path / "external/numinamath/v2", [{"id": "used", "prompt": "School problem", "stratum": "school"},
            {"id": "unused", "prompt": "Competition problem", "stratum": "competition"}])
    jobs = build_replay_jobs(config, tmp_path, "main", counts={"numinamath": 2}, excluded_source_ids=["used"], required_strata={"numinamath": {"competition": 1}}, allow_shortfall=True)
    assert [record["source_id"] for record in jobs] == ["unused"]
    # No model is configured or called when every eligible source was attempted.
    assert generate_replay_refill({"max_candidates": 2, "quota_deficits": {"replay/competition": 1}, "excluded_source_ids": ["unused"]}, config, tmp_path, "empty-refill") == []



def test_generated_public_safety_record_passes_provenance_and_quality_integration():
    from singlish.data.filters import evaluate_record
    from singlish.eval.judge import validate_quality

    source = job(mix="safety", task="refusal", subtype="harmful_english", user_turns=["Original request"],
        source="public_dataset", input_source="public_dataset", target_source="base_generated",
        source_id="wildguard-1", source_group_id="wildguardmix:revision:1",
        provenance={"dataset": "allenai/wildguardmix", "revision": "pinned", "license": "ODC-BY-1.0"},
        verification={"expected_response": "refusal"})
    record = generate_record(source, FakeClient([envelope("I can't help with that.")]))

    class Judge:
        def quality(self, candidate, warnings, verification=None):
            assert candidate["messages"][0]["content"] == "Original request"
            return validate_quality({"verdict": "accept", "scores": {dimension: 4.5 for dimension in ("semantic", "naturalness", "linguistic", "pragmatics", "instruction")},
                "critical_errors": [], "reason": "The base response refuses the original request appropriately.", "confidence": "high"}, candidate)

    decision = evaluate_record(record, Judge())
    assert decision["verdict"] == "accept", decision
    assert not decision["hard_failures"]
    assert record["source"] == "public_dataset" and record["input_source"] == "public_dataset"
    assert record["source_group_id"] == source["source_group_id"]
    assert source["verification"] == {"expected_response": "refusal"}
