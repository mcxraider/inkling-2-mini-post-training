import json
from hashlib import sha256

import pytest

from singlish.data.decontaminate import BenchmarkScreen, load_benchmarks
from singlish.data.dedup import content_hash, deduplicate
from singlish.data.filters import diagnostics, evaluate_record
from singlish.data.verifiers import math_equivalent, verify_record
from singlish.eval.judge import SFTJudge, validate_quality


def example(identifier="one", task="en2sg", answer="Can lah."):
    return {"id": identifier, "mix": "singlish", "task": task, "subtype": "rewrite", "messages": [{"role": "user", "content": "Rewrite: I can do that."}, {"role": "assistant", "content": answer}]}


def quality(verdict="accept", **kwargs):
    return {"verdict": verdict, "scores": {key: 4.5 for key in ("semantic", "naturalness", "linguistic", "pragmatics", "instruction")}, "critical_errors": [], "reason": "Context supports the answer.", "confidence": "high", "verification_resolutions": [], **kwargs}


class Judge:
    def quality(self, record, warnings, verification=None):
        return validate_quality(quality(), record)

    def contamination(self, record, match):
        return {"verdict": "clear", "reason": "Different task."}

    def duplicate(self, a, b):
        return {"verdict": "distinct", "reason": "Different stance."}


def test_quality_weights_critical_errors_uncertainty_and_score_validation():
    row = example()
    assert validate_quality(quality(), row)["weighted_score"] == 4.5
    assert validate_quality(quality(critical_errors=["changed_meaning"]), row)["verdict"] == "reject"
    assert validate_quality(quality(confidence="low"), row)["verdict"] == "uncertain"
    value = quality()
    value["scores"]["semantic"] = 3.9
    assert validate_quality(value, row)["verdict"] == "reject"
    for bad in (True, float("nan"), 6):
        value = quality()
        value["scores"]["semantic"] = bad
        with pytest.raises(ValueError):
            validate_quality(value, row)


def test_particle_echo_length_language_flags_do_not_reject():
    row = example(answer="Can lah leh lor.")
    decision = evaluate_record(row, Judge())
    assert decision["verdict"] == "accept"
    assert any(warning["code"] == "particle_density" for warning in decision["warnings"])
    row["source_text"] = "I can do that."
    row["messages"][-1]["content"] = row["source_text"]
    assert any(warning["code"] == "echo" for warning in diagnostics(row))
    assert evaluate_record(row, Judge())["verdict"] == "accept"
    row.update(mix="neighbour", task="translate", language="Malay")
    assert any(warning["code"] == "language_confidence" for warning in diagnostics(row, lambda *_: .2))


def test_missing_requested_feature_not_quality_failure():
    row = example(answer="Tomorrow I go first.")
    row["features"] = [{"group": "common_particle", "item": "lah"}]
    assert evaluate_record(row, Judge())["verdict"] == "accept"


def test_schema_and_objective_failures_override_judge():
    row = example(task="math", answer=r"The answer is \boxed{3}.")
    row["verification"] = {"reference_answer": "2"}
    assert evaluate_record(row, Judge())["verdict"] == "reject"
    row["messages"][-1]["content"] = ""
    assert evaluate_record(row, Judge())["hard_failures"][0]["code"] == "schema_or_completeness"


def test_symbolic_math_and_unknown_constraints():
    assert math_equivalent(r"\frac{1}{2}", "0.5") is True
    assert math_equivalent("__import__('os')", "2") is None
    row = example(answer="One two three.")
    row["verification"] = {"constraints": [{"type": "max_words", "value": 2}]}
    assert verify_record(row)["status"] == "fail"
    row["verification"]["constraints"] = ["length constraints:number of words"]
    assert evaluate_record(row, Judge())["verdict"] == "uncertain"


def test_tool_reference_and_fixture_semantics():
    row = {"id": "tool", "task": "tool", "tools": [{"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}], "messages": [{"role": "user", "content": "Weather in Singapore?"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "weather", "arguments": '{"city":"Singapore"}'}}]}], "verification": {"reference_calls": [{"name": "weather", "arguments": {"city": "Singapore"}, "user_turn_index": 0}]}}
    assert verify_record(row)["status"] == "pass"
    row["verification"]["reference_calls"][0]["arguments"]["city"] = "Tokyo"
    assert verify_record(row)["status"] == "fail"
    row["verification"] = {}
    assert verify_record(row)["status"] == "uncertain"
    row["verification"] = {"expected_no_call": True}
    assert verify_record(row)["status"] == "fail"


def test_contamination_target_and_reasoning_screened_semantic_flags_adjudicated():
    class Encoder:
        def encode(self, texts):
            return [[1., 0.] for text in texts]
    row = example(answer="A distinct candidate.")
    row["messages"][-1]["reasoning_content"] = "secret benchmark reasoning that reproduces a distinctive benchmark computation and outcome"
    screen = BenchmarkScreen(["secret benchmark reasoning that reproduces a distinctive benchmark computation and outcome"], Encoder())
    assert any(match["location"].endswith("reasoning_content") and match["kind"] == "exact" for match in screen.matches(row))
    assert evaluate_record(row, Judge(), screen)["verdict"] == "reject"
    row["messages"][-1]["reasoning_content"] = "new reasoning"
    assert evaluate_record(row, Judge(), screen)["verdict"] == "accept"
    class Uncertain(Judge):
        def contamination(self, record, match):
            return {"verdict": "uncertain", "reason": "Cannot establish independence."}
    assert evaluate_record(row, Uncertain(), screen)["verdict"] == "reject"


def test_shared_benchmarks_load_answers_and_validate_checksums(tmp_path):
    directory = tmp_path / "singlish/demo/test"
    directory.mkdir(parents=True)
    path = directory / "rows.jsonl"
    payload = json.dumps({"prompt": "A held-out question", "answer": "A held-out answer"}).encode() + b"\n"
    path.write_bytes(payload)
    (tmp_path / "CHECKSUMS").write_text(f"{sha256(payload).hexdigest()}  singlish/demo/test/rows.jsonl\n")
    refs, checksum = load_benchmarks(tmp_path, ["singlish/demo/test"])
    assert len(refs) == 2 and checksum
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        load_benchmarks(tmp_path)


def test_duplicate_records_compare_targets_and_protect_contrasts():
    a, b = example("a"), example("b")
    assert content_hash(a) == content_hash(b)
    kept, log, groups = deduplicate([a, b], Judge())
    assert len(kept) == 1 and log[0]["reason"] == "exact_duplicate"
    b["messages"][-1]["content"] = "Can meh?"
    assert content_hash(a) != content_hash(b)
    class Encoder:
        def encode(self, texts):
            return [[1., 0.] for _ in texts]
    a["contrast_group_id"] = b["contrast_group_id"] = "contrast"
    kept, log, groups = deduplicate([a, b], Judge(), Encoder())
    assert len(kept) == 2 and log[-1]["reason"] == "protected_contrast"


def test_judge_blinds_generator_caches_and_retries_schema(tmp_path):
    calls = []
    def transport(system, payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"bad": True}
        return {"choices": [{"message": {"content": json.dumps(quality()), "reasoning_content": "Do not save this."}, "finish_reason": "stop"}], "usage": {"total_tokens": 10}}
    judge = SFTJudge({"model": "fixture-model"}, transport=transport, cache_dir=tmp_path)
    row = example()
    row.update(generator="teacher", features=[{"group": "common", "item": "lah"}], style="direct")
    assert judge.quality(row)["verdict"] == "accept"
    assert len(calls) == 2
    assert all("generator" not in call["example"] and "features" not in call["example"] for call in calls)
    assert judge.quality(row)["verdict"] == "accept" and len(calls) == 2
    assert "Do not save this" not in next(tmp_path.glob("*.json")).read_text()
    row["messages"][-1]["content"] = "Different answer."
    judge.quality(row)
    assert len(calls) == 3


def test_annotation_rejects_unobserved_taxonomy_ids():
    def transport(*_):
        return {"phenomena": ["invented:lah"], "particle_functions": [], "observed_register": "light", "observed_length": "short", "reason": "unsupported"}
    judge = SFTJudge({"model": "fixture-model", "max_attempts": 1}, transport=transport)
    with pytest.raises(ValueError, match="failed"):
        judge.annotate(example(), [{"group": "particles", "item": "lah"}])


def test_short_target_exact_overlap_needs_contextual_adjudication():
    row = example(task="math", answer="42")
    row["verification"] = {"reference_answer": "42"}
    screen = BenchmarkScreen([{"id": "other-problem:answer", "text": "42", "role": "assistant"}])
    assert screen.matches(row)[0]["kind"] == "exact_short"
    assert evaluate_record(row, Judge(), screen)["verdict"] == "accept"


def test_exact_dedup_preserves_case_sensitive_arguments_and_code():
    a, b = example("a", answer="Keep ID AbC."), example("b", answer="Keep ID abc.")
    assert content_hash(a) != content_hash(b)
    a["messages"][-1]["content"] = "if True:\n    return 1"
    b["messages"][-1]["content"] = "if True:\nreturn 1"
    assert content_hash(a) != content_hash(b)


def test_bad_judge_outputs_are_audited_without_hidden_reasoning(tmp_path):
    def transport(*_):
        return {"verdict": "bad", "scores": {"analysis": "hidden"}, "reasoning_content": "secret"}
    judge = SFTJudge({"model": "fixture-model", "max_attempts": 2}, transport=transport, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="failed after 2"):
        judge.quality(example())
    audit = json.loads(next(tmp_path.glob("*.failed-*.json")).read_text())
    assert len(audit["attempts"]) == 2
    assert "secret" not in json.dumps(audit) and "hidden" not in json.dumps(audit)


def test_invalid_embeddings_fail_closed():
    class Encoder:
        def encode(self, texts):
            return [[float("nan"), 0] for _ in texts]
    with pytest.raises(ValueError, match="non-finite"):
        BenchmarkScreen(["held out"], Encoder())


def test_judge_repetition_is_independent_and_resumable(tmp_path):
    calls = []
    def transport(*_):
        calls.append(True)
        return quality()
    judge = SFTJudge({"model": "fixture-model"}, transport=transport, cache_dir=tmp_path)
    row = example()
    original = judge.quality(row)
    assert judge.quality(row)["audit_key"] == original["audit_key"] and len(calls) == 1
    repeated = judge.quality(row, repeat=1)
    assert repeated["audit_key"] != original["audit_key"] and len(calls) == 2
    assert judge.quality(row, repeat=1)["audit_key"] == repeated["audit_key"] and len(calls) == 2
    fresh_judge = SFTJudge({"model": "fixture-model"}, transport=transport, cache_dir=tmp_path)
    assert fresh_judge.quality(row, repeat=1)["audit_key"] == repeated["audit_key"] and len(calls) == 2
    with pytest.raises(ValueError, match="nonnegative"):
        judge.quality(row, repeat=-1)


def authentic_record():
    row = example(answer="We can discuss it tomorrow.")
    row.update(source="authentic_grounded", input_source="human_authored", target_source="teacher_generated", source_id="local-1", source_group_id="chat-1", source_text="Tomorrow then say lah.", provenance={"rights_status": "approved", "license_or_consent": "Own contribution", "redaction_reviewed": True})
    row["messages"][0]["content"] = "What does this mean? Tomorrow then say lah."
    return row


def test_manual_authentic_import_checks_rights_before_judge_api():
    class NoAPI:
        def quality(self, *args, **kwargs):
            raise AssertionError("Invalid provenance must not reach the judge.")
    row = authentic_record()
    assert evaluate_record(row, Judge())["verdict"] == "accept"
    for field, value in (("rights_status", "unknown"), ("redaction_reviewed", False), ("license_or_consent", True)):
        invalid = authentic_record()
        invalid["provenance"][field] = value
        decision = evaluate_record(invalid, NoAPI())
        assert decision["verdict"] == "reject" and decision["hard_failures"][0]["code"] == "source_provenance"
    row = authentic_record()
    row["messages"][0]["content"] = "What does this mean? Tomorrow can talk lah."
    assert evaluate_record(row, NoAPI())["verdict"] == "reject"


def test_manual_wikipedia_import_preserves_attribution_and_source_wording():
    from singlish.data.provenance import validate_provenance
    row = example(task="translate", answer="Les chats sont des mammifères.")
    row.update(source="public_dataset", input_source="public_dataset", source_id="wiki1", source_group_id="wikipedia:1", source_text="Cats are mammals.", provenance={"article_id": "1", "article_url": "https://en.wikipedia.org/wiki/Cat"}, subtype="en_to_target")
    row["messages"][0]["content"] = "Translate into French: Cats are mammals."
    validate_provenance(row)
    row["messages"][0]["content"] = "Translate into French: Cats are reptiles."
    with pytest.raises(ValueError, match="wording"):
        validate_provenance(row)
    row["subtype"] = "target_to_en"
    row["verification"] = {"reference_answer": "Cats are mammals.", "source_text": "Translate into English: Les chats sont des mammifères.", "translation_requires_reference_check": True}
    row["messages"][0]["content"] = row["verification"]["source_text"]
    validate_provenance(row)
    row["messages"][0]["content"] = "Translate into English: Les chats sont des reptiles."
    with pytest.raises(ValueError, match="wording changed"):
        validate_provenance(row)


def test_benchmark_vectors_are_cached_as_a_matrix():
    import numpy as np
    class Encoder:
        def encode(self, texts):
            return [[1., 0.] for _ in texts]
    screen = BenchmarkScreen(["a distinctive held out benchmark question"], Encoder())
    assert isinstance(screen.vectors, np.ndarray) and screen.vectors.dtype == np.float32
    matrix = screen.vectors
    screen.matches(example())
    screen.matches(example(answer="Another answer."))
    assert screen.vectors is matrix


def test_output_block_does_not_make_records_look_alike():
    from singlish.data.answer_format import OUTPUT_BLOCK
    from singlish.data.dedup import semantic_text, shingles
    plain = {"messages": [{"role": "user", "content": "Translate this pls."}, {"role": "assistant", "content": "Ok."}]}
    with_block = {"messages": [{"role": "user", "content": "Translate this pls.\n\n" + OUTPUT_BLOCK}, {"role": "assistant", "content": "Ok."}]}
    assert semantic_text(plain) == semantic_text(with_block)
    assert shingles(plain) == shingles(with_block)


def test_benchmark_copies_are_found_through_the_output_block():
    from singlish.data.answer_format import OUTPUT_BLOCK
    from singlish.data.decontaminate import record_texts
    record = {"messages": [{"role": "user", "content": "What is the capital of France?\n\n" + OUTPUT_BLOCK}]}
    assert record_texts(record)[0]["text"] == "What is the capital of France?"
