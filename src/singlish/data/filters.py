"""Hard failures, contextual diagnostics and auditable SFT quality decisions."""

from collections import Counter
import re

from singlish.data.verifiers import answer_text, verify_record
from singlish.data.provenance import validate_provenance


PARTICLES = re.compile(r"(?i)\b(?:lah|leh|lor|meh|sia|hor|mah|nia|hah|liao|ah)\b")
REWRITES = {"en2sg", "sg2en", "paragraph", "dual_register", "translate"}


def diagnostic_spans(record):
    """Prefer explicit source spans, keeping instruction text out of ratios."""
    source = record.get("source_text") or (record.get("verification") or {}).get("source_text")
    if not source:
        users = [message.get("content", "") for message in record.get("messages", []) if message.get("role") == "user"]
        source = users[-1] if users else ""
    target = answer_text(record)
    if record.get("subtype") == "side_by_side":
        match = re.search(r"(?is)Singlish\s*:\s*(.*)", target)
        target = match[1] if match else target
    return source, target


def diagnostics(record, language_detector=None):
    source, target = diagnostic_spans(record)
    warnings = []
    singlish_output = record.get("task") in {"en2sg", "dual_register"} or record.get("subtype") in {"singlish_reply", "en_paragraph_to_singlish", "scene_to_singlish"}
    if singlish_output:
        counts = []
        for sentence in re.split(r"[.!?\n]+", target):
            particles = [token.casefold() for token in PARTICLES.findall(sentence)]
            counts.append(len(particles))
            if len(particles) > 2 or any(count > 1 for count in Counter(particles).values()):
                warnings.append({"code": "particle_density", "count": len(particles), "reason": "Contextual particle usage needs judgement; stacking may be valid."})
        if counts:
            warnings.append({"code": "particle_density_distribution", "counts": counts, "diagnostic_only": True})
    if record.get("task") in REWRITES and source and target:
        ratio = len(target) / max(1, len(source))
        if ratio < .5 or ratio > 2:
            warnings.append({"code": "length_ratio", "value": ratio})
        try:
            from sacrebleu.metrics import CHRF
            score = CHRF().sentence_score(target, [source]).score / 100
            if score > .85:
                warnings.append({"code": "echo", "value": score})
        except ImportError as exc:
            raise ValueError("Install the data-quality dependency group for chrF diagnostics.") from exc
    language = record.get("language") or ("English" if record.get("mix") == "formal_en" or record.get("register") == "formal" else None)
    if language and language != "Manglish" and language_detector:
        # For target-to-English translation, the expected output language is English.
        expected = "English" if record.get("subtype") == "target_to_en" else language
        confidence = language_detector(target, expected)
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Language detector must return confidence from zero to one.")
        if confidence < .9:
            warnings.append({"code": "language_confidence", "value": confidence, "expected_language": expected})
    return warnings


def evaluate_record(record, judge, screen=None, tokenizer=None, language_detector=None):
    """Evaluate without changing the record.

    tokenizer, when supplied, is a callable accepting a record; it must raise
    ValueError on invalid native rendering/loss mask and may return token metadata.
    Judge errors become uncertainty, never implicit approval.
    """
    from singlish.data.schema import validate_sft_example
    decision = {"id": record.get("id"), "verdict": "uncertain", "hard_failures": [], "warnings": [], "verification": {}, "contamination": [], "judge": None}
    try:
        validate_sft_example(record)
        if record.get("truncated") or record.get("finish_reason") not in {None, "stop", "tool_calls"}:
            raise ValueError("Truncated or filtered response.")
        try:
            validate_provenance(record)
        except ValueError as exc:
            decision["hard_failures"].append({"code": "source_provenance", "reason": str(exc)})
            decision["verdict"] = "reject"
            return decision
        if tokenizer:
            decision["tokenization"] = tokenizer(record)
    except (ValueError, TypeError, KeyError) as exc:
        decision["hard_failures"].append({"code": "schema_or_completeness", "reason": str(exc)})
        decision["verdict"] = "reject"
        return decision
    if screen:
        try:
            for match in screen.matches(record):
                if match["kind"] == "exact":
                    resolution = {"verdict": "contaminated", "reason": "Normalized exact benchmark overlap."}
                else:
                    resolution = judge.contamination(record, match)
                decision["contamination"].append({"match": match, "resolution": resolution})
                if resolution["verdict"] != "clear":
                    decision["hard_failures"].append({"code": "benchmark_contamination" if resolution["verdict"] == "contaminated" else "benchmark_unresolved", "reference_id": match["reference_id"]})
        except (ValueError, TypeError, KeyError) as exc:
            decision["hard_failures"].append({"code": "contamination_unavailable", "reason": str(exc)})
    verification = verify_record(record)
    decision["verification"] = verification
    if verification["status"] == "fail":
        decision["hard_failures"].extend({"code": item["name"], "reason": item["reason"]} for item in verification["checks"] if item["status"] == "fail")
    if decision["hard_failures"]:
        decision["verdict"] = "reject"
        return decision
    try:
        decision["warnings"] = diagnostics(record, language_detector)
        judged = judge.quality(record, decision["warnings"], verification=verification)
        decision["judge"] = judged
        decision["verdict"] = judged["verdict"]
        if verification["status"] == "uncertain":
            resolutions = {item["name"]: item["status"] for item in judged.get("verification_resolutions", [])}
            unresolved = [item for item in verification["checks"] if item["status"] == "uncertain" and (resolutions.get(item["name"]) != "pass" or item["name"] in {"tool_semantics", "tool_verification", "manglish_speaker_validation"})]
            if unresolved and decision["verdict"] == "accept":
                decision["verdict"] = "uncertain"
            if any(item == "fail" for item in resolutions.values()):
                decision["verdict"] = "reject"
    except (ValueError, TypeError, KeyError) as exc:
        decision["warnings"].append({"code": "judge_unavailable", "reason": str(exc)})
        decision["verdict"] = "uncertain"
    return decision


def language_confidence(text, expected):
    """Lazy local language identification; short/code-mixed text is warning-only."""
    return _language_confidence(text, expected)


from functools import cache


@cache
def _language_detector():
    from lingua import LanguageDetectorBuilder
    return LanguageDetectorBuilder.from_all_spoken_languages().build()


def _language_confidence(text, expected):
    from lingua import Language
    names = {"English": "ENGLISH", "Malay": "MALAY", "Mandarin": "CHINESE", "Tamil": "TAMIL", "Indonesian": "INDONESIAN"}
    language = getattr(Language, names[expected])
    values = _language_detector().compute_language_confidence_values(text)
    return next((value.value for value in values if value.language == language), 0.0)
