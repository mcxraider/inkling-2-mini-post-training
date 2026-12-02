"""Task-specific objective checks; unsupported cases remain explicitly uncertain."""

import json
import re
from unicodedata import normalize


def result(checks):
    statuses = [check["status"] for check in checks]
    return {"status": "fail" if "fail" in statuses else "uncertain" if "uncertain" in statuses else "pass", "checks": checks}


def check(name, status, reason):
    return {"name": name, "status": status, "reason": reason}


def answer_text(record):
    return "\n".join(message.get("content") or "" for message in record.get("messages", []) if message.get("role") == "assistant")


def final_math_answer(text):
    # Prefer the final boxed expression, with balanced braces rather than a greedy regex.
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if boxes:
        start, depth = boxes[-1].end(), 1
        for index in range(start, len(text)):
            if index and text[index - 1] == "\\":
                continue
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            if not depth:
                return text[start:index]
        raise ValueError("unbalanced final boxed answer")
    match = re.search(r"(?:final answer|answer)\s*[:=]\s*(.+?)(?:\n|$)", text, re.I)
    return match[1].strip() if match else text.strip()


def math_form(value):
    value = normalize("NFKC", str(value)).strip().removesuffix(".")
    value = value.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("−", "-")
    value = re.sub(r"\\(?:d?frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", value)
    value = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", value)
    return value.replace("\\cdot", "*").replace("\\times", "*").replace("^", "**").replace("{", "(").replace("}", ")").strip()


def math_equivalent(actual, expected):
    """Use a restricted expression parser; never evaluate arbitrary dataset text."""
    actual, expected = math_form(actual), math_form(expected)
    if actual == expected:
        return True
    # Names, functions beyond sqrt, relations, units and tuples need adjudication.
    scrub = lambda text: text.replace("sqrt", "")
    if any(not re.fullmatch(r"[\d\s.+*/()\-]+", scrub(text)) for text in (actual, expected)):
        return None
    if any(len(text) > 200 or re.search(r"\d{40,}", text) for text in (actual, expected)):
        return None
    # Avoid expensive exponent towers in untrusted maths strings.
    for text in (actual, expected):
        powers = re.findall(r"\*\*\s*([+-]?\d+)", text)
        if text.count("**") != len(powers) or any(abs(int(power)) > 100 for power in powers) or re.search(r"\*\*[^+\-/]*\*\*", text):
            return None
    try:
        import sympy
        a = sympy.sympify(actual, locals={"sqrt": sympy.sqrt})
        b = sympy.sympify(expected, locals={"sqrt": sympy.sqrt})
        if not a.is_number or not b.is_number:
            return None
        return bool(sympy.simplify(a - b) == 0)
    except (ImportError, TypeError, ValueError, SyntaxError, ArithmeticError):
        return None


def constraint_check(text, constraint):
    if not isinstance(constraint, dict):
        return check("instruction_constraint", "uncertain", "Constraint label has no executable parameters.")
    kind = constraint.get("type", constraint.get("kind"))
    value = constraint.get("value", constraint.get("count"))
    if kind in {"max_words", "min_words", "exact_words"} and type(value) is int and value >= 0:
        count = len(re.findall(r"\S+", text))
        valid = {"max_words": count <= value, "min_words": count >= value, "exact_words": count == value}[kind]
    elif kind in {"contains", "not_contains"} and isinstance(value, str):
        valid = (value.casefold() in text.casefold()) == (kind == "contains")
    elif kind == "no_commas":
        valid = "," not in text
    elif kind == "json":
        try:
            json.loads(text)
            valid = True
        except (ValueError, TypeError):
            valid = False
    elif kind == "bullet_count" and type(value) is int and value >= 0:
        valid = len(re.findall(r"(?m)^\s*[-*+]\s+", text)) == value
    elif kind in {"starts_with", "ends_with"} and isinstance(value, str):
        valid = text.startswith(value) if kind == "starts_with" else text.endswith(value)
    else:
        return check("instruction_constraint", "uncertain", f"Unsupported constraint: {kind!r}.")
    return check(f"constraint:{kind}", "pass" if valid else "fail", "Explicit constraint satisfied." if valid else "Explicit constraint violated.")


def canonical_call(call):
    function = call.get("function", call)
    name = function.get("name")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise ValueError("Invalid tool call.")
    return {"name": name, "arguments": arguments}


def tool_checks(record, metadata):
    from jsonschema import Draft202012Validator

    checks, actual = [], []
    schemas = {}
    for item in record.get("tools", []):
        definition = item.get("function", item)
        schemas[definition["name"]] = definition.get("parameters", {"type": "object"})
    pending = {}
    turn = -1
    fixtures = metadata.get("tool_fixtures", record.get("tool_fixtures", []))
    for message in record.get("messages", []):
        if message.get("role") == "user":
            turn += 1
        for raw in message.get("tool_calls", []):
            try:
                call = canonical_call(raw)
                call["user_turn_index"] = turn
                if call["name"] not in schemas or not Draft202012Validator(schemas[call["name"]]).is_valid(call["arguments"]):
                    checks.append(check("tool_schema", "fail", "Undeclared tool or invalid arguments."))
                actual.append(call)
                pending[raw.get("id")] = call
            except (KeyError, TypeError, ValueError):
                checks.append(check("tool_schema", "fail", "Malformed tool call."))
        if message.get("role") == "tool":
            call = pending.pop(message.get("tool_call_id"), None)
            if call is None:
                checks.append(check("tool_result", "fail", "Result has no matching call."))
                continue
            compatible = [fixture for fixture in fixtures if fixture.get("user_turn_index", turn) == call["user_turn_index"] and fixture.get("name") == call["name"] and fixture.get("arguments") == call["arguments"]]
            content = message.get("content")
            try:
                content = json.loads(content) if isinstance(content, str) else content
            except ValueError:
                pass
            if not any(fixture.get("result") == content for fixture in compatible):
                checks.append(check("tool_result", "fail", "Recorded result does not match regenerated call and fixture."))
    expected = metadata.get("reference_calls", record.get("reference_calls"))
    if metadata.get("expected_no_call") is True:
        checks.append(check("tool_semantics", "fail" if actual else "pass", "No tool call is appropriate."))
    elif expected is None:
        checks.append(check("tool_semantics", "uncertain", "Missing reference tool/arguments or explicit no-call label."))
    else:
        try:
            reference = [canonical_call(call) | ({"user_turn_index": call["user_turn_index"]} if "user_turn_index" in call else {}) for call in expected]
            # References without turn indices are single-turn calls. Order remains meaningful.
            comparable = actual if any("user_turn_index" in call for call in reference) else [{k: v for k, v in call.items() if k != "user_turn_index"} for call in actual]
            checks.append(check("tool_semantics", "pass" if comparable == reference else "fail", "Tool selection, arguments and sequence compared to reference."))
        except (TypeError, ValueError):
            checks.append(check("tool_semantics", "uncertain", "Malformed reference calls."))
    return checks


def verify_record(record):
    metadata = record.get("verification") or {}
    if not isinstance(metadata, dict):
        return result([check("verification_metadata", "fail", "Expected object.")])
    checks, text = [], answer_text(record)
    if record.get("language") == "Manglish" and record.get("mix") == "neighbour" and not (record.get("speaker_validated") is True or metadata.get("speaker_validated") is True):
        checks.append(check("manglish_speaker_validation", "uncertain", "Malaysian-speaker validation is required for this training slice."))
    if metadata.get("translation_requires_reference_check"):
        checks.append(check("translation_reference", "uncertain", "Judge semantic equivalence to the separately stored English reference; literal identity is not required."))
    if record.get("task") == "math":
        reference = metadata.get("reference_answer", record.get("reference_answer"))
        try:
            equivalent = math_equivalent(final_math_answer(text), reference) if reference is not None else None
        except ValueError:
            equivalent = False
        checks.append(check("math_answer", "uncertain" if equivalent is None else "pass" if equivalent else "fail", "Final answer equivalence to separate reference."))
    for constraint in metadata.get("constraints", record.get("constraints", [])):
        checks.append(constraint_check(text, constraint))
    if record.get("task") == "tool" or record.get("tools"):
        try:
            checks.extend(tool_checks(record, metadata))
        except (ImportError, KeyError, TypeError, ValueError) as exc:
            checks.append(check("tool_verification", "uncertain", f"Tool verification unavailable: {type(exc).__name__}."))
    if record.get("subtype") == "side_by_side":
        valid = all(re.search(rf"(?im)^\s*(?:\*\*)?{label}\s*:", text) for label in ("formal english", "singlish"))
        checks.append(check("dual_sections", "pass" if valid else "fail", "Both requested version headings must be present."))
    return result(checks)
