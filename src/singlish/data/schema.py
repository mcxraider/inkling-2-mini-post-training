"""Validation for supervised chat examples."""


def validate_chat_example(example: dict) -> None:
    if not isinstance(example, dict):
        raise ValueError("Expected an example object.")
    example_id = example.get("id")
    if not isinstance(example_id, str) or not example_id.strip():
        raise ValueError("Expected a non-empty example ID.")
    messages = example.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a non-empty message list.")

    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Expected a message object.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Expected non-empty text content.")

    roles = [message.get("role") for message in messages]
    if roles[0] == "system":
        roles = roles[1:]
    expected = ["user", "assistant"] * (len(roles) // 2)
    if not expected or roles != expected:
        raise ValueError("Expected one or more user/assistant turn pairs.")


def validate_tool_example(example: dict) -> None:
    """Validate native tool messages, including terminal assistant calls."""
    import json

    if not isinstance(example, dict) or not isinstance(example.get("id"), str) or not example["id"].strip():
        raise ValueError("Expected a non-empty example ID.")
    messages = example.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a non-empty message list.")
    if not all(isinstance(message, dict) for message in messages):
        raise ValueError("Expected message objects.")
    if messages[0].get("role") == "system":
        if not isinstance(messages[0].get("content"), str) or not messages[0]["content"].strip():
            raise ValueError("Expected non-empty system text.")
        messages = messages[1:]
    if not messages or messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
        raise ValueError("Tool conversations must start with user and end with assistant.")
    pending = set()
    seen = set()
    previous = None
    for position, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Expected a message object.")
        role = message.get("role")
        content = message.get("content")
        if role == "user":
            if pending or previous not in {None, "assistant"}:
                raise ValueError("User turn before pending tools or assistant response completed.")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Expected non-empty user text.")
        elif role == "assistant":
            if pending or previous not in {"user", "tool"}:
                raise ValueError("Unexpected assistant turn or unresolved tool calls.")
            calls = message.get("tool_calls", [])
            if calls:
                if not isinstance(calls, list):
                    raise ValueError("Expected a list of tool calls.")
                for call in calls:
                    if not isinstance(call, dict) or call.get("type", "function") != "function":
                        raise ValueError("Expected a function tool call.")
                    call_id = call.get("id")
                    function = call.get("function", {})
                    if not isinstance(call_id, str) or not call_id or call_id in seen:
                        raise ValueError("Missing or duplicate tool call ID.")
                    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
                        raise ValueError("Missing tool name.")
                    arguments = function.get("arguments")
                    try:
                        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                    except ValueError:
                        raise ValueError("Invalid tool arguments JSON.") from None
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be an object.")
                    seen.add(call_id)
                    pending.add(call_id)
                if content is not None and not isinstance(content, str):
                    raise ValueError("Assistant content must be text or null for tool calls.")
            elif not isinstance(content, str) or not content.strip():
                raise ValueError("Expected assistant text or tool calls.")
            reasoning = message.get("reasoning_content", "")
            if not isinstance(reasoning, str):
                raise ValueError("Expected reasoning text.")
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending or not isinstance(content, str) or not content.strip():
                raise ValueError("Unmatched or empty tool result.")
            pending.remove(call_id)
        else:
            raise ValueError("Unexpected role in tool conversation.")
        previous = role
    # A terminal assistant call is itself a training target (e.g. xLAM).
    if pending and not messages[-1].get("tool_calls"):
        raise ValueError("Unresolved tool calls.")


def validate_sft_example(example: dict) -> None:
    """Dispatch text/tool validation without loosening existing text semantics."""
    messages = example.get("messages", []) if isinstance(example, dict) else []
    if isinstance(messages, list) and any(
        isinstance(message, dict) and (message.get("role") == "tool" or message.get("tool_calls"))
        for message in messages
    ):
        validate_tool_example(example)
    else:
        validate_chat_example(example)
    for message in messages:
        if "reasoning_content" in message and not isinstance(message["reasoning_content"], str):
            raise ValueError("Expected reasoning text.")
    for field in ("tone", "speech_act", "speaker_relationship", "source_group_id", "contrast_group_id"):
        if field in example and example[field] is not None and not isinstance(example[field], str):
            raise ValueError(f"Expected {field} to be text or null.")
    if "verification" in example and not isinstance(example["verification"], dict):
        raise ValueError("Expected verification metadata to be an object.")
    if "tools" in example:
        tools = example["tools"]
        if not isinstance(tools, list):
            raise ValueError("Expected tool definitions as a list.")
        names = set()
        for item in tools:
            if not isinstance(item, dict):
                raise ValueError("Expected a tool definition object.")
            function = item.get("function", item)
            if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
                raise ValueError("Expected a tool function name.")
            if function["name"] in names or not isinstance(function.get("parameters"), dict):
                raise ValueError("Expected unique tool names and parameter schemas.")
            try:
                from jsonschema import Draft202012Validator
                from jsonschema.exceptions import SchemaError
                Draft202012Validator.check_schema(function["parameters"])
            except ImportError:
                raise ValueError("Install the pipeline group to validate tool schemas.") from None
            except SchemaError:
                raise ValueError("Invalid tool parameter schema.") from None
            names.add(function["name"])
