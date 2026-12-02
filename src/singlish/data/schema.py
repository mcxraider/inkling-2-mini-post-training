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
