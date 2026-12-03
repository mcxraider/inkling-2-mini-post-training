"""The JSON answer format for distillation calls.

Kimi is told (in its system prompt) to reply with `{"answer": "..."}`; the parser extracts
the answer, and only that plain text becomes the assistant turn. The saved user turn gets
OUTPUT_BLOCK appended, so the fine-tuned model sees the user asking for the format that its
reasoning trace plans. Dedup and decontamination strip the block again: it is identical in
every record and says nothing about the content.
"""

OUTPUT_BLOCK = (
    "Output format: reply with exactly one JSON object and nothing else, "
    '{"answer": "<your reply>"}. "answer" is the only key; its value is your whole reply as a JSON string.'
)
ANSWER_FORMAT_VERSION = "json-answer-v1"
SEPARATOR = "\n\n"


def with_output_block(user):
    return user + SEPARATOR + OUTPUT_BLOCK


def strip_output_block(text):
    return text.removesuffix(SEPARATOR + OUTPUT_BLOCK).removesuffix(OUTPUT_BLOCK)
