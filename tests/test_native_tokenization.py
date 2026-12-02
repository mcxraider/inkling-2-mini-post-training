import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from singlish.data.tokenization import NativeTokenizer, token_summary


TEMPLATE = """{% for message in messages %}{{ message['role'] + ': ' }}{% if message['role'] == 'assistant' %}{% generation %}{{ message.get('reasoning_content', '') + ' ' + message['content'] }}{% endgeneration %}{% else %}{{ message['content'] }}{% endif %}{{ '\\n' }}{% endfor %}"""


def tokenizer(template=TEMPLATE):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", chat_template=template)


def test_native_template_keeps_actual_reasoning_and_masks_user_tokens():
    native = NativeTokenizer({"model": "local-fixture", "revision": "pinned", "max_length": 100}, tokenizer())
    stats = native({"messages": [{"role": "user", "content": "Question"},
                                 {"role": "assistant", "content": "Answer", "reasoning_content": "Reason"}]})
    assert stats["token_count"] > stats["assistant_tokens"] > 0


def test_native_template_cannot_silently_drop_traces():
    with pytest.raises(ValueError, match="omitted"):
        NativeTokenizer({"model": "fixture", "revision": "fixed"}, tokenizer(TEMPLATE.replace("message.get('reasoning_content', '') + ' ' + ", "")))


def test_native_no_truncation_and_pin_required():
    with pytest.raises(ValueError, match="revision"):
        NativeTokenizer({"model": "fixture"}, tokenizer())
    native = NativeTokenizer({"model": "fixture", "revision": "fixed", "max_length": 2}, tokenizer())
    with pytest.raises(ValueError, match="no truncation"):
        native({"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]})
    assert token_summary([{"token_count": 1100}, {"token_count": 40}])["recommended_max_seq_len"] == 2048


def tool_record():
    return {"tools": [{"name": "weather", "description": "Find a forecast", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "",
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Singapore"}'}}]}]}


def test_native_tool_calls_cannot_disappear_from_training():
    native = NativeTokenizer({"model": "fixture", "revision": "fixed"}, tokenizer())
    with pytest.raises(ValueError, match="omitted"):
        native(tool_record())


def test_native_tools_wrapped_and_calls_masked_with_native_argument_objects():
    template = """{% if tools %}{{ tools|tojson }}{% endif %}{% for message in messages %}{{ message['role'] + ': ' }}{% if message['role'] == 'assistant' %}{% generation %}{{ message.get('reasoning_content', '') + ' ' + (message.get('content') or '') }}{% if message.get('tool_calls') %}{{ message['tool_calls']|tojson }}{% endif %}{% endgeneration %}{% else %}{{ message['content'] }}{% endif %}{{ '\\n' }}{% endfor %}"""
    native = NativeTokenizer({"model": "fixture", "revision": "fixed", "max_length": 1000}, tokenizer(template))
    record = tool_record()
    assert native(record)["assistant_tokens"] > 0
    assert native.training_tools(record)[0]["function"]["name"] == "weather"
    assert native.training_messages(record)[-1]["tool_calls"][0]["function"]["arguments"] == {"city": "Singapore"}


def test_alternate_native_reasoning_field_is_exported():
    native = NativeTokenizer({"model": "fixture", "revision": "fixed", "reasoning_field": "reasoning"},
                             tokenizer(TEMPLATE.replace("reasoning_content", "reasoning")))
    record = {"messages": [{"role": "user", "content": "Question"},
                            {"role": "assistant", "content": "Answer", "reasoning_content": "Reason"}]}
    assert native(record)["assistant_tokens"] > 0
    assert native.training_messages(record)[-1]["reasoning"] == "Reason"
    assert "reasoning_content" not in native.training_messages(record)[-1]
