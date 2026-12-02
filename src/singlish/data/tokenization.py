"""Check the configured native chat template before releasing training records."""

from copy import deepcopy
from hashlib import sha256
import json

from singlish.train.sft import assistant_only_labels


class NativeTokenizer:
    def __init__(self, spec, tokenizer=None):
        if not spec.get("model") or not spec.get("revision"):
            raise ValueError("Set tokenizer.model and an explicit tokenizer.revision before release.")
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                spec["model"], revision=spec["revision"], trust_remote_code=False,
            )
        self.tokenizer = tokenizer
        self.spec = spec
        self.max_length = spec.get("max_length", 2048)
        self.reasoning_field = spec.get("reasoning_field", "reasoning_content")
        if type(self.max_length) is not int or self.max_length < 1:
            raise ValueError("tokenizer.max_length must be positive.")
        self.identity = {
            **spec,
            "chat_template_sha256": sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        }
        self._probe()
        self._tools_probed = False

    def _messages(self, record):
        messages = deepcopy(record["messages"])
        for message in messages:
            if self.reasoning_field != "reasoning_content" and "reasoning_content" in message:
                message[self.reasoning_field] = message.pop("reasoning_content")
            for call in message.get("tool_calls", []):
                arguments = call.get("function", {}).get("arguments")
                if isinstance(arguments, str):
                    call["function"]["arguments"] = json.loads(arguments)
        return messages

    @staticmethod
    def _tools(record):
        return [item if "function" in item else {"type": "function", "function": item}
                for item in record.get("tools", [])]

    def _render(self, record):
        kwargs = {"tools": self._tools(record)} if record.get("tools") else {}
        kwargs["reasoning_effort"] = record.get("reasoning_effort", "none")
        messages = self._messages(record)
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, **kwargs,
        )
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_assistant_tokens_mask=True, **kwargs,
        )
        ids = encoded["input_ids"]
        mask = encoded.get("assistant_masks", encoded.get("assistant_tokens_mask"))
        if mask is None:
            raise ValueError("Native chat template does not provide an assistant loss mask.")
        assistant_only_labels(ids, mask)
        offsets = self.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        if list(offsets["input_ids"]) != list(ids):
            raise ValueError("Native rendering and masked tokenization disagree.")
        return rendered, ids, mask, offsets["offset_mapping"]

    @staticmethod
    def _check_span(rendered, text, mask, offsets, expected):
        for variant in {text, json.dumps(text, ensure_ascii=False)[1:-1], json.dumps(text, ensure_ascii=True)[1:-1]}:
            start = rendered.find(variant)
            while start >= 0:
                stop = start + len(variant)
                indices = [i for i, (a, b) in enumerate(offsets) if b > start and a < stop and b > a]
                if indices and all(mask[i] == expected for i in indices):
                    return
                start = rendered.find(variant, start + 1)
        raise ValueError("Native template omitted content/reasoning or its intended loss mask.")

    def _probe(self):
        # Unique sentinels detect templates that silently omit reasoning or train user tokens.
        record = {"messages": [
            {"role": "system", "content": "SYS_f6d23d"},
            {"role": "user", "content": "USER_641ea0"},
            {"role": "assistant", "content": "ANSWER_3de7f4", "reasoning_content": "TRACE_972a81"},
        ], "reasoning_effort": "low"}
        rendered, _, mask, offsets = self._render(record)
        for text, expected in (("SYS_f6d23d", 0), ("USER_641ea0", 0),
                               ("ANSWER_3de7f4", 1), ("TRACE_972a81", 1)):
            self._check_span(rendered, text, mask, offsets, expected)

    def _probe_tools(self):
        record = {"tools": [{"name": "TOOLNAME_847ae", "description": "TOOLDESC_b78fa",
                             "parameters": {"type": "object", "properties": {"ARGKEY_c32de": {"type": "string"}},
                                            "required": ["ARGKEY_c32de"]}}], "messages": [
            {"role": "user", "content": "TOOLUSER_318bf"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "probe-call", "type": "function", "function": {
                "name": "TOOLNAME_847ae", "arguments": {"ARGKEY_c32de": "ARGVALUE_03cfe"}}}]},
            {"role": "tool", "tool_call_id": "probe-call", "content": "TOOLRESULT_41fb0"},
            {"role": "assistant", "content": "TOOLANSWER_b089a"},
        ]}
        rendered, _, mask, offsets = self._render(record)
        for text, expected in (("TOOLUSER_318bf", 0), ("TOOLNAME_847ae", 0), ("TOOLDESC_b78fa", 0),
                               ("ARGKEY_c32de", 0), ("TOOLNAME_847ae", 1), ("ARGKEY_c32de", 1),
                               ("ARGVALUE_03cfe", 1), ("TOOLRESULT_41fb0", 0), ("TOOLANSWER_b089a", 1)):
            self._check_span(rendered, text, mask, offsets, expected)
        self._tools_probed = True

    @staticmethod
    def _argument_spans(value):
        if isinstance(value, dict):
            return [span for key, item in value.items() for span in [key, *NativeTokenizer._argument_spans(item)]]
        if isinstance(value, list):
            return [span for item in value for span in NativeTokenizer._argument_spans(item)]
        return [value if isinstance(value, str) else json.dumps(value)]

    def __call__(self, record):
        if record.get("tools") and not self._tools_probed:
            self._probe_tools()
        rendered, ids, mask, offsets = self._render(record)
        if len(ids) > self.max_length:
            raise ValueError(f"Native token count {len(ids)} exceeds {self.max_length}; no truncation performed.")
        for message in record["messages"]:
            expected = 1 if message["role"] == "assistant" else 0
            if message.get("content"):
                self._check_span(rendered, message["content"].strip(), mask, offsets, expected)
            trace = message.get("reasoning_content")
            if trace:
                self._check_span(rendered, trace, mask, offsets, 1)
            for call in message.get("tool_calls", []):
                function = call["function"]
                arguments = function["arguments"]
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                for text in [function["name"], *self._argument_spans(arguments)]:
                    if text:
                        self._check_span(rendered, text, mask, offsets, 1)
        for tool in self._tools(record):
            function = tool["function"]
            for text in (function["name"], function.get("description")):
                if text:
                    self._check_span(rendered, text, mask, offsets, 0)
            for key in function.get("parameters", {}).get("properties", {}):
                self._check_span(rendered, key, mask, offsets, 0)
        return {"token_count": len(ids), "assistant_tokens": sum(mask)}

    def training_messages(self, record):
        return self._messages(record)

    def training_tools(self, record):
        return self._tools(record)


def token_summary(records):
    lengths = sorted(record["token_count"] for record in records)
    if not lengths:
        return {"records": 0, "tokens": 0, "recommended_max_seq_len": 1024}
    long_count = sum(length > 1024 for length in lengths)
    return {
        "records": len(lengths), "tokens": sum(lengths), "maximum": lengths[-1],
        "p50": lengths[(len(lengths) - 1) // 2],
        "p95": lengths[min(len(lengths) - 1, int(len(lengths) * .95))],
        "above_1024": long_count,
        "recommended_max_seq_len": 2048 if long_count / len(lengths) > .05 else 1024,
    }
