"""Provider fakes for the two-call distillation flow.

The fakes read the rendered prompts the way a compliant model would: the author writes text
of the requested length containing the requested feature, and the distiller uses any feature
its system prompt requires. Tests can then exercise the real gates and checks.
"""

import json
import re
from threading import Event


FILLER = "tomorrow we meet at the usual place near the station after work and settle the rest there".split()
CHINESE = "明天下班以后我们在车站旁边的老地方见面再一起讨论剩下的事情好吗谢谢"
TAMIL = "நாளை வேலை முடிந்ததும் நிலையத்துக்கு அருகில் உள்ள வழக்கமான இடத்தில் சந்திப்போம்"


def words(count, offset=0):
    return " ".join(FILLER[(index + offset) % len(FILLER)] for index in range(count))


def rotate(text, offset):
    offset %= len(text)
    return text[offset:] + text[:offset]


def offset_for(prompt):
    # Distinct prompts give distinct text, so the run-wide duplicate gate passes.
    return sum(map(ord, prompt))


def required(prompt):
    match = re.search(r'must use [^"\n]*?"([^"]+)"', prompt)
    return match[1] if match else None


def author_text(system, user):
    """Text that satisfies the author prompt's language, length and feature rules."""
    count = 40 if "developed paragraph" in user else 15 if "3–5 sentences" in user else 8
    offset = offset_for(user)
    if "Mandarin" in system:
        return rotate(CHINESE, offset) * (3 if count == 40 else 1)
    if "Tamil" in system:
        tamil = TAMIL.split()
        return " ".join(rotate(tamil, offset) * -(-count // 7))
    token = required(user)
    text = words(count, offset)
    return f"{token} {text}" if token else text


def author_body(system, user):
    text = author_text(system, user)
    if '"passage"' in system:
        question = CHINESE if "Mandarin" in system else TAMIL if "Tamil" in system else "Where will they meet?"
        text = json.dumps({"passage": text, "question": question}, ensure_ascii=False)
    return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": text}}], "usage": {"total_tokens": 30}})


def answer_text(system, content="Thank you for your help."):
    token = required(system)
    reply = f"{content} {token}." if token else content
    if '"Formal English:"' in system:
        return f"Formal English: {content}\nSinglish: {reply}"
    return reply


def answer_body(content="Thank you for your help.", reasoning="Answer the actual request.", reason="stop", raw=False):
    """A completion body; content is wrapped in the {"answer": ...} format unless raw."""
    message = content if raw else json.dumps({"answer": content}, ensure_ascii=False)
    return json.dumps({
        "choices": [{"finish_reason": reason, "message": {"content": message, "reasoning_content": reasoning}}],
        "usage": {"total_tokens": 80},
    })


class FakeClient:
    """A provider double; `reply(system, user)` returns the raw completion body."""

    def __init__(self, reply=None, *, model="kimi-test", reasoning_effort="medium", stop=None):
        self.model, self.reasoning_effort = model, reasoning_effort
        self.endpoint = "https://example.invalid"
        self.stop = stop or Event()
        self.reply = reply or (lambda system, user: answer_body(answer_text(system)))
        self.sent = []
        self.attempts = self.retries = self.rate_limits = 0

    def complete(self, system, user):
        self.sent.append((system, user))
        self.attempts += 1
        return self.reply(system, user)

    def close(self):
        pass


def fake_author(stop=None):
    return FakeClient(author_body, model="author-test", reasoning_effort="low", stop=stop)


def gateway_reply(payload, *, answer_reasoning="Task-specific answer reasoning."):
    """Raw gateway body for a monkeypatched requests post, routed by the requested model."""
    system, user = (message["content"] for message in payload["messages"])
    if payload["reasoning_effort"] == "low":
        return author_body(system, user)
    return answer_body(answer_text(system), reasoning=answer_reasoning)


# Role settings for configs; the model IDs themselves come from the environment.
MODELS = {
    "author": {"reasoning_effort": "low"},
    "distill": {"reasoning_effort": "medium"},
}
