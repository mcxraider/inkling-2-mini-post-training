"""Build the prompts for each generation job.

Every subtype has a pool of five system templates and five user templates plus metadata
saying what the pool is (`kind`), what input text its user message carries (`input`) and
where the assigned feature must appear (`feature_in`). For pools with input, an author
call first writes that text (see `build_author`); the distillation call then answers the
sampled system prompt and the user message built around it (see `build`). Only the
distillation call becomes training data.
"""

from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from jinja2 import Environment, StrictUndefined
import yaml

from singlish.data import answer_format as answer_format_module
from singlish.data.answer_format import OUTPUT_BLOCK
from singlish.data.grid import FORMAL, GLOSSES, LANGUAGES, LENGTH_GUIDE, LOCALE_RULE, LOCALES, REGISTER_GUIDE, TASKS


POOL_SIZE = 5
SHARED = "_shared_system.jinja"
# Sent to Kimi after the system prompt; tells it to reply as {"answer": "..."}.
ANSWER_FORMAT = "_answer_format.jinja"
AUTHOR_DIR = "_author"
SINGLISH_AUTHOR_SYSTEM = "singlish_system.txt"
AUTHOR_ATTEMPTS = 3
ENVIRONMENT = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
ENVIRONMENT.filters["indefinite"] = lambda noun: f"{'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"
NEIGHBOUR_TASKS = {"en_to_target": "translate", "target_to_en": "translate", "chat": "chat", "comprehension": "comprehension"}

KINDS = {"compose", "explain", "advise", "translate", "chat"}
INPUTS = {"none", "singlish", "english", "target", "passage_question"}
FEATURE_IN = {"input", "output", "none"}
# Supplied (approved) sources replace the author call only where their language fits.
SOURCE_INPUT = {"human_authored": "singlish", "public_dataset": "english"}
# Stand-ins for authored text when rendering without calling a provider (--check, lint).
STUB = {"content": "Can or not ah, I only reach at 7 leh.", "question": "Why is the speaker late?"}
# Subtypes whose user message names the assigned feature and asks how it works.
NAMED_FEATURE = {"particle_function", "expression_in_context"}

# Every slot has one grammatical form; templates must use it accordingly:
SLOT_FORMS = {
    "setting": "gerund phrase: 'while {{ setting }}', 'about {{ setting }}'",
    "speech_act_phrase": "bare infinitive: 'I need to {{ speech_act_phrase }}'",
    "relationship_phrase": "noun phrase with article: 'to {{ relationship_phrase }}'",
    "tone_phrase": "first-person clause, or None",
    "length_phrase": "adjective phrase, only after 'Keep it' or in parentheses",
    "language": "proper noun; put '| indefinite' before it when an article is needed",
    "document": "noun; use '{{ document | indefinite }}'",
    "audience": "noun phrase with article: 'for {{ audience }}'",
    "purpose": "bare infinitive: 'to {{ purpose }}'",
    "content": "the authored or supplied input text, on its own lines",
}
SPEECH_ACTS = {
    "request": "ask for something", "inform": "give an update", "ask for clarification": "ask for clarification",
    "offer": "offer help", "agree": "say yes to a plan", "decline": "turn down a plan",
    "remind": "remind someone about something", "express an opinion": "give my opinion",
}
# Third-person speech acts for author briefs ("The writer wants to ...").
WRITER_ACTS = {
    "request": "ask for something", "inform": "give an update", "ask for clarification": "ask for clarification",
    "offer": "offer help", "agree": "say yes to a plan", "decline": "turn down a plan",
    "remind": "remind someone about something", "express an opinion": "give their opinion",
}
RELATIONSHIPS = {
    "close_relationship": "a close friend", "acquaintance": "someone I know a little",
    "professional_relationship": "a colleague", "stranger": "someone I don't know",
}
TONES = {
    "neutral": None, "friendly": "keep it friendly", "amused": "I find the whole thing a bit funny",
    "concerned": "I'm a bit worried about it", "frustrated": "honestly I'm quite frustrated",
}
LENGTHS = {"short": "short, just a line or two", "medium": "a few sentences long", "long": "a full paragraph long"}
PARTICLE_FREE_RULE = (
    "Use no discourse particles at all (no lah, leh, lor, meh, hor, sia, mah or ah); "
    "let grammar and word choice make it sound local."
)
# The Singlish author prompt grades intensity as light, moderate and heavy.
INTENSITY = {"light": "light", "medium": "moderate", "heavy": "heavy"}
# A user message that is only the authored text needs no sampled framing.
VERBATIM_USER = ["{{ content }}"]
REPLY_LANGUAGE = {
    "en_to_target": "Write the translation in {language}. Anything you say to the user around it is in English.",
    "target_to_en": "Write the translation in English. Anything you say to the user around it is in English too.",
    "chat": "The user writes in {language}; reply in {language}.",
    "comprehension": "Answer in {language}, the language of the passage and the question.",
}


def expected_pools():
    keys = [f"singlish/{task}/{subtype}" for task, subtypes in TASKS.items() for subtype in subtypes]
    keys += [f"formal_en/formal/{subtype}" for subtype in FORMAL]
    keys += [f"neighbour/{task}/{subtype}" for subtype, task in NEIGHBOUR_TASKS.items()]
    return keys


def pool_key(job):
    return f"{job['mix']}/{job['task']}/{job['subtype']}"


def primary_feature(job):
    features = job.get("features") or []
    return features[0] if features else None


def required_token(feature):
    """The literal text a realised feature must contain, or None when it is not string-checkable."""
    item = feature["item"]
    if feature.get("subgroup") == "particle_free" or feature["group"] in {"grammar_syntax", "pragmatics"}:
        return None
    if feature["group"] in {"discourse_particles", "local_vocabulary"}:
        return item
    if item in {"rhetorical question", "on or off the light"}:
        return None
    for marker in (" meaning ", " plus "):
        if marker in item:
            return item.split(marker)[0]
    if item.endswith(" as degree"):
        return item.removesuffix(" as degree")
    if "..." in item:
        return item.split("...")[-1].strip()
    return item


def token_present(text, token):
    words = r"\s+".join(re.escape(word) for word in token.split())
    return re.search(rf"(?<![\w-]){words}(?![\w-])", text, re.IGNORECASE) is not None


def described(feature):
    """Name a feature, quoting only the literal text it requires: '"kena" plus verb or noun'."""
    item, token = feature["item"], required_token(feature)
    meaning = feature.get("function") or GLOSSES.get(item)
    name = item.replace(token, f'"{token}"', 1) if token else item
    return name + (f" ({meaning})" if meaning else "")


def feature_goal(job, pool):
    """System-prompt line for features the reply itself must realise."""
    feature = primary_feature(job)
    if pool["feature_in"] != "output" or feature is None:
        return None
    if feature.get("subgroup") == "particle_free":
        return "Linguistic focus: the Singlish you write must be particle-free, carried by natural syntax and vocabulary alone."
    if pool["input"] != "none":
        # Rewrites must keep the user's meaning; the author draft carries the idea (see feature_hook).
        return (
            f"Linguistic focus: the Singlish you write must use {described(feature)} to express something the "
            "user's text already says; never add content to make room for it, and don't comment on it."
        )
    return (
        f"Linguistic focus: the Singlish you write must use {described(feature)}. Build the wording so it fits "
        "naturally; keep that meaning and don't comment on it."
    )


def feature_meaning(feature):
    """What an output feature expresses, or None when it fits any text (bare particles, grammar)."""
    if feature.get("function"):
        return feature["function"]
    if feature["item"] in GLOSSES:
        return GLOSSES[feature["item"]]
    if " meaning " in feature["item"]:
        return feature["item"].split(" meaning ", 1)[1]
    return None


def feature_hook(job, pool):
    """Author-prompt line giving an English draft the idea its Singlish rewrite must express."""
    feature = primary_feature(job)
    if pool["feature_in"] != "output" or pool["input"] != "english" or feature is None:
        return None
    if feature.get("subgroup") == "particle_free" or not (meaning := feature_meaning(feature)):
        return None
    token = required_token(feature)
    avoid = f' Do not use the word "{token}" or any Singlish.' if token else " Do not use any Singlish."
    return f"Somewhere in the text, the writer naturally expresses this in plain English: {meaning}.{avoid}"


def author_feature_rule(job, pool):
    """Author-prompt line for features the user's text must carry, or the hook an output feature needs."""
    feature = primary_feature(job)
    if pool["feature_in"] == "output":
        return feature_hook(job, pool)
    if pool["feature_in"] != "input" or feature is None:
        return None
    if feature.get("subgroup") == "particle_free":
        return PARTICLE_FREE_RULE
    if required_token(feature):
        return f"It must use {described(feature)}, the way a real speaker would."
    return f"It must naturally include this feature: {described(feature)}."


def situation(job):
    """English sentences describing the job's scenario, for the author call."""
    parts = []
    if job.get("setting") and job.get("source") != "authentic_grounded":
        parts.append(f"The situation: {job['setting']}.")
    if job.get("persona"):
        parts.append(f"The writer is {job['persona']}.")
    if WRITER_ACTS.get(job.get("speech_act")):
        parts.append(f"The writer wants to {WRITER_ACTS[job['speech_act']]}.")
    if job.get("tone") and job["tone"] != "neutral":
        parts.append(f"The writer feels {job['tone']}.")
    return " ".join(parts)


def context(job, style_guide, pool, content=None, question=None):
    register = job.get("register")
    language = job.get("language")
    length = job.get("length") if job.get("source") != "authentic_grounded" else None
    locale = LOCALES.get(language) if job["mix"] == "neighbour" else "Singapore"
    feature = primary_feature(job)
    writes_singlish = pool["singlish"]
    reply_language = REPLY_LANGUAGE.get(job["subtype"]) if job["mix"] == "neighbour" else None
    return {
        "mix": job["mix"], "task": job["task"], "subtype": job["subtype"],
        "kind": pool["kind"], "input": pool["input"], "has_input": pool["input"] != "none",
        "register": register if writes_singlish else None,
        "register_guide": REGISTER_GUIDE.get(register) if writes_singlish else None,
        "input_register": job.get("input_register"),
        "style_guide": style_guide if writes_singlish else None,
        "feature_goal": feature_goal(job, pool),
        "feature_item": feature["item"] if feature and job["subtype"] in NAMED_FEATURE else None,
        "domain": job.get("domain"), "setting": job.get("setting"),
        "speech_act_phrase": SPEECH_ACTS.get(job.get("speech_act")),
        "tone_phrase": TONES.get(job.get("tone")),
        "relationship_phrase": RELATIONSHIPS.get(job.get("speaker_relationship")),
        "persona": job.get("persona"),
        "length": length, "length_guide": LENGTH_GUIDE.get(length), "length_phrase": LENGTHS.get(length),
        "language": language, "language_rule": LANGUAGES.get(language),
        "language_register": job.get("language_register"),
        "locale": locale, "locale_rule": LOCALE_RULE,
        "reply_language": reply_language.format(language=language) if reply_language else None,
        "document": job.get("document"), "audience": job.get("audience"), "purpose": job.get("purpose"),
        "content": content, "question": question,
    }


def require_templates(path, pool, field, count=POOL_SIZE):
    templates = pool.get(field)
    if field == "user" and templates == VERBATIM_USER:
        return templates
    if not isinstance(templates, list) or len(templates) != count or not all(isinstance(t, str) and t.strip() for t in templates):
        raise ValueError(f"{path}: {field} needs exactly {count} nonempty templates.")
    return templates


def load_pool(path):
    pool = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, allowed in (("kind", KINDS), ("input", INPUTS), ("feature_in", FEATURE_IN)):
        if pool.get(key) not in allowed:
            raise ValueError(f"{path}: {key} must be one of {sorted(allowed)}.")
    if type(pool.get("singlish")) is not bool:
        raise ValueError(f"{path}: singlish must be true or false.")
    if pool["feature_in"] == "output" and not pool["singlish"]:
        raise ValueError(f"{path}: only pools that write Singlish can realise a feature in the output.")
    has_input = pool["input"] != "none"
    if has_input != isinstance(pool.get("author"), str) or (has_input and not pool["author"].strip()):
        raise ValueError(f"{path}: pools with input need an author brief, and only they may have one.")
    if "user_with_source" in pool:
        raise ValueError(f"{path}: user_with_source is retired; supplied sources fill {{{{ content }}}}.")
    system, user = require_templates(path, pool, "system"), require_templates(path, pool, "user")
    if any("{{ shared }}" not in template for template in system):
        raise ValueError(f"{path}: every system template must include {{{{ shared }}}}.")
    for template in user:
        if has_input != ("{{ content }}" in template):
            raise ValueError(f"{path}: user templates must contain {{{{ content }}}} exactly when the pool has input.")
        if (pool["input"] == "passage_question") != ("{{ question }}" in template):
            raise ValueError(f"{path}: passage_question user templates must contain {{{{ question }}}}.")
        if has_input and re.search(r"\{\{\s*(setting|speech_act_phrase)\b", template):
            raise ValueError(f"{path}: with input, the content carries the situation; drop setting and speech act.")
    for template in system:
        if "{{ content" in template or "{{ question" in template:
            raise ValueError(f"{path}: system templates never contain the user's input.")
    return pool


class PromptBuilder:
    """Load every template pool once; render author and distillation prompts per job."""

    def __init__(self, root, style_guide, seed):
        self.root = Path(root)
        # Markdown headings in the style guide are file structure, not guidance.
        self.style_guide = "\n".join(line for line in style_guide.splitlines() if not line.startswith("#")).strip()
        self.seed = seed
        self.shared = ENVIRONMENT.from_string((self.root / SHARED).read_text(encoding="utf-8"))
        self.answer_spec = ENVIRONMENT.from_string((self.root / ANSWER_FORMAT).read_text(encoding="utf-8"))
        self.meta, self.pools = {}, {}
        for key in expected_pools():
            path = self.root / f"{key}.yaml"
            if not path.is_file():
                raise ValueError(f"Missing prompt pool {path}.")
            pool = load_pool(path)
            self.meta[key] = {name: pool[name] for name in ("kind", "input", "feature_in", "singlish")} | {
                "author": ENVIRONMENT.from_string(pool["author"]) if pool.get("author") else None,
            }
            self.pools[key] = {field: [ENVIRONMENT.from_string(t) for t in pool[field]] for field in ("system", "user")}
        self.authors = {}
        for kind in INPUTS - {"none"}:
            path = self.root / AUTHOR_DIR / f"{kind}.yaml"
            if not path.is_file():
                raise ValueError(f"Missing author pool {path}.")
            pool = yaml.safe_load(path.read_text(encoding="utf-8"))
            if kind == "singlish":
                if "system" in pool:
                    raise ValueError(f"{path}: the Singlish author system prompt lives in {SINGLISH_AUTHOR_SYSTEM}.")
                system = (self.root / AUTHOR_DIR / SINGLISH_AUTHOR_SYSTEM).read_text(encoding="utf-8").strip()
            elif not isinstance(pool.get("system"), str) or not pool["system"].strip():
                raise ValueError(f"{path}: needs one system prompt.")
            else:
                system = pool["system"]
            self.authors[kind] = {
                "system": ENVIRONMENT.from_string(system),
                "user": [ENVIRONMENT.from_string(t) for t in require_templates(path, pool, "user")],
            }

    @property
    def version(self):
        files = sorted(self.root.rglob("*"))
        sources = {str(path.relative_to(self.root)): path.read_text(encoding="utf-8") for path in files if path.is_file()}
        sources["style_guide"] = self.style_guide
        sources["builder"] = Path(__file__).read_text(encoding="utf-8")
        sources["answer_format"] = Path(answer_format_module.__file__).read_text(encoding="utf-8")
        return sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:12]

    def pool(self, job):
        key = pool_key(job)
        if key not in self.meta:
            raise ValueError(f"No prompt pool for {key}.")
        return self.meta[key]

    def supplied(self, job):
        """Approved source text standing in for the author call, if the pool can take it."""
        if not job.get("source_text"):
            return None
        meta = self.pool(job)
        if SOURCE_INPUT.get(job.get("input_source")) != meta["input"]:
            raise ValueError(f"{pool_key(job)} jobs cannot take a supplied {job.get('input_source')} source.")
        return job["source_text"]

    def needs_author(self, job):
        return self.pool(job)["input"] != "none" and self.supplied(job) is None

    def templates(self, job):
        """Template indices for the distillation call; they never depend on the authored text."""
        rng = Random(f"{self.seed}:{job['id']}")
        return {"system": rng.randrange(POOL_SIZE), "user": rng.randrange(len(self.pools[pool_key(job)]["user"]))}

    def author_brief(self, job):
        meta = self.pool(job)
        values = context(job, self.style_guide, meta)
        return meta["author"].render(values).strip()

    def build_author(self, job, attempt=0):
        """Return (system, user, {"user": index}) for the author call, or None if it is not needed."""
        if not self.needs_author(job):
            return None
        meta = self.pool(job)
        author = self.authors[meta["input"]]
        index = Random(f"{self.seed}:{job['id']}:author:{attempt}").randrange(POOL_SIZE)
        values = context(job, self.style_guide, meta) | {
            "brief": self.author_brief(job), "feature_rule": author_feature_rule(job, meta),
            "situation": situation(job), "intensity": INTENSITY.get(job.get("input_register")),
        }
        system = author["system"].render(values).strip()
        user = author["user"][index].render(values).strip()
        return system, user, {"user": index}

    def build(self, job, content=None, question=None):
        """Return (system, user, chosen template indices) for the distillation call."""
        key = pool_key(job)
        meta = self.pool(job)
        content = content if content is not None else self.supplied(job)
        if meta["input"] != "none" and not content:
            raise ValueError(f"{key} needs authored or supplied input text.")
        if meta["input"] == "passage_question" and not question:
            raise ValueError(f"{key} needs an authored question.")
        chosen = self.templates(job)
        values = context(job, self.style_guide, meta, content, question)
        shared = self.shared.render(values).strip()
        system = self.pools[key]["system"][chosen["system"]].render(values | {"shared": shared}).strip()
        user = self.pools[key]["user"][chosen["user"]].render(values).strip()
        return system, user, chosen

    def answer_format(self, job):
        """Output-format spec appended to the system prompt sent to Kimi (see answer_format.py)."""
        values = context(job, self.style_guide, self.pool(job)) | {"output_block": OUTPUT_BLOCK}
        return self.answer_spec.render(values).strip()

    def build_stub(self, job):
        """Distillation prompts with stand-in input, for checks that make no provider calls."""
        meta = self.pool(job)
        if meta["input"] == "none" or self.supplied(job):
            return self.build(job)
        return self.build(job, STUB["content"], STUB["question"] if meta["input"] == "passage_question" else None)
