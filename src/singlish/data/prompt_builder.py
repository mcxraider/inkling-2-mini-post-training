"""Build the distillation system prompt and user message for each generation job.

Every subtype has a pool of five system templates and five user templates. For each
job the builder samples one of each (deterministically per seed and job ID), fills
them from the job's scenario fields, and returns the pair Kimi answers directly.
"""

from hashlib import sha256
import json
from pathlib import Path
from random import Random

from jinja2 import Environment, StrictUndefined
import yaml

from singlish.data.grid import FORMAL, GLOSSES, LANGUAGES, LENGTH_GUIDE, LOCALE_RULE, LOCALES, REGISTER_GUIDE, TASKS


POOL_SIZE = 5
SHARED = "_shared_system.jinja"
ENVIRONMENT = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
ENVIRONMENT.filters["indefinite"] = lambda noun: f"{'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"
NEIGHBOUR_TASKS = {"en_to_target": "translate", "target_to_en": "translate", "chat": "chat", "comprehension": "comprehension"}
# Subtypes whose answer explains the assigned feature rather than quietly using it.
EXPLAINED_FEATURE = {"particle_function", "expression_in_context", "implied_meaning"}
SPEECH_ACTS = {
    "request": "make a request", "inform": "give an update", "ask for clarification": "ask for clarification",
    "offer": "offer to help", "agree": "say yes to a plan", "decline": "turn down a plan",
    "remind": "send a reminder", "express an opinion": "give my opinion",
}
RELATIONSHIPS = {
    "close_relationship": "a close friend", "acquaintance": "someone I know a little",
    "professional_relationship": "a colleague", "stranger": "someone I don't know",
}
TONES = {
    "neutral": None, "friendly": "keep it friendly", "amused": "I find the whole thing a bit funny",
    "concerned": "I'm a bit worried about it", "frustrated": "honestly I'm quite frustrated",
}
LENGTHS = {"short": "short, just a line or two", "medium": "a few sentences", "long": "a full paragraph"}


def expected_pools():
    keys = [f"singlish/{task}/{subtype}" for task, subtypes in TASKS.items() for subtype in subtypes]
    keys += [f"formal_en/formal/{subtype}" for subtype in FORMAL]
    keys += [f"neighbour/{task}/{subtype}" for subtype, task in NEIGHBOUR_TASKS.items()]
    return keys


def pool_key(job):
    return f"{job['mix']}/{job['task']}/{job['subtype']}"


def feature_goal(job):
    features = job.get("features") or []
    if not features:
        return None
    feature = features[0]
    item = feature["item"]
    if feature.get("subgroup") == "particle_free":
        return "Linguistic focus: make the Singlish particle-free, carried by natural syntax and vocabulary alone."
    meaning = feature["function"] or GLOSSES.get(item)
    described = f'"{item}"' + (f" ({meaning})" if meaning else "")
    if job["subtype"] in EXPLAINED_FEATURE:
        return f"Linguistic focus: the Singlish must use {described}, and your explanation should address it."
    return (
        f"Linguistic focus: where it fits naturally, use {described} in the Singlish. Never force it, "
        "change its meaning, or comment on it in your reply."
    )


def context(job, style_guide):
    register = job.get("register")
    language = job.get("language")
    length = job.get("length") if job.get("source") != "authentic_grounded" else None
    locale = "Singapore" if job["mix"] == "singlish" else LOCALES.get(language)
    return {
        "mix": job["mix"], "task": job["task"], "subtype": job["subtype"],
        "register": register, "register_guide": REGISTER_GUIDE.get(register),
        "style_guide": style_guide if job["mix"] in {"singlish", "formal_en"} else None,
        "feature_goal": feature_goal(job),
        # Only explanation subtypes may name the feature in the user message.
        "feature_item": (job.get("features") or [{}])[0].get("item") if job["subtype"] in EXPLAINED_FEATURE else None,
        "domain": job.get("domain"), "setting": job.get("setting"),
        "speech_act_phrase": SPEECH_ACTS.get(job.get("speech_act")),
        "tone_phrase": TONES.get(job.get("tone")),
        "relationship_phrase": RELATIONSHIPS.get(job.get("speaker_relationship")),
        "persona": job.get("persona"),
        "length": length, "length_guide": LENGTH_GUIDE.get(length), "length_phrase": LENGTHS.get(length),
        "language": language, "language_rule": LANGUAGES.get(language),
        "language_register": job.get("language_register"),
        "locale": locale, "locale_rule": LOCALE_RULE if locale else None,
        "document": job.get("document"), "audience": job.get("audience"), "purpose": job.get("purpose"),
        "source_text": job.get("source_text"),
    }


class PromptBuilder:
    """Load every template pool once; render one (system, user) pair per job."""

    def __init__(self, root, style_guide, seed):
        self.root = Path(root)
        # Markdown headings in the style guide are file structure, not guidance.
        self.style_guide = "\n".join(line for line in style_guide.splitlines() if not line.startswith("#")).strip()
        self.seed = seed
        self.shared = ENVIRONMENT.from_string((self.root / SHARED).read_text(encoding="utf-8"))
        self.pools = {}
        for key in expected_pools():
            path = self.root / f"{key}.yaml"
            if not path.is_file():
                raise ValueError(f"Missing prompt pool {path}.")
            pool = yaml.safe_load(path.read_text(encoding="utf-8"))
            for field in ("system", "user", *(("user_with_source",) if "user_with_source" in pool else ())):
                templates = pool.get(field)
                if not isinstance(templates, list) or len(templates) != POOL_SIZE or not all(isinstance(t, str) and t.strip() for t in templates):
                    raise ValueError(f"{path}: {field} needs exactly {POOL_SIZE} nonempty templates.")
            if any("{{ shared }}" not in template for template in pool["system"]):
                raise ValueError(f"{path}: every system template must include {{{{ shared }}}}.")
            self.pools[key] = {field: [ENVIRONMENT.from_string(t) for t in pool[field]] for field in pool}

    @property
    def version(self):
        files = sorted(self.root.rglob("*"))
        sources = {str(path.relative_to(self.root)): path.read_text(encoding="utf-8") for path in files if path.is_file()}
        sources["style_guide"] = self.style_guide
        sources["builder"] = Path(__file__).read_text(encoding="utf-8")
        return sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:12]

    def build(self, job):
        """Return (system, user, chosen template indices) for one job."""
        key = pool_key(job)
        if key not in self.pools:
            raise ValueError(f"No prompt pool for {key}.")
        pool = self.pools[key]
        field = "user"
        if job.get("source_text"):
            if "user_with_source" not in pool:
                raise ValueError(f"{key} jobs cannot take a supplied source passage.")
            field = "user_with_source"
        rng = Random(f"{self.seed}:{job['id']}")
        system_index, user_index = rng.randrange(POOL_SIZE), rng.randrange(POOL_SIZE)
        values = context(job, self.style_guide)
        shared = self.shared.render(values).strip()
        system = pool["system"][system_index].render(values | {"shared": shared}).strip()
        user = pool[field][user_index].render(values).strip()
        if job.get("source_text") and job["source_text"] not in user:
            raise ValueError(f"{key} source template dropped the supplied source.")
        return system, user, {"system": system_index, "user": user_index, "user_field": field}
