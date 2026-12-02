"""Validate supplied source material before including it in generation jobs."""

from hashlib import sha256
from pathlib import Path

from singlish.utils.io import read_jsonl


def group_split(group_id, seed=42, validation_fraction=.05):
    value = int(sha256(f"{seed}:{group_id}".encode()).hexdigest()[:16], 16) / 16**16
    return "val" if value < validation_fraction else "train"


def load_authentic(path, seed=42):
    """Rights/redaction approval is supplied by the source owner, never inferred."""
    sources = []
    seen = set()
    for row in read_jsonl(Path(path)):
        for field in ("source_id", "source_group_id", "text"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Authentic source requires nonempty {field}.")
        if row["source_id"] in seen:
            raise ValueError("Authentic source IDs must be unique.")
        if row.get("rights_status") != "approved" or not row.get("license_or_consent"):
            raise ValueError("Authentic sources require approved rights and licence/consent provenance.")
        if row.get("redaction_reviewed") is not True:
            raise ValueError("Authentic sources require documented redaction review before API submission.")
        seen.add(row["source_id"])
        sources.append({
            **row,
            "split_group_hint": group_split(row["source_group_id"], seed),
        })
    return sources


def apply_source_jobs(jobs, config, screen=None):
    """Replace compatible synthetic jobs without adding candidate requests."""
    result = [dict(job) for job in jobs]
    authentic_path = config.get("authentic_inputs")
    if authentic_path:
        excluded = set(config.get("excluded_source_ids", []))
        sources = [row for row in load_authentic(authentic_path, config.get("seed", 42)) if row["source_id"] not in excluded]
        eligible = [job for job in result if job["mix"] == "singlish" and (
            job["task"] in {"sg2en", "comprehension", "conversation"}
            or job["subtype"] == "sg_paragraph_to_english"
        )]
        limit = round(sum(job["mix"] == "singlish" for job in result) * config.get("authentic_fraction", .20))
        if sources and eligible[:limit] and screen is None:
            raise ValueError("Supplied sources require benchmark screening before API submission.")
        for job, source in zip(eligible[:limit], sources):
            if screen(source["text"]) is not True:
                raise ValueError(f"Authentic source {source['source_id']} did not clear contamination screening.")
            job.update(
                source="authentic_grounded", input_source="human_authored",
                source_text=source["text"], source_id=source["source_id"],
                source_group_id=source["source_group_id"],
                split_group_hint=source["split_group_hint"],
                provenance={key: source.get(key) for key in (
                    "license_or_consent", "rights_status", "redaction_reviewed", "redactions", "source_uri"
                )},
                features=[], primary_feature=None,
                source_screen_benchmark_sha256=getattr(screen, "benchmark_sha256", None),
            )
            # Supplied utterances are not expanded into invented multi-turn inputs.
            job["turns"] = 1
            job["tone"] = None
            job["speech_act"] = None
            job["speaker_relationship"] = source.get("speaker_relationship")
            job["domain"] = source.get("domain")
            job["setting"] = "Use the supplied source's own context only; do not add unsupported facts."
            job["length"] = source.get("length", job["length"])
    wikipedia_path = config.get("wikipedia_inputs")
    if wikipedia_path:
        excluded = set(config.get("excluded_source_ids", []))
        sources = [row for row in read_jsonl(Path(wikipedia_path)) if row.get("id", f"wikipedia:{row.get('article_id')}") not in excluded]
        eligible = [job for job in result if job["mix"] == "neighbour" and job["language"] != "Manglish" and job["task"] == "translate"]
        if len(sources) < len(eligible):
            raise ValueError(f"Wikipedia inputs shortfall: {len(sources)}/{len(eligible)} required.")
        if eligible and screen is None:
            raise ValueError("Wikipedia inputs require benchmark screening before API submission.")
        for job, source in zip(eligible, sources):
            text = source.get("prompt")
            if not isinstance(text, str) or not text.strip() or not source.get("article_id") or not source.get("article_url"):
                raise ValueError("Wikipedia sources require prompt, article_id and article_url attribution.")
            if screen(text) is not True:
                raise ValueError("Wikipedia input did not clear contamination screening.")
            group = f"wikipedia:{source['article_id']}"
            job.update(
                source="public_dataset", input_source="public_dataset", source_text=text,
                source_id=source.get("id", group), source_group_id=group,
                split_group_hint=group_split(group, config.get("seed", 42)),
                provenance={**source.get("provenance", {}), **{key: source.get(key) for key in ("article_id", "article_url", "article_title")}},
                verification={"reference_answer": text, "translation_requires_reference_check": True},
                source_screen_benchmark_sha256=getattr(screen, "benchmark_sha256", None),
            )
    return result
