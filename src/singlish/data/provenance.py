"""Validate source rights and wording at the dataset boundary, including manual imports."""

from urllib.parse import urlsplit


def _text(record, field):
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Source provenance requires nonempty {field}.")
    return value


def _messages(record, role):
    return [message.get("content") or "" for message in record.get("messages", []) if message.get("role") == role]


def validate_provenance(record):
    """Run before any judge API call; generation-time checks alone are insufficient."""
    source = record.get("source", "synthetic")
    if source == "authentic_grounded":
        if record.get("input_source") != "human_authored":
            raise ValueError("Authentic-grounded input_source must be human_authored.")
        target = record.get("target_source")
        if target not in {"teacher_generated", "human_authored", "human_corrected"}:
            raise ValueError("Authentic-grounded target_source must identify the target author.")
        _text(record, "source_id")
        _text(record, "source_group_id")
        text = _text(record, "source_text")
        provenance = record.get("provenance")
        if not isinstance(provenance, dict) or provenance.get("rights_status") != "approved":
            raise ValueError("Authentic sources require approved rights provenance.")
        _text(provenance, "license_or_consent")
        if provenance.get("redaction_reviewed") is not True:
            raise ValueError("Authentic sources require documented redaction review before API submission.")
        if not any(text in message for message in _messages(record, "user")):
            # Human-authored targets may be grounded in an English counterpart;
            # the quality judge independently assesses prompt/target meaning.
            if target == "teacher_generated" or not any(text in message for message in _messages(record, "assistant")):
                raise ValueError("Authentic source wording was not preserved verbatim in the training conversation.")
    elif source == "public_dataset":
        _text(record, "source_id")
        group = _text(record, "source_group_id")
        if record.get("input_source") != "public_dataset":
            raise ValueError("Public dataset inputs must retain input_source=public_dataset.")
        provenance = record.get("provenance") or {}
        if not isinstance(provenance, dict):
            raise ValueError("Public source provenance must be an object.")
        wikipedia = group.startswith("wikipedia:") or record.get("source_dataset") == "wikipedia_en" or "article_url" in provenance
        if wikipedia:
            article = provenance.get("article_id")
            if type(article) not in {str, int} or not str(article).strip():
                raise ValueError("Wikipedia source requires article_id attribution.")
            url = _text(provenance, "article_url")
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or not (parsed.hostname == "wikipedia.org" or parsed.hostname.endswith(".wikipedia.org")) or parsed.username or parsed.password:
                raise ValueError("Wikipedia source requires an HTTPS Wikipedia article attribution URL.")
            text = _text(record, "source_text")
            if record.get("subtype") == "target_to_en":
                verification = record.get("verification")
                if not isinstance(verification, dict) or verification.get("reference_answer") != text or verification.get("translation_requires_reference_check") is not True:
                    raise ValueError("Reverse Wikipedia translations must preserve the separate English verification reference.")
                # This is the generated target-language input captured before manual editing.
                target_source = _text(verification, "source_text")
                if not any(target_source in message for message in _messages(record, "user")):
                    raise ValueError("Wikipedia translation input wording changed after generation.")
                if any(text in message for message in _messages(record, "user")):
                    raise ValueError("Wikipedia English reference leaked into the target-language input.")
            elif not any(text in message for message in _messages(record, "user")):
                raise ValueError("Wikipedia source wording was not preserved verbatim in the user context.")
