"""Model-independent helpers for supervised fine-tuning."""

from collections.abc import Sequence


def assistant_only_labels(
    token_ids: Sequence[int], assistant_mask: Sequence[int]
) -> list[int]:
    """Apply the tokenizer's assistant mask using the trainer's ignore index."""
    if len(token_ids) != len(assistant_mask):
        raise ValueError("Token IDs and assistant mask must have equal lengths.")
    if any(value not in (0, 1) for value in assistant_mask):
        raise ValueError("Expected a binary assistant mask.")
    if not any(assistant_mask):
        raise ValueError("Expected at least one assistant token.")
    return [
        token if is_assistant else -100
        for token, is_assistant in zip(token_ids, assistant_mask, strict=True)
    ]
