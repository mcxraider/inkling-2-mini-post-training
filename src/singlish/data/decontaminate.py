"""Exact prompt overlap checks for train and benchmark splits."""

from collections.abc import Iterable
from unicodedata import normalize


def normalize_prompt(prompt: str) -> str:
    return " ".join(normalize("NFKC", prompt).casefold().split())


def remove_benchmark_overlaps(
    training_prompts: Iterable[str], benchmark_prompts: Iterable[str]
) -> list[str]:
    """Keep prompts without normalized exact matches in the benchmarks."""
    blocked = {normalize_prompt(prompt) for prompt in benchmark_prompts}
    return [prompt for prompt in training_prompts if normalize_prompt(prompt) not in blocked]
