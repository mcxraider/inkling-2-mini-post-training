# Singlish reference editorial review

Reviewed all 600 records with exactly three subagents (lines 1–200, 201–400, 401–600), followed by a parent pass over all decisions.

- 398 references kept.
- 110 confident reference corrections applied in `samples.corrected.draft.jsonl`.
- 92 unresolved cases retained verbatim in that draft, awaiting user labels.

## Files

- `questions.md`: every unresolved case, original source/reference, candidate when available, and a specific question.
- `confident_fixes.md`: each correction with its rationale.
- `review.jsonl`: complete row-by-row audit, including unchanged rows.
- `labels.template.jsonl`: optional machine-readable response form. Fill the ground-truth reference and, only if necessary, corrected source. Null means unanswered.
- `review_manifest.json`: identities, counts, and hashes.
- `original.samples.jsonl`: byte-identical snapshot of the published source.
- `batch_1.jsonl`, `batch_2.jsonl`, `batch_3.jsonl`: original subagent decisions; the consolidated review takes precedence where the parent refined decisions.

Line numbers are 1-based physical file lines, not `row_index` and not the numeric suffix of `sample_id`.

The corrected draft is an editorial artifact, not an executable benchmark release. The published `data/benchmarks/external_eval/` files, prompts, config, and checksums are unchanged. Following human labels, the corrected benchmark needs a fresh release/root and matching samples, rendered prompt references, manifests, and checksums. Previous benchmark results continue to refer to the original release.

Validation: all 600 audit records match their original identities and order; only reference fields differ in the 110 confident-fix rows; unresolved rows are unchanged; original source matches its snapshot and checksum; all files in the published external-eval manifest pass SHA-256 verification. No pipeline code changed, no model/provider calls ran, and the test suite was not needed for these data-review artifacts.
