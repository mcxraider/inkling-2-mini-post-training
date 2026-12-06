# Repository instructions

No writing of comments here in this repository for any of the code edits. docs are okay

## Scope and orientation

This repository develops Singlish generation and comprehension through base-model evaluation, supervised fine-tuning (SFT), and direct preference optimization (DPO).

Read `README.md` for the workflow and the relevant YAML in `configs/` before changing a pipeline stage. Data generation and dataset assembly execute real pipelines; several training, evaluation, labeling, and deployment entry points remain scaffold integration points. Inspect the entry point before treating a successful configuration check as an executable backend.

## Where changes belong

- Put reusable logic in `src/singlish/`; keep the numbered `scripts/` as thin entry points. External-source ingestion lives in `src/data/pull_external.py`.
- Keep experiment settings in `configs/`, prompt text in `prompts/`, and cloud entry points in `infra/modal/`. Offline replay (`make replay-check`, `replay-*`) is documented in `docs/modal_replay.md`; its inference settings live in `configs/serve/vllm_replay.yaml`. Offline checkpoint eval (`make eval-ext-*`, `infra/modal/eval.py`) is documented in `docs/modal_eval.md`; its data settings live in `configs/eval/external_eval_v2.yaml` (v1 is kept for its existing release) and its inference settings in `configs/serve/vllm_eval.yaml`. The API benchmark (`make bench-*`, `src/singlish/eval/multilingual_bench.py`) is configured in `configs/eval/multilingual_bench.yaml`, with the SEAT judge in `src/singlish/eval/sync_judge.py` and `batch_judge.py` (`make bench-judge`); eval prompts and the judge rubric live in `prompts/eval/`. The SFT translation holdout supplement (`make bench-sft-prepare`, `src/singlish/data/sft_holdout.py`) is configured in `configs/eval/sft_holdout_v1.yaml` and benchmarked through `configs/eval/multilingual_bench_sft_holdout_v1.yaml`; `make bench-combine` (`src/singlish/eval/bench_combine.py`) merges it offline with a base run without pooling scores.
- Post-generation SFT preparation runs in order: `make export-generated` (`src/singlish/data/export_generated.py`) flattens Kimi candidate shards into a fresh directory; `make dedup-all` / `dedup-exact` / `dedup-fuzzy` (`src/singlish/data/dedup_cli.py`, DataTrove via the `dedup` group) are configured in `configs/data/dedup.yaml`; `make prepare-sft` (`src/singlish/data/prepare_sft.py`) defaults to `configs/data/prepare_sft_v3.yaml`, which extends the v1 release additively via `src/singlish/data/sft_supplements.py` (frozen SEAT and Global-MMLU rows; v2 and the dedup-only `prepare_sft.yaml` stay for their releases) and writes messages-only exports to `data/SFT/{train,test}/`. Mix-time benchmark contamination embeddings live in `src/singlish/data/embeddings.py`.
- Read `prompts/style_guide.md` before changing Singlish prompts, linguistic checks, or quality criteria. Read the relevant prompt pools and `src/singlish/data/prompt_builder.py` before changing distillation behavior.
- Keep exploration in `notebooks/` and final write-ups in `reports/`. Store generated datasets under ignored `data/` and run artifacts under ignored `outputs/`. `.gitignore` admits only generated candidate shards (`data/generated/**/candidates/part-*.jsonl` and `index.json`); published releases (the combined export, post-dedup output, `inkling2-mini-sft-v1` and `data/SFT/`, frozen benchmarks, and selected `outputs/` benchmark runs) were force-added and must not be rewritten in place.

## Local commands and validation

Use `uv` with the committed lockfile. Run commands with `uv run --locked --isolated` to avoid creating a repository-local `.venv`. The project supports Python 3.11+, while the external, pipeline, and bench dependency groups require Python 3.12.

```sh
make test
# Focused regression checks:
uv run --locked --isolated --python 3.12 --group pipeline pytest tests/test_schema.py

# Configuration checks for the affected stages:
make generate ARGS=--check
make build-mix ARGS=--check
make train-sft ARGS=--check
make eval-fast ARGS=--check
```

Use the `Makefile` for other stage commands and dependency groups. Run focused tests while iterating and `make test` for code changes before handoff. For prompt changes, include `tests/test_prompt_builder.py` and `tests/test_prompt_lint.py`; inspect rendered prompts when template structure or wording changes. Use `scripts/render_prompt_samples.py` to regenerate the review artifact when needed.

Treat `--check` as configuration validation only: it does not establish source availability, native model-template correctness, benchmark readiness, or provider connectivity. Report which checks ran and any prerequisites that prevented validation. Keep routine validation local; live generation, provider calls, downloads, and cloud runs should follow the user's requested scope.

## Data and experiment invariants

- Preserve previous run artifacts and immutable dataset releases. Use fresh run IDs or dataset versions when prompts, sources, generation logic, or accepted content change. Resume only with matching inputs and identities.
- Preserve pinned source revisions, seeds, resolved configuration, provenance, counts, and checksums so runs remain reproducible. Publish completed selections atomically; quota shortfalls must remain visible. Generated candidates are sharded under `candidates/` with a checksummed `index.json`; verify shard checksums on read. New mixes use `configs/data/mix_v6.yaml` (pulls use `configs/data/external_v4.yaml`, replay uses `gen_replay_v4.yaml`); keep earlier mix configs for their existing releases.
- Iterate on benchmark `dev` splits and reserve `test` splits for held-out evaluation. Screen training inputs against both splits in both benchmark families. Benchmark references must match `data/benchmarks/CHECKSUMS`, with paths relative to the benchmark root.
- `data/benchmarks/external_eval_v2/{dev,test}/` (built by `make eval-ext-set`; the earlier `external_eval/` v1 set stays readable) is the single source of truth for both the API benchmark and the offline vLLM eval. It is built once locally and is immutable. Changing a sampling field or prompt template requires a new `eval_set_root` and `release`. Modal receives a byte-identical upload and never downloads or re-samples datasets.
- Keep related source, contrast, and duplicate-linked groups in the same train/validation split. Requested features are planning metadata; observed feature realization determines coverage.
- Validate chat/tool records through `src/singlish/data/schema.py` and preserve native tokenizer rendering, task reasoning, and assistant-only loss masking. Surface oversized examples rather than silently truncating them.
- Train on the distillation response, retaining author output only as audit metadata. Exclude teacher briefs and verification references from training exports. Preserve tool fixtures as verification metadata; replay must not execute live tools.
- Submit authentic inputs only with approved rights/consent and completed redaction review. Preserve authentic wording and required provenance metadata.

## Provider configuration and secrets

Use `.env.example` as the variable reference; keep credentials in the ignored `.env` or shell environment. Never commit secrets, raw datasets, or generated run outputs.

For Kimi SFT generation, model IDs belong in environment variables, not committed YAML. Preserve the author/distillation separation and the enforced reasoning efforts in the current generator and configuration. Changes to these contracts must update validation, tests, and the relevant README instructions together.

## Maintaining these instructions

Treat `AGENTS.md` as the source document and keep `CLAUDE.md` byte-for-byte identical. After editing these instructions, run `cp AGENTS.md CLAUDE.md` and verify with `cmp AGENTS.md CLAUDE.md`.
