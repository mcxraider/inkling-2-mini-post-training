# External eval on Modal (offline vLLM)

Zero-shot, greedy evaluation of an Inkling checkpoint on:

| Dataset | Jobs | Metric | Reasoning |
|---|---:|---|---|
| SEAT English→Singlish | dev 120; test 600 | chrF++ (corpus, bootstrap CI) | none |
| Global-MMLU `zh` | dev 50; test 250 | accuracy (strict and lenient letter) | low |
| Global-MMLU `ms` | dev 50; test 250 (aligned IDs) | accuracy | low |

New runs default to **dev**. Pass `--eval-split test` to upload/prepare/generate/all only for final held-out evaluation, using fresh preparation/run IDs. API runs use the same flag and frozen split. The selected split/config is checked against preparation before GPU allocation. `INKLING_EVAL_CONFIG` selects a different eval config, including the preserved v1 config for historical data. V1 is exposed by prior tuning, not a clean held-out result.

`make eval-ext-set` builds both splits locally, excluding the required v1 release and configured historical API/offline input files. It records a checksummed exposure inventory, fails on unrecognised inputs or fresh-pool shortfalls, and never changes a published release. `make eval-ext-screening` publishes screening references and CHECKSUMS for new ingestion/mix releases; other benchmark suites remain required. Modal receives only the selected split's verified bytes (including its exposure snapshot), never samples or downloads data.

## How it fits together

```
local (once)  build_eval_set: pinned HF files -> stratified sample + rendered prompts
              -> data/benchmarks/external_eval_v2/{dev,test}/{singlish,mandarin,malay}/   <- single source of truth
Modal CPU     upload (byte-identical copy) -> prepare: + pinned checkpoint -> eval_preparations/<id>/prepared_inputs.jsonl
Modal GPU     offline_replay.py (unchanged) streams the job file into vLLM
```

```
data/benchmarks/external_eval_v2/{dev,test}/
  manifest.json                 # identity (seed 42, revisions, strata, template sha256s), stats, file sha256s; written last
  singlish/  samples.jsonl prompts.jsonl manifest.json   # SEAT en->Singlish, dev 120 / test 600
  mandarin/  samples.jsonl prompts.jsonl manifest.json   # Global-MMLU zh, dev 50 / test 250
  malay/     samples.jsonl prompts.jsonl manifest.json   # Global-MMLU ms, dev 50 / test 250 (same sample_ids as mandarin)
```

- **Eval set** (`src/singlish/data/eval_prepare.py`, `configs/eval/external_eval_v2.yaml`): model-independent
  and immutable. SEAT is de-duplicated on the English side and stratified across five English-length
  quantile bins. Global-MMLU keeps only IDs present in every language with the same answer, subject and
  category, then allocates each split proportionally across `subject_category`. Every language gets identical IDs.
  Prompts are rendered once and frozen with the data. A published set is verified and reused, never
  resampled. Changing a sampling field or a prompt template requires a new `eval_set_root` and `release`.
  Reasoning effort is job-level.
- **Upload**: `prepare` and `all` first verify the local folder and upload it (identical files are kept,
  differing ones fail). Modal never downloads or re-samples datasets; the HF secret is used only for the checkpoint.
- **Jobs**: one single-turn job per sample in the `replay_steps` shape, with the prompt taken verbatim from `prompts.jsonl`. A Global-MMLU question has one
  `source_group_id` across languages, so it is handled by the same worker in each.
- **Streaming**: `infra/modal/eval.py` reuses `init_run` and `supervise` with the offline replay worker
  (continuous replenishment, per-request SQLite checkpoints, resume).
- **Inference settings** (`configs/serve/vllm_eval.yaml`): temperature 0, `max_tokens` 4096, speculation off.
  Prompts are shared with the API benchmark (`prompts/eval/`).

## Commands

```sh
make eval-ext-check                                   # local config validation only
make eval-ext-set                                     # once: download (seed 42) into data/benchmarks/external_eval_v2/{dev,test}
make eval-ext-upload                                  # optional; prepare/all upload automatically
make eval-ext-all ARGS="--job-profile spike --preparation-id base-eval-v2-dev-spike --run-id base-eval-v2-dev-spike"
make eval-ext-all ARGS="--preparation-id base-eval-v2-dev --run-id base-eval-v2-dev"
make eval-ext-fetch ARGS="--run-id base-eval-v2-dev --output outputs/modal/base-eval-v2-dev"
make eval-ext-score ARGS="--run-dir outputs/modal/base-eval-v2-dev"   # writes versioned scores-external-eval-v2-repeated-letter.json
```

For the fine-tuned checkpoint, copy `vllm_eval.yaml`, set `model.name_or_path` (and ideally `revision`),
and run with `INKLING_VLLM_CONFIG=/abs/path.yaml` and fresh preparation and run IDs. The eval set is
reused, so both checkpoints receive byte-identical prompts. Private repositories need `HF_TOKEN` in the
`huggingface` Modal secret. The worker's runtime smoke probes include a native tool call, so a
checkpoint that has lost tool calling fails before the workload starts.

Rejected jobs (truncated, context limit, parser failure) are scored as an empty translation or a
wrong answer, and are counted in `scores.json`.

## Keeping SEAT out of fine-tuning data

`python -m singlish.data.eval_prepare --export-seat-benchmark` freezes all 1,603 SEAT pairs to
`data/benchmarks/eval/seat/test/seat.jsonl` and prints the `CHECKSUMS` line. When cutting the next
external or mix release, add that line to `data/benchmarks/CHECKSUMS` and `eval/seat/test` to its
`benchmark_splits` so `BenchmarkScreen` excludes SEAT from training inputs. Existing v3 releases are
not changed, because the `CHECKSUMS` hash is part of their preparation identity.
