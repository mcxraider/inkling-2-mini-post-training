# Singlish Inkling

A post-training scaffold for improving Singlish generation and comprehension. The planned workflow compares a base model, supervised fine-tuning (SFT), and direct preference optimization (DPO) on held-out benchmarks.

## Codebase Structure

```text
./
├── README.md                  # Overview, reproduction steps, and results
├── pyproject.toml + uv.lock   # Project metadata and dependencies locked with uv
├── Makefile                   # make generate / train-sft / eval-fast ...
├── .env.example               # Kimi, GPT-6.1 Sol judge, W&B, and HF settings. Never commit .env.
│
├── configs/                   # One YAML file per experiment
│   ├── data/   gen_sft.yaml, gen_replay.yaml, gen_replay_v4.yaml, mix_v4.yaml
│   ├── train/  sft_pilot.yaml, sft_v1.yaml, dpo_v1.yaml
│   ├── eval/   fast.yaml, full.yaml, external_eval_v2.yaml, multilingual_bench.yaml
│   └── serve/  sglang.yaml, vllm_replay.yaml, vllm_eval.yaml
│
├── prompts/                   # Versioned prompt templates
│   ├── distill/     5 system + 5 user templates per subtype (<mix>/<task>/<subtype>.yaml)
│   ├── generation/  en2sg.jinja, sg2en.jinja, comprehension.jinja, replay.jinja
│   ├── judge/       rubric_gen.jinja, pairwise_dpo.jinja
│   ├── eval/        SEAT and Global-MMLU prompts, Singlish judge rubric
│   └── style_guide.md         # What counts as good Singlish
│
├── data/                      # Gitignored except generated candidate shards (candidates/part-*.jsonl, index.json).
│                              # Create the directory tree with make init-data.
│   ├── external/              # Downloaded prompts and inputs, one directory per source
│   │   ├── tulu3_mixture/
│   │   ├── tulu3_if/
│   │   ├── numinamath/        # GSM8K and MATH sources excluded
│   │   ├── xlam/
│   │   ├── hermes_fc/
│   │   ├── ultrachat/
│   │   ├── wikipedia_en/      # Translation inputs
│   │   ├── wildguardmix/
│   │   └── coconot/
│   ├── generated/<run_id>/    # Raw, unfiltered outputs
│   │   ├── kimi/              # Singlish tasks, formal English, neighbouring languages
│   │   └── inkling_base/      # Replay and safety answers
│   ├── filtered/<run_id>/     # Survivors and drop_log.jsonl with a reason per drop
│   ├── processed/sft_v1/      # train.jsonl, val.jsonl, and manifest.json with slice counts
│   ├── preference/dpo_v1/     # SFT samples, 50 human labels, GPT-6.1 labels, judge agreement, and pairs
│   └── benchmarks/            # dev and test splits, plus CHECKSUMS
│       ├── external_eval/     # Frozen v1 SEAT + Global-MMLU zh/ms eval set (kept for prior runs)
│       ├── external_eval_v2/  # Current frozen eval set, dev/test (make eval-ext-set)
│       ├── singlish/          # sg_gen, sg_comp, minimal_pairs, mcq, register_leakage
│       └── regression/        # ifeval, gsm8k (test), math_500, bfcl (subset), flores_200 (devtest), xstest, rabakbench
│
├── src/singlish/              # Importable library code
│   ├── data/      schema.py, grid.py, generate.py, filters.py, dedup.py,
│   │              mix.py, decontaminate.py, progress.py, eval_prepare.py, eval_release.py, ...
│   ├── train/     sft.py, dpo.py, merge.py
│   ├── eval/      tasks.py, metrics.py, judge.py, harness.py, report.py,
│   │              multilingual_bench.py, sync_judge.py, batch_judge.py  # API benchmark: SEAT chrF++, Global-MMLU, LLM judge
│   ├── serve/     client.py  # OpenAI-compatible client for the SGLang endpoint
│   ├── labeling/  app.py     # Gradio labeling app
│   └── utils/     io.py, seed.py, run.py
│
├── scripts/                   # Thin entry points in pipeline order
│   ├── 01_screen_baseline.py
│   ├── 02_generate_sft.py
│   ├── 03_build_mix.py
│   ├── 04_train_sft.py
│   ├── 05_eval.py
│   ├── 06_sample_for_dpo.py
│   ├── 07_judge_pairs.py
│   └── 08_train_dpo.py
│
├── infra/modal/               # Cloud entry points
│   ├── serve_sglang.py
│   ├── train.py
│   ├── replay.py              # Offline vLLM replay (docs/modal_replay.md)
│   └── eval.py                # Offline vLLM external eval (docs/modal_eval.md)
│
├── tests/                     # Fast regression checks (test_schema.py, test_progress.py,
│                              # test_eval_prepare.py, test_multilingual_bench.py, ...)
│
├── notebooks/                 # Exploration only
├── outputs/                   # Gitignored run artifacts under runs/<run_id>/{config,metrics,samples}
└── reports/                   # Final tables, figures, and write-up draft
```

## Reproduce the local checks

From this directory, use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```sh
make init-data
make test
make generate ARGS=--check
make train-sft ARGS=--check
make eval-fast ARGS=--check
```

Make uses `uv run --locked --isolated` to install from `uv.lock` in a temporary environment. Use the same flags when running scripts directly to keep the repository free of a local `.venv`.

The generation and dataset assembly commands execute the SFT data pipeline. Training, evaluation, labeling, and deployment remain scaffold integration points. `--check` validates configuration without inference; it does not certify missing source data, native model templates, benchmark references, or provider connectivity. Copy `.env.example` to `.env` when connecting providers. Set `OPENAI_JUDGE_MODEL` to the actual GPT-6.1 Sol ID available to your account, `INKLING_BASE_MODEL` to the base model, and `INKLING_BASE_REVISION` to its pinned tokenizer revision.

The `pipeline` dependency group includes the external-source tools, chrF, symbolic maths, grouped quota selection, and native chat-template validation. Use `uv run --locked --isolated --python 3.12 --group pipeline` for direct pipeline commands; `make test`, `make generate-replay`, and `make build-mix` select this group automatically. The `bench` group (Python 3.12) adds the API-benchmark dependencies (sacrebleu, OpenAI client, pandas, plotting); the `bench-*` targets select it.

## Pull the external SFT inputs

The pull script lives at `src/data/pull_external.py`. The Make target uses Python 3.12 and the locked `external` dependency group. Use a Hugging Face account with approved access to [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) and [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix). Authenticate through the Hub login cache or set `HF_TOKEN` in the shell or the ignored `.env` file.

```sh
make pull-external ARGS=--check
make pull-external ARGS=--smoke
make pull-external ARGS="--smoke --source hermes_fc"
make pull-external
```

- `--check` checks pinned files and credentials, and validates the local benchmark references.
- `--smoke` validates up to 10 accepted rows per source using temporary files and scans at most 1,000 source records per dataset. It checks ingestion independently of benchmark readiness and reports each blocked or failed source.
- The full command screens and exports 4,560 inputs across nine source folders. The pinned revisions, source rules, and expected benchmark splits are in `configs/data/external_v1.yaml`.

Prepare the benchmark references before the full run. Put newline-delimited JSON files in the configured split directories under `data/benchmarks/`. Each line needs a `prompt` string or a `user_turns` list, with one entry per original turn. Include all five Singlish suites in dev and test and each configured regression test set, including the exact BFCL subset and RabakBench. Store the FLORES-200 devtest references under `regression/flores_200/test/`. Record each file in `data/benchmarks/CHECKSUMS` in SHA-256 checksum format using its path relative to the benchmark root. The screen includes additional JSONL references listed in that checksum file.

A completed source has `inputs.jsonl` and `manifest.json` under `data/external/<source>/<release>/`. The default pull configuration is `configs/data/external_v4.yaml`: it retains the previous default pull quotas and exports a fresh `v4` screened against the new benchmark references. Prior releases remain untouched. Existing replay preparations retain their older configuration identities; use the explicit v4 export and `gen_replay_v4.yaml` for new HTTP replay inputs. The manifest records the pinned source, filters, counts, and checksums. The script leaves completed sources in place and reuses matching artifacts on retry. To publish a changed export, copy the config, increment its `release`, and pass the copy using `ARGS="--config path/to/config.yaml"`.

Original tool calls, maths answers, instruction constraints, and reference responses are stored as verification metadata. Only regenerated assistant responses become training targets. Semantic benchmark similarity above 0.90 is adjudicated; unresolved suspicious inputs are excluded.

Run the pull-specific tests, including fixtures for gated sources, with `uv run --locked --isolated --python 3.12 --group external pytest`.

## Generate Kimi SFT candidates

The generator uses the repo's `.env` through `make generate`. Set
`AI_PLATFORM_BASE_URL` and `AI_PLATFORM_API_KEY`, or the existing
`KIMI_BASE_URL` and `KIMI_API_KEY` pair. Both models go through that gateway.
Model IDs live only in `.env`, never in committed config: `AUTHOR_MODEL` names
the **author** model and `KIMI_MODEL` (or `AI_PLATFORM_MODEL`) names the
**distill** model. `models:` in `configs/data/gen_sft.yaml` sets only their
reasoning efforts (author low, distill medium) and limits, and rejects a
`model:` key. Live runs refuse any other efforts.

Generation is distillation. Each subtype's pool,
`prompts/distill/<mix>/<task>/<subtype>.yaml`, declares its `kind`, its
`input` (`none`, `singlish`, `english`, `target` or `passage_question`), where
its Singlish feature lives (`feature_in`), and whether it writes Singlish. The
prompt builder (`src/singlish/data/prompt_builder.py`) validates this at load
time.

- **Call 1, author** (pools with input): the author model writes the text the
  user brings, such as a Singlish message, an English draft, or a
  target-language passage and question. Singlish input uses the fixed system
  prompt in `prompts/distill/_author/singlish_system.txt`, verbatim.
  Other inputs use `prompts/distill/_author/<input>.yaml`. Author gates check
  the text before call 2: no commentary, the right script and length, the
  assigned feature present, and no duplicates in the run. A failed gate retries
  with a new template, up to three attempts. A job with an approved
  `source_text` skips call 1.
- **Call 2, distillation**: the builder samples one of five system and five
  user templates, seeded by run seed and job ID. The authored text fills
  `{{ content }}`. Every system template includes
  `prompts/distill/_shared_system.jinja`, which covers register, the style
  guide (Singlish-output pools only), any output-feature goal, locale and
  grounding. Kimi's `reasoning_content` and reply become the assistant turn.

Only call 2 is trained on. The record stores its `[system, user, assistant]`.
The author output is kept for audit as `source_generation` and its reasoning is
discarded. `dual_register/side_by_side` is the only one-call pool. Reply checks
reject:

- side-by-side answers that are missing a section;
- replies that only ask a question back;
- missing lexical output features, recorded as `feature_realised`.

The report breaks down author attempts, gate and rejection reasons, feature
realisation and short reasoning traces by pool. Configure coverage and rate
limits in `configs/data/sft_coverage.yaml` and `configs/data/gen_sft.yaml`.
`requests_per_minute` is one gateway budget shared by author and distillation
calls, and a 429 from either role pauses both; `workers` sets how many jobs run
concurrently.
`scripts/render_prompt_samples.py` writes every template render and each pool's
5×5 pairing grid to `reports/prompt_samples.md` for review.

```sh
make generate ARGS="--spike --run-id kimi-distill-spike-02"
make generate ARGS="--run-id kimi-pilot-v1"
make generate ARGS="--profile main --run-id kimi-main-v1"
```

Each run writes `manifest.json`, `checkpoint.sqlite3`, `candidates/`, and
`report.json` under `data/generated/<run_id>/kimi/`. Candidates are sharded as
`candidates/part-NNNNN.jsonl` with at most `shard_size` (default 1000) records
each, so N candidates give ceil(N/1000) shards. `candidates/index.json` is
written last and lists each shard's record count and SHA-256 checksum. Readers
verify each indexed shard's checksum before use and reject missing or changed shards.
Runs exported before sharding fall back to a single `candidates.jsonl`, which has
no index checksum to verify. The spike covers 24 real
candidate jobs. Keep its outputs outside the training mix. To resume a run,
repeat the command with the same run ID and inputs.

While a run is going, the generator prints a status line to stderr: resolved jobs,
ok/rejected counts, active jobs, throughput, ETA and API calls. In a terminal it
redraws once a second. Piped to a log, it prints one line every 30 seconds. The same
snapshot goes to `data/generated/<run_id>/kimi/progress.json`, so another shell can
watch it (for example `watch -n5 cat data/generated/<run_id>/kimi/progress.json`).

The pilot generates all 2,217 planned candidates without a manual review pause.
The main run independently plans another 13,300 jobs under a fresh run ID and
requires no pilot approval. It does not resume or subtract the pilot's jobs:
completing both means 15,517 distillation calls plus 15,226 author calls,
excluding the spike and retries. New jobs may still resemble or duplicate pilot examples;
cross-run deduplication happens during dataset preparation.

Runs created before removal of exemplars and pilot review use incompatible
manifests. Use fresh run IDs; existing artifacts are left untouched.

The exported JSONL contains structurally valid candidates. Training selection
still requires quality filtering, coverage verification, and contamination
screening. Manifests and reports count author and distillation calls, retries,
and usage separately.
Use fresh run IDs after changes to prompt pools, sources, or generation logic.

Coverage uses nine parent feature groups, a unified vocabulary bank, one primary
requested feature per synthetic job, optional tone, and four relationship types
only for contextual dialogue. Communication style and acronym quotas are removed.
Requested features are not evidence of observed coverage.

Optional `authentic_inputs` and `wikipedia_inputs` paths in the generation config
replace synthetic jobs within existing plans. Authentic JSONL requires
`source_id`, `source_group_id`, `text`, `rights_status: approved`,
`license_or_consent`, and `redaction_reviewed: true`. Inputs are screened before
submission; authentic wording is preserved. Missing authentic data is reported
against the provisional 20% target. Do not submit private or unapproved material.

## Generate replay and safety candidates

Prepare checksummed external `v2` exports and an unmodified base-model endpoint
using `SGLANG_BASE_URL`, optional `SGLANG_API_KEY`, and `INKLING_BASE_MODEL`.

```sh
make generate-replay ARGS="--profile main --run-id base-main-v2"
```

Main replay generation plans 3,000 replay and 260 safety candidates. Maths and
approximately one-quarter of tool examples retain base-model task reasoning.
Safety inputs keep their original English wording and the base model writes the
answers; there is no Singlish safety rewrite and no Kimi call. The v2 WildGuardMix
export still contains 65 `singlish_input` rows that only existed for the removed
rewrite, so a v2 main replay fails before any request; English-only refill from v2
still works. Use the offline v3 workflow (`docs/modal_replay.md`) for new replay
runs. Tool fixtures are replayed only when the regenerated call matches their
name and arguments; no live tools execute. Stage checkpoints allow interrupted
runs to resume without repeating successful calls.

## Judge, refill, and release the SFT mix

Configure `generation_runs` in `configs/data/mix_v4.yaml` with run directories,
or use `input_files` for versioned candidate JSONL. The default output is a new
`data/processed/sft_v4` release. `mix_v4` retains `mix_v3` quotas and adds required screening references. `mix_v3` matches `mix_v1` without the
`safety/harmful_singlish` quota; `mix_v1.yaml` is kept for its existing releases. Supply frozen checksummed benchmarks, the actual
judge endpoint/model, and the pinned native tokenizer before a real build.

```sh
make build-mix ARGS=--check
make build-mix ARGS="--run-id dataset-main-v3"
make build-mix ARGS="--profile pilot --run-id dataset-pilot-v3"
```

The builder performs schema/native rendering checks, contamination screening,
task verification, contextual diagnostics, GPT judging, observed feature
annotation, semantic deduplication, coverage-aware selection, and grouped splitting.
Particle density, chrF overlap, length ratio, and language-confidence thresholds
produce warnings. Objective failures, critical errors, and unresolved uncertainty
prevent acceptance. A small independent repeat sample checks judge stability.

Quality initially requires a code-calculated weighted score of at least 4/5,
semantic/context score of at least 4/5, and no critical errors. These thresholds
remain provisional. There is no 100-label calibration requirement or manual
approval gate. Your later corrected copies must use a new dataset run/version;
changed content cannot reuse an old acceptance decision.

The `mix_v3`/`mix_v4` main release contains 11,950 records with a 5% grouped validation
split. The pilot contains 1,992 records with 1,200 Singlish and 792 retention
examples. Related source,
contrast, and semantic groups stay in one split. Exact quota shortfalls prevent a
complete release; provisional linguistic or authentic-source gaps are reported.
Manglish records require explicit speaker-validation metadata before acceptance.

Automatic targeted refill defaults to at most two rounds and 25% additional
candidate jobs, using the same generation and verification paths. Replay refill
uses unused exported inputs; an exhausted source pool is reported rather than
reusing prompts. All planning jobs count against the refill budget, including
rejected candidates. Set `refill.enabled: false` to inspect without further
generation requests.

Each build writes decisions, accepted candidates, deduplication, coverage,
stability, and refill audits under `data/filtered/<run_id>/`. Only a complete
selection is atomically published with `train.jsonl`, `val.jsonl`, and a manifest
containing input/config/prompt/model identities, counts, token lengths, and
checksums. Existing releases are immutable. Training exports omit teacher briefs
and verification references. Native rendering must preserve task reasoning and
assistant-only loss; examples are never silently truncated.

## Pipeline

| Step | Make targets | Intended outcome |
| --- | --- | --- |
| 01 | `screen-baseline` | Screen candidate base models on development benchmarks |
| 02 | `generate`, `generate-replay` | Preserve raw responses in the provider subdirectory under `data/generated/<run_id>/` |
| 03 | `build-mix` | Filter, deduplicate, decontaminate, and create the SFT split and manifest |
| 04 | `train-sft-pilot`, `train-sft` | Train SFT adapters from a selected base checkpoint |
| 05 | `eval-fast`, `eval-full` | Evaluate development and held-out test splits, respectively |
| 06–07 | `sample-for-dpo`, `judge-pairs` | Prepare candidate responses and preference labels |
| 08 | `train-dpo` | Train on chosen and rejected response pairs |

Keep experiment settings in `configs/` and prompt text in `prompts/`. Each downloaded source under `data/external/` has a `manifest.json` recording its Hugging Face revision, the filters applied, and the retained row count. Set `seeds` in the replay config to the relevant external inputs once they are available. Configure the replay model with `INKLING_BASE_MODEL`.

For hand-written examples, use JSONL with an `id` and `messages` in each row. Messages may start with a system message and then alternate between user and assistant, ending with an assistant response.

Use benchmark `dev` splits for iteration and reserve `test` splits for held-out evaluation. Check training prompts against both splits in both benchmark families before mixing the training data; the regression benchmarks are test-only, so their test splits are screened. Record SHA-256 hashes for released benchmark files in `data/benchmarks/CHECKSUMS` using paths relative to `data/benchmarks/`.

Use a fresh run ID or dataset version for each revision and preserve prior artifacts. Record resolved config, metrics, and samples under `outputs/runs/<run_id>/`.

## API benchmark: SEAT and Global-MMLU

`src/singlish/eval/multilingual_bench.py` compares API models on two tasks:

- SEAT English→Singlish (`seat/en2sg`), scored by corpus chrF++, cased and lowercased, with a breakdown by English length bin;
- Global-MMLU in Mandarin and Malay (`global_mmlu/zh`, `global_mmlu/ms`), scored by accuracy. It checks that Singlish fine-tuning does not erode the other languages.

**Source of truth.** New benchmarks read the immutable v2 release in `data/benchmarks/external_eval_v2/{dev,test}/`, built once by `make eval-ext-set` from `configs/eval/external_eval_v2.yaml`. The default split is `dev`; select `--eval-split test` only for final held-out evaluation. The historical v1 release at `data/benchmarks/external_eval/` remains readable using its original config and is exposed by prior tuning. The offline vLLM checkpoint evals use the same set, so API and checkpoint results line up row for row.

- **What comes from the set.** Samples (dev: 120 SEAT and 50 MMLU per language; test: 600 SEAT and 250 MMLU per language; zh and ms share questions), the frozen prompt text in each folder's `prompts.jsonl` (sent verbatim) and the reasoning effort per dataset: `none` for SEAT and `low` for Global-MMLU.
- **Verification.** Every run checks the set against its manifest checksums and the external_eval config identity, and scoring checks it again.
- **Effort override.** `--reasoning-effort` overrides the dataset effort for every model; `default` sends none.

The `eval_set:` block of `configs/eval/multilingual_bench.yaml` points at the external_eval config. The same file holds models, prices, generation settings and budget caps.

- **Inkling** calls go through the Hugging Face router with `HF_TOKEN` from `.env`.
- **Kimi** calls use the SFT generator's gateway client (`src/singlish/data/kimi.py`), so the endpoint, key and model ID come from `KIMI_BASE_URL`, `KIMI_API_KEY` and `KIMI_MODEL` in `.env`.
  - That client fixes reasoning effort when it is built, so the benchmark keeps one client per effort.
  - It sends no temperature (it uses the provider default) and reports no cost, so Kimi spend is estimated from list prices.

```sh
make bench-check                                   # validate the config (no network)
make bench-prepare                                 # verify the external_eval set: counts, checksums, efforts (no downloads)
make bench-pilot ARGS="--run-id bench-pilot-01"    # 20 per variant, then a full-run cost projection
make bench-infer ARGS="--run-id bench-full-01 --reuse-from bench-pilot-01 --dry-run"
make bench-infer ARGS="--run-id bench-full-01 --reuse-from bench-pilot-01"
make bench-score ARGS="--run-id bench-full-01"     # offline; never calls a model
make bench-report ARGS="--run-id bench-full-01"
```

How a run behaves:

- **Outputs.** Each run writes to `outputs/multilingual_bench/<run_id>/`:
  - `responses.jsonl`: one row per call, with prompt, raw answer, reasoning, tokens, cost, latency and provider;
  - `paired.jsonl`: one row per prompt, with every model's answer;
  - `scores/external-eval-v2-repeated-letter/`: versioned summary, per-sample scores, `judge_accounting.csv`, figures and report. Old score/report artifacts are retained; offline scoring does not rebuild `paired.jsonl`.
  - The run manifest records the eval set's path, release, manifest sha256, counts and the effort sent per variant and model.
- **Resuming.** Re-running a run ID resumes it and re-attempts rows that ended in errors. `--retry-failed` also re-runs empty and truncated answers.
- **Fresh run IDs.** Changing models, generation settings, effort or the eval set needs a new run ID. `--reuse-from` copies finished rows that have an identical configuration.
- **Older runs.** Runs made before the switch to external_eval (`data/eval/`, with sg2en and English MMLU) stay on disk but cannot be re-scored by this version.
- **Order and `--limit`.** Samples run in a seeded shuffle of the set. `--limit N` and the pilot take the first N, and zh and ms share the same questions.
- **Budget.** The guard reserves the worst-case cost before each call. Calls it does not dispatch are reported as a shortfall.
- **Fine-tuned checkpoints.** To evaluate one through an API, add a model entry with its own `base_url` and `api_key_env` (for example `SGLANG_BASE_URL`/`SGLANG_API_KEY`). The questions and prompts stay identical across runs.

### Fresh split release and contamination screening

`make eval-ext-set` builds both v2 splits atomically, allocating test before dev. It excludes the union of the required frozen v1 set, API responses and offline prepared inputs under the configured run roots. `exposure.json` records the exclusion identities, input-file checksums and screening references. Preserve all relevant historical run directories, or add their locations to the v2 config before publication. An unrecognised historical input or insufficient fresh source pool fails publication; it never shrinks quotas or reuses exposed examples. A published release reuses its frozen exposure snapshot rather than changing when new runs appear.

Run `make eval-ext-screening` explicitly after publication. It exports SEAT and MMLU dev/test references, exposed historical inputs, and full SEAT; it verifies existing entries and atomically publishes benchmark-relative SHA-256 entries in `data/benchmarks/CHECKSUMS`. Identical reruns are safe; conflicts and changed files fail. The full-SEAT export may access the pinned HF source. Other required Singlish and regression suites must still be supplied: external eval alone does not establish ingestion readiness. Changed screening identities require fresh ingestion, replay preparation and mix releases. `external_v4.yaml` and `mix_v4.yaml` require these references and preserve previous release configs.

Global-MMLU's primary API accuracy is **lenient**: `DD`, `DDD`, and `(DD)` resolve to D. Strict accuracy accepts only a single bare option with surrounding punctuation; repeated options do not improve it. Mixed letters remain invalid. New API/offline summaries identify the scoring version as `external-eval-v2-repeated-letter`.

Cache-write fields and rates follow the official [prompt caching usage contract](https://developers.openai.com/api/docs/guides/prompt-caching#monitor-cache-performance) and [GPT-6.1 Sol pricing notes](https://developers.openai.com/api/docs/models/gpt-6.1-sol). Only `cache_write_tokens` is treated as reported writes; similarly named provider fields remain raw audit data. The new estimate policy is `usage-v2-ordinary-input-unspecified-writes`. Estimates are not invoices; Kimi remains a list-price estimate.

Judge folders with missing or incompatible recorded schemas are skipped with a visible diagnostic. Malformed rows claiming the supported schema fail with file/line context. Existing pre-SSOT runs remain unsupported; do not migrate them by weakening identity checks.

### LLM judge for SEAT en2sg

The judge grades each usable Singlish candidate independently and blind against the rubric in `prompts/eval/singlish_judge_system.md`. It scores meaning fidelity, naturalness, register and fluency (1–5), plus an offensive-caricature flag. Source text and references come from the inference run's verified frozen benchmark; grading never regenerates candidate answers.

**Normal API execution is the default.** Set `OPENAI_JUDGE_MODEL=gpt-6.1-sol` and `OPENAI_API_KEY` in `.env`. The judge uses the OpenAI Responses API with low reasoning, Standard processing, an 8,192-token allowance including reasoning, a warm-up request and eight concurrent workers. It omits temperature and sends the same system prompt, schema and stable cache key on every request. Completed grades are saved immediately; no upload, Batch job or completion window is involved.

#### Continue this run without resending the 200 Batch candidates

Run `bench-test-20261204-8192-v1` contains 600 Singlish candidates per model. Batch `batch_6b12c42657c881909e890f3324a4eed9` already owns 100 candidates per model. The rejected full Batch executed nothing and must not be selected as a reuse source.

```sh
make bench-judge ARGS="--run-id bench-test-20261204-8192-v1 --execution sync --judge-id singlish-judge-v7-sync-low-8192 --reuse-batch-id batch_6b12c42657c881909e890f3324a4eed9 --budget-usd 80 --dry-run"
# Expect: total 1200, Batch-reserved 200, normal candidates/pending 1000 (500 per model).
# Execute only after reviewing the preview: repeat the command without --dry-run.
```

`--reuse-batch-id` verifies the exact request/mapping checksums and candidate identities, and freezes the exclusions in the new normal judge's manifest before dispatch. It does not contact OpenAI or collect Batch results. Exclusions persist automatically on resume, even if the flag is omitted. Changed or overlapping mappings and incompatible grading contracts fail before requests are sent. A fresh normal run with matching Batch reservations refuses to run if the reuse flag was omitted, preventing accidental resubmission.

All 200 candidates remain reserved regardless of whether their Batch results are pending, failed or invalid. Neither resume nor `--retry-failed` sends them to the normal API. Repeating the normal execution command sends only unfinished eligible normal work. `--retry-failed` explicitly authorizes another attempt for invalid, refused, truncated or uncertain normal outcomes.

**One combined report.** The normal judge links the original Batch source rather than copying or relabeling its results. Until collection, the 200 are reported as pending/reserved. After collection, offline scoring automatically merges valid results into one comparison, with up to 600 grades per model. The rejected full Batch's placeholder failures are excluded from the merged comparison. Source directories, execution modes, source judge IDs and Batch IDs remain available for audit.

Collect the existing Batch manually using its original saved configuration; this command does not submit another group:

```sh
make bench-judge ARGS="--config outputs/benchmark_run_configs/bench-test-20261204-8192-v1-judge-low.yaml --run-id bench-test-20261204-8192-v1 --execution batch --batch-action collect --budget-usd 80"
make bench-score ARGS="--run-id bench-test-20261204-8192-v1"
make bench-report ARGS="--run-id bench-test-20261204-8192-v1"
```

The report, figures and CSVs are under `outputs/multilingual_bench/<run>/scores/external-eval-v2-repeated-letter/`. Scoring and reporting make no model calls. They preserve chrF++ and MMLU metrics and add judge means, confidence intervals, paired comparisons, distributions, evidence grounding, coverage and costs by execution method.

#### Resume, errors and budget

- A per-judge lock prevents concurrent normal executions. `attempts.jsonl` is an append-only durable ledger for individual API attempts; `judgments.jsonl` holds outcomes for the latest-grade view. `inflight.json` records dispatches before sending. Interrupted requests with uncertain acceptance are held until explicit `--retry-failed`; durable responses are recovered without re-sending.
- Retryable definitive HTTP failures get at most six attempts. The client honors `Retry-After`, including shared cooldown for 429 responses, with exponential backoff and jitter otherwise. Authentication, model access or shared request-configuration failures stop further dispatch. Unknown usage stays reserved, not zero.
- The $80 migration ceiling is shared across normal attempt costs, active/uncertain normal requests and the linked Batch's known spend or conservative outstanding reservation. Resume includes prior attempts. Budget shortfalls are visible and do not trigger extra calls.
- Normal calls use Standard prices (per million tokens): $2 input, $0.10 cached input, $2.50 reported 30-minute cache writes, and $10 output including reasoning. Batch calls retain their own half-rate pricing. Unspecified writes are priced as ordinary input; usage and billing completeness remain explicit. Cache hits are not assumed by the initial estimate. A 1,000-call run averaging 3,500 uncached input and 1,000 output tokens is about $17 before retries and separately reported writes; the preview is an estimate, not a ceiling.
- Changes to model, effort, output allowance, rubric, schema or context require a fresh judge ID. The transport-independent grading contract must match before Batch and normal results can be merged. Budget and cache-routing keys do not change the rubric.

Existing Batch status and collection remain available using the original Batch configuration. No polling or follow-on submissions start automatically. The Batch queued-token limit covers all queued inputs for a model; a `token_limit_exceeded` rejection reporting zero executed requests can be collected without recording a model charge. Upload success alone does not establish completed grading. See the official [Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses), [rate-limit guidance](https://developers.openai.com/api/docs/guides/rate-limits#error-mitigation) and [pricing](https://developers.openai.com/api/docs/pricing).

## Results

| Model | Singlish generation | Comprehension | Minimal pairs |
| --- | --- | --- | --- |
| Base | Pending | Pending | Pending |
| SFT pilot | Pending | Pending | Pending |
| SFT v1 | Pending | Pending | Pending |
| DPO v1 | Pending | Pending | Pending |

## Modal offline replay (v3)

The CPU-to-H100 replay workflow, revised source quotas, frozen held-out exports,
and resume/download commands are documented in [docs/modal_replay.md](docs/modal_replay.md).
Start with `make replay-check`. All offline inference settings are in
`configs/serve/vllm_replay.yaml`; the legacy HTTP replay workflow remains available.

## Modal offline external eval

Zero-shot, greedy checkpoint evaluation on SEAT English→Singlish (chrF++) and
Global-MMLU zh/ms (accuracy) runs on Modal with offline vLLM through
`infra/modal/eval.py`. It reads the same frozen set in `data/benchmarks/external_eval_v2/{dev,test}/`
as the API benchmark. Build that set once with `make eval-ext-set`, run with
`make eval-ext-all`, then `make eval-ext-fetch` and score locally with `make eval-ext-score`
(`src/singlish/eval/metrics.py`; never calls a model). Data settings are in
`configs/eval/external_eval_v2.yaml` and inference settings in `configs/serve/vllm_eval.yaml`
(override with `INKLING_VLLM_CONFIG`). Full workflow: [docs/modal_eval.md](docs/modal_eval.md).
