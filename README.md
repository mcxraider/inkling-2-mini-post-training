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
│   ├── data/   gen_sft.yaml, gen_replay.yaml, gen_replay_v4.yaml, mix_v6.yaml,
│   │           dedup.yaml, prepare_sft.yaml, prepare_sft_v2.yaml, prepare_sft_v3.yaml
│   ├── train/  sft_pilot.yaml, sft_v1.yaml, dpo_v1.yaml
│   ├── eval/   fast.yaml, full.yaml, external_eval_v2.yaml, multilingual_bench.yaml,
│   │           sft_holdout_v1.yaml, multilingual_bench_sft_holdout_v1.yaml
│   └── serve/  sglang.yaml, vllm_replay.yaml, vllm_eval.yaml
│
├── prompts/                   # Versioned prompt templates
│   ├── distill/     5 system + 5 user templates per subtype (<mix>/<task>/<subtype>.yaml)
│   ├── generation/  en2sg.jinja, sg2en.jinja, comprehension.jinja, replay.jinja
│   ├── judge/       rubric_gen.jinja, pairwise_dpo.jinja
│   ├── eval/        SEAT and Global-MMLU prompts, Singlish judge rubric
│   └── style_guide.md         # What counts as good Singlish
│
├── data/                      # Gitignored except generated candidate shards (candidates/part-*.jsonl, index.json)
│                              # and force-added published releases (combined export, post-dedup,
│                              # inkling2-mini-sft-v1, data/SFT/, frozen benchmarks, baseline PDF in eval/).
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
│   ├── generated/combined/    # Flat shard export (make export-generated)
│   ├── filtered/<run_id>/     # Survivors and drop_log.jsonl with a reason per drop
│   ├── processed/sft_v1/      # train.jsonl, val.jsonl, and manifest.json with slice counts
│   ├── processed/post-dedup/  # Standalone exact → fuzzy dedup output (make dedup-all)
│   ├── processed/inkling2-mini-sft-v1/  # Base SFT preparation audit and manifest (dedup-to-95/5)
│   ├── processed/sft-mmlu-rehearsal-v1/ # Frozen Global-MMLU rehearsal selection (reused, never resampled)
│   ├── processed/inkling2-mini-sft-v2/  # Additive SFT audit and manifest (prepare_sft_v2.yaml)
│   ├── processed/inkling2-mini-sft-v3/  # Current additive SFT audit and manifest (make prepare-sft)
│   ├── SFT/{train,test}/      # Messages-only SFT exports for the trainer
│   ├── preference/dpo_v1/     # SFT samples, 50 human labels, GPT-6.1 labels, judge agreement, and pairs
│   └── benchmarks/            # dev and test splits, plus CHECKSUMS
│       ├── external_eval/     # Frozen v1 SEAT + Global-MMLU zh/ms eval set (kept for prior runs)
│       ├── external_eval_v2/  # Current frozen eval set, dev/test (make eval-ext-set)
│       ├── sft_holdout_v1/    # SFT translation holdout supplement (make bench-sft-prepare)
│       ├── singlish/          # sg_gen, sg_comp, minimal_pairs, mcq, register_leakage
│       └── regression/        # ifeval, gsm8k (test), math_500, bfcl (subset), flores_200 (devtest), xstest, rabakbench
│
├── src/singlish/              # Importable library code
│   ├── data/      schema.py, grid.py, generate.py, filters.py, dedup.py, dedup_cli.py,
│   │              datatrove_dedup.py, embeddings.py, similarity.py, mix.py, decontaminate.py,
│   │              export_generated.py, prepare_sft.py, sft_supplements.py, sft_holdout.py, progress.py,
│   │              eval_prepare.py, eval_release.py, ...
│   ├── train/     sft.py, dpo.py, merge.py
│   ├── eval/      tasks.py, metrics.py, judge.py, harness.py, report.py,
│   │              multilingual_bench.py, sync_judge.py, batch_judge.py  # API benchmark: SEAT chrF++, Global-MMLU, LLM judge
│   │              bench_combine.py  # Offline combined report for base + supplement runs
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
│   ├── 08_train_dpo.py
│   ├── export_generated.py    # make export-generated
│   ├── prepare_sft.py         # make prepare-sft
│   ├── prepare_sft_holdout.py # make bench-sft-prepare
│   └── render_prompt_samples.py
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
├── outputs/                   # Gitignored run artifacts under runs/<run_id>/{config,metrics,samples};
│                              # selected benchmark runs, dedup audit, and reference review are force-added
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

The `pipeline` dependency group includes the external-source tools, chrF, symbolic maths, grouped quota selection, and native chat-template validation. Use `uv run --locked --isolated --python 3.12 --group pipeline` for direct pipeline commands; `make test`, `make generate-replay`, and `make build-mix` select this group automatically. The `bench` group (Python 3.12) adds the API-benchmark dependencies (sacrebleu, OpenAI client, pandas, plotting); the `bench-*` targets select it. The `dedup` group (pinned DataTrove 0.10.1, also included by `pipeline`) backs the `dedup-*` targets.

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

## Export generated SFT shards

Use the export command after the selected Kimi generation runs have finished. It
copies their raw candidate shards into a single flat directory for convenient
transfer or inspection. It does not filter, deduplicate, screen for benchmark
contamination, or produce a training dataset; use the normal mix pipeline for
those steps.

```sh
make export-generated ARGS="--output data/generated/combined-v1 --exclude kimi-distill-spike-02"
```

### Select the input runs

By default, the command looks under `data/generated` for immediate child
folders containing `kimi/candidates/index.json`. It includes every such run,
including pilot or spike runs, so review the folders first. Pass `--exclude`
with a run folder name for each run to omit:

```sh
make export-generated ARGS="--output data/generated/combined-v2 --exclude kimi-distill-spike-02 --exclude kimi-pilot-01"
```

Use `--root PATH` to discover runs under a different generated-data root. The
output default remains `data/generated/combined` even when `--root` changes;
pass `--output PATH` explicitly if needed. Run folders without a Kimi candidate
index, including legacy single-file exports and replay-only runs, are not
included. An existing combined export is not treated as a source run. The
command fails if it finds no eligible runs.

### Output and integrity

Runs are processed in sorted folder-name order, and shards follow the order in
each source index. Their contents are copied byte-for-byte, without joining or
repacking records, and named consecutively from `part-00000.jsonl`. For example,
if `main` has two shards and `pilot` has one, the output contains:

```text
combined-v1/
├── part-00000.jsonl  # main shard 0
├── part-00001.jsonl  # main shard 1
├── part-00002.jsonl  # pilot shard 0
└── index.json
```

The export index records the total record count, each output shard's count and
SHA-256 checksum, its source run and original path, and the SHA-256 checksum of
each source index. Counts are taken from the source indexes. Before publishing,
the command checks indexed source shards against their checksums, verifies each
copy, and checks that each source index has not changed during its export. A
missing or changed shard causes an error. Wait for generation to finish before
exporting: an index alone does not establish that a run is complete.

The export is staged in a temporary directory next to the destination and
published only after the checks succeed. It refuses an existing destination,
including the default `data/generated/combined`, to preserve previous exports.
Choose a fresh output path for every new export. Neither the source runs nor
existing exports are modified. The flat export is a convenience artifact; the
mix configuration continues to reference the original generation runs.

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

`make build-mix` uses `configs/data/mix_v6.yaml`, combining the immutable
`kimi-pilot-01` and `kimi-main-v1` candidate shards into one screening pool.
Add replay/safety runs to `generation_runs` before attempting the complete release,
or use `input_files` for versioned candidate JSONL. The default output is a new
`data/processed/sft_v6` release. `mix_v6` retains `mix_v5` quotas and screening
references, uses OpenAI embeddings only for benchmark contamination screening,
and replaces semantic deduplication with exact and fuzzy deduplication. Earlier
mix configs remain available for their existing releases; new builds use the
current exact/fuzzy implementation. `mix_v4` retains
`mix_v3` quotas and adds required screening references. `mix_v3` matches `mix_v1` without the
`safety/harmful_singlish` quota; `mix_v1.yaml` is kept for its existing releases. Supply frozen checksummed benchmarks, the actual
judge endpoint/model, and the pinned native tokenizer before a real build.

```sh
make build-mix ARGS=--check
make build-mix ARGS="--run-id dataset-main-v6"
make build-mix ARGS="--profile pilot --run-id dataset-pilot-v6"
```

### OpenAI embeddings for the SFT mix

`mix_v6` uses `text-embedding-3-small` at 1,536 dimensions through the official
`https://api.openai.com/v1/embeddings` endpoint and the existing `OPENAI_API_KEY`
variable in `.env`. Judge and Kimi gateway URL settings do not redirect embedding
requests. Benchmark spans and candidate text are sent to this endpoint during a
real build. `--check` validates settings and candidate checksums locally; it does
not require credentials, instantiate a tokenizer, download models, or call APIs.

Cosine similarity strictly greater than 0.90 flags benchmark contamination.
The judge resolves contamination flags; unresolved contamination remains excluded.
There is no embedding-based duplicate retrieval, semantic duplicate judging, or
semantic duplicate removal. Quality judging and contamination screening remain.
Source, contrast, and duplicate-linked groups stay together in the train/validation
split; explicitly supplied historical grouping metadata is still honored.

The encoder preserves existing text extraction and adds no E5 query prefix.
It tokenizes with `cl100k_base`, treating special-looking strings as ordinary text.
Inputs over 8,000 tokens are split without truncation; chunk vectors are pooled
with token-count weights and normalized. Pooling can dilute localized overlap;
this implementation does not perform chunk-to-chunk retrieval. Sequential requests
contain at most 128 inputs and 100,000 tokens, with default limits of 60 requests
and 100,000 tokens per minute. Settings are in the `embedding` section. Timeouts,
connection failures, HTTP 429 and HTTP 5xx retry up to five attempts, honoring
`Retry-After`; permanent errors and exhausted retries abort screening.

A persistent SQLite cache under ignored `data/filtered/embedding_cache/` stores
checksummed vectors by exact token content, model, endpoint, dimensions and
chunking policy. Completed batches survive interruptions and are reused across
contamination screening and refill rounds. Preserve this cache with run artifacts:
the API model name is not an immutable model revision. Corrupt vectors fail closed;
there is no automatic E5 fallback. A shared cache should be retained for matching
runs; cold re-embedding can yield different vectors if the hosted model changes.

Each successful build writes `embeddings.json` with used vector keys/checksums,
requested/returned model identities and invocation usage. The release manifest
records the embedding identity, vector-inventory checksum and usage summary.
`embedding-invocation-*.json` files preserve usage and completed vector identities
on success or failure. Usage includes reported tokens, requests, retries,
cache hits/misses and chunk counts; failed requests with unavailable usage are
explicitly counted as unknown, so these totals are not an invoice.
`similarity.json` samples up to 20 nearest comparisons per threshold (up to ten
on each side, including equality on the lower side), with IDs and cosine scores.
These diagnostics do not tune thresholds or create an approval gate.

Use fresh dataset run IDs and output releases after changing embedding settings.
Mix configs through v4 retain E5, as do existing upstream ingestion and replay
preparation configs. For example, select a previous config explicitly with
`make build-mix ARGS="--config configs/data/mix_v4.yaml --run-id dataset-legacy-new"`.
Routine validation uses mocked transport; neither a live embedding smoke test nor
a complete paid data build is part of implementation validation.

The builder performs schema/native rendering checks, contamination screening,
task verification, contextual diagnostics, GPT judging, observed feature
annotation, exact then fuzzy deduplication, coverage-aware selection, and grouped splitting.
Particle density, chrF overlap, length ratio, and language-confidence thresholds
produce warnings. Objective failures, critical errors, and unresolved uncertainty
prevent acceptance. A small independent repeat sample checks judge stability.

Quality initially requires a code-calculated weighted score of at least 4/5,
semantic/context score of at least 4/5, and no critical errors. These thresholds
remain provisional. There is no 100-label calibration requirement or manual
approval gate. Your later corrected copies must use a new dataset run/version;
changed content cannot reuse an old acceptance decision.

The `mix_v3`/`mix_v4`/`mix_v5`/`mix_v6` main release contains 11,950 records with a 5% grouped validation
split. The pilot contains 1,992 records with 1,200 Singlish and 792 retention
examples. Related source,
contrast, and duplicate-linked groups stay in one split. Exact quota shortfalls prevent a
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

### Exact and fuzzy deduplication

The builder runs exact then fuzzy deduplication after quality approval, with an
additional early exact pass to avoid redundant quality calls. The standalone
pipeline reads the single source folder configured in `configs/data/dedup.yaml`:
`data/generated/combined/`, with 17 immediate JSONL shards expected.

```sh
make dedup-all
make dedup-all ARGS=--check
```

The pipeline validates and reads shards in filename order, preserving row order
within each shard. It assembles `pre-dedup-candidates.jsonl`, then reads that exact
file for exact → fuzzy deduplication. Shards remain untouched. Missing/empty
folders, unexpected shard counts, malformed records, empty shards, and repeated
record IDs fail with actionable errors. Generated pre/post files and audit
filenames are excluded from discovery; nested directories are not scanned.

The default output is `data/processed/post-dedup/`:

```text
pre-dedup-candidates.jsonl
post-dedup-candidates.jsonl
survivors.jsonl
decisions.jsonl
groups.jsonl
manifest.json
intermediate/
```

`post-dedup-candidates.jsonl` is the canonical final dataset; `survivors.jsonl`
is a byte-identical compatibility copy. The manifest records the ordered shard
inventory, per-shard counts/checksums, merged input count/checksum, final counts,
settings, and output checksums. If the folder contains an `index.json`, its
shard inventory, counts, and checksums are verified as well. The complete
directory is published atomically.
Use a fresh output directory after changing inputs or settings; identical reruns
verify checksums and reuse completed output.

Override the folder or output explicitly, or run either stage independently:

```sh
make dedup-all ARGS="--input-folder /absolute/path/combined --output-dir /absolute/path/new-run"
make dedup-exact ARGS="--output-dir data/processed/exact-new"
make dedup-fuzzy ARGS="--input data/processed/exact-new --output-dir data/processed/fuzzy-new"
```

The config's `expected_shards` must match the source folder. Legacy repeatable
`--input` file arguments and previous stage directories remain supported, and
cannot be combined with `--input-folder`. Explicit `--input` overrides the
configured source folder. Stage-directory chaining verifies checksums and carries
forward audits/grouping links, including historical four-file outputs. Indexed
candidate shards are checksum-verified before reading. `--check` writes nothing
and does not run deduplication. The standalone commands require no credentials,
embeddings, judges, benchmarks, or native tokenizer. Dataset-builder input
selection remains configured separately in the mix config.

Both entry points use pinned DataTrove 0.10.1 through the `dedup` dependency
group (also included by `pipeline`). Make targets install the required libraries
through the committed lockfile. No model or tokenizer assets are downloaded.

Exact matching runs DataTrove's `ExactDedupSignature`, `ExactFindDedups`, and
`ExactDedupFilter` stages on canonical conversation/tool content. Canonical
string equality verifies removals and restores distinct content if a 64-bit
hash collision occurs. SHA-256 content hashes remain in the audit. Exact
matching preserves case, code whitespace, reasoning, and tool arguments.

Fuzzy matching uses DataTrove's `MinhashDedupSignature` with **five-word
shingles, 14 bands of eight hashes (112 values), seed 42, and 64-bit hashes**.
The corresponding configuration keys are `n_grams`, `num_buckets`,
`hashes_per_bucket`, and `seed`. A local Unicode word tokenizer includes letters,
numbers, combining marks, and underscores; text is NFKC-normalized and casefolded.
Numbers and diacritics are preserved. Word-based matching has limited recall
for languages written without word separators. Texts with fewer than five
words after role labelling receive exact deduplication only.

Only role-labelled user and assistant text contributes to similarity, with the
shared user output-format block removed. System text and reasoning are excluded
from the score. Every pair within each matching band is retrieved, including
nonadjacent members; pairs are removed only when actual shingle Jaccard
similarity is **at least 0.91**, configured by `fuzzy_threshold`. LSH retrieval
is approximate and can miss qualifying pairs.

Automatic fuzzy removal requires matching system instructions, message
structure, tool definitions, calls, arguments, and results. Different reasoning
does not prevent fuzzy removal; the retained record keeps its full reasoning.
Protected contrast variants remain. Representatives inherit `contrast_group_ids`
from removed records, so protection survives independent stage chaining.
Survivors are preferred by quality score, observed-feature rarity, then ID.
Every removal directly matches a retained representative. DataTrove's default
connected-component clustering/filtering is deliberately replaced by this
verified policy. This lexical policy does not adjudicate subtle meaning changes.

The `intermediate/` directory retains exact signatures, native discovery files,
verified survivor positions, fuzzy signatures, complete candidate pairs, settings,
and mappings from ranked stage positions to original IDs and record checksums.
Its files are checksummed in the release manifest and verified on reuse and
stage chaining. Mix builds retain equivalent artifacts under the run's audit
directory, with an inventory in `deduplication-artifacts.json`. These artifacts
are audit metadata and never enter training exports.

Each standalone output contains the pre/post datasets, `survivors.jsonl`,
`decisions.jsonl`, `groups.jsonl`, and a checksummed `manifest.json`. Each decision stores both full
records as `left_record` and `right_record`, the stage/method, numeric score,
threshold, reason, action, and retained/removed IDs. Exact scores are `1.0` with
the matching hash; fuzzy scores are actual Jaccard values. Protected matches
have action `retain` and explain the protection. Run and round identify the
origin of every decision. For example:

```sh
jq 'select(.action == "remove") | {method, score, reason, kept_id, removed_id, left_record, right_record}' data/processed/post-dedup/decisions.jsonl
```

Dataset builds write the same decision format in `deduplication.jsonl`, retain
round history in `deduplication-round-N.jsonl`, and save grouping links in
`deduplication-groups.jsonl`. Audits remain outside training exports and may
contain full training reasoning and provenance; keep them in ignored artifact
directories. Historical artifacts are not rewritten.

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

**All new grading uses the normal API.** Set `OPENAI_JUDGE_MODEL=gpt-6.1-sol` and `OPENAI_API_KEY` in `.env`. The judge uses the OpenAI Responses API with low reasoning, Standard processing, an 8,192-token allowance including reasoning, a warm-up request and eight concurrent workers. It omits temperature and sends the same system prompt, schema and stable cache key on every request. Completed grades are saved immediately; no upload, Batch job or completion window is involved.

#### Grade a complete run through the normal API

```sh
make bench-judge ARGS="--run-id <new-inference-run-id> --dry-run"
make bench-judge ARGS="--run-id <new-inference-run-id>"
make bench-score ARGS="--run-id <new-inference-run-id>"
make bench-report ARGS="--run-id <new-inference-run-id>"
```

Without `--limit` or `--models`, the judge selects every usable SEAT answer in the inference run: 600 per model on the test split, or 1,200 for two models. New inference runs must explicitly select `--eval-split test`; the default remains dev. Budget caps, missing answers and provider failures can leave a visible shortfall. A dry run shows pending judgments and projected costs without making API calls.

Batch submission and candidate reservations are no longer supported. All new grades use the normal Responses API. The default judge ID is `singlish-judge-v8-sync-low-8192`; it does not inherit the historical 200-candidate reservation. Using this new ID on the existing test run grades all 1,200 candidates normally, including candidates previously graded by Batch, and incurs new API charges. Completed grades under the same new ID are reused on resume. `--retry-failed` explicitly retries invalid, refused, truncated or uncertain outcomes.

Historical Batch artifacts and combined reports remain readable offline. A historical judge ID that links Batch results cannot be resumed for new grading; use a fresh judge ID. Historical datasets, grades and run artifacts are preserved.

The report, figures and CSVs are under `outputs/multilingual_bench/<run>/scores/external-eval-v2-repeated-letter/`. Scoring and reporting make no model calls.


#### Resume, errors and budget

- A per-judge lock prevents concurrent normal executions. `attempts.jsonl` is an append-only durable ledger for individual API attempts; `judgments.jsonl` holds outcomes for the latest-grade view. `inflight.json` records dispatches before sending. Interrupted requests with uncertain acceptance are held until explicit `--retry-failed`; durable responses are recovered without re-sending.
- Retryable definitive HTTP failures get at most six attempts. The client honors `Retry-After`, including shared cooldown for 429 responses, with exponential backoff and jitter otherwise. Authentication, model access or shared request-configuration failures stop further dispatch. Unknown usage stays reserved, not zero.
- The $80 judge budget covers normal attempt costs and active or uncertain normal requests. Resume includes prior attempts. Budget shortfalls are visible and do not trigger extra calls.
- Normal calls use Standard prices (per million tokens): $2 input, $0.10 cached input, $2.50 reported 30-minute cache writes, and $10 output including reasoning. Historical Batch reports retain their recorded prices. Unspecified writes are priced as ordinary input; usage and billing completeness remain explicit. Cache hits are not assumed by the initial estimate. A 1,200-call run averaging 3,500 uncached input and 1,000 output tokens is about $20.40 before retries and separately reported writes; the preview is an estimate, not a ceiling.
- Changes to model, effort, output allowance, rubric, schema or context require a fresh judge ID. Budget and cache-routing keys do not change the rubric.

See the official [Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses), [rate-limit guidance](https://developers.openai.com/api/docs/guides/rate-limits#error-mitigation) and [pricing](https://developers.openai.com/api/docs/pricing).

### SFT translation holdout supplement

The API benchmark can add the English→Singlish portion of the prepared SFT test
split without rerunning SEAT, Mandarin or Malay. This is a separate suite named
**SFT translation holdout**, using synthetic distillation answers as references.
Kimi generated these targets, so its reference-based scores are not independent
human assessments. Scores are never pooled with SEAT.

`configs/eval/sft_holdout_v1.yaml` identifies the completed SFT preparation release,
the test/train exports, and the frozen SEAT dev/test sets. Preparation verifies
checksums, assignment order, provenance IDs and source/contrast/duplicate group
boundaries. Only test assignments labeled `singlish/en2sg/rewrite` are eligible.
The English source comes from `source_generation.text`; the recorded user-template
index and register must reproduce the cleaned SFT user message exactly. The final
assistant `content` becomes the reference, preserving Unicode and paragraph
boundaries. Reasoning, teacher systems, author briefs and feature requirements
never enter evaluation prompts. The original register remains audit metadata;
the unchanged SEAT prompt asks for generic natural colloquial Singlish.

Sources matching normalized training translation sources, frozen SEAT dev/test
sources, or an earlier accepted supplement source are excluded with an audit.
This checks exact normalized overlap, not semantic contamination. The current
release has 760 test rows, 132 eligible rewrites and one training-source overlap,
leaving **131 examples / 262 inference calls for two models**.

```sh
make bench-sft-prepare
make bench-prepare ARGS="--config configs/eval/multilingual_bench_sft_holdout_v1.yaml"
make bench-infer ARGS="--config configs/eval/multilingual_bench_sft_holdout_v1.yaml --run-id bench-sft-holdout-v1 --tasks seat --variants en2sg --dry-run"
make bench-infer ARGS="--config configs/eval/multilingual_bench_sft_holdout_v1.yaml --run-id bench-sft-holdout-v1 --tasks seat --variants en2sg"
make bench-judge ARGS="--config configs/eval/multilingual_bench_sft_holdout_v1.yaml --run-id bench-sft-holdout-v1 --dry-run"
make bench-judge ARGS="--config configs/eval/multilingual_bench_sft_holdout_v1.yaml --run-id bench-sft-holdout-v1"
make bench-score ARGS="--run-id bench-sft-holdout-v1"
make bench-report ARGS="--run-id bench-sft-holdout-v1"
make bench-combine ARGS="--base-run bench-test-20261204-8192-v1 --supplement-run bench-sft-holdout-v1 --report-id bench-test-plus-sft-holdout-v1"
```

The frozen supplement lives at `data/benchmarks/sft_holdout_v1/test/`, with
`samples.jsonl`, `prompts.jsonl`, `provenance.jsonl` and `exclusions.jsonl` under
`singlish/`. The completion manifest records inputs, checksums, counts and the
SEAT test length-bin edges. Preparation stages the release and publishes its
manifest last, then atomically registers its samples in benchmark `CHECKSUMS`
for future ingestion screening. Identical reruns verify and reuse the release;
changed inputs or prompts require a new config, release and output directory.
Existing SFT train/test files are never modified.

The dedicated benchmark config uses `eval_set.kind: sft_holdout`, exposes only
`seat/en2sg`, and reuses the translation inference/scoring/judging implementation.
The default source kind remains `external_eval`. Model and generation contracts
are checked against the recorded baseline, including the 8,192-token generation
allowance and `none` reasoning effort. Before inference, the current gateway
identity must match. Before judging, the model, endpoint, rubric, schema, context,
reasoning and output allowance must match the baseline's
`singlish-judge-v7-sync-low-8192` grading contract. Mismatches fail before calls.
The supplement gets its own run and judge IDs; do not use `--reuse-from` across
datasets. The existing resume, failure and budget controls apply.

`bench-combine` is offline and needs no provider credentials. It verifies both
frozen datasets, candidate/judgment binding, matching grading contracts and
current scores before publishing
`outputs/multilingual_bench/combined/<report-id>/`. The report includes the
existing SEAT/Mandarin/Malay results and separate holdout results, with coverage,
failures, confidence intervals and cost accounting. `comparison.csv` carries
suite and source-run columns; `per_sample.jsonl` concatenates scored records with
`suite` and `source_run_id`; `summary.json` preserves each source summary. The
manifest records source and derived-file checksums. Historical and supplement
spend stay separate. Neither source run is rewritten. Reuse a report ID only for
identical inputs; changed results need a fresh report ID. Modal evaluation is
not extended by this API-only supplement.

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

## Prepare the deduplicated Inkling SFT split

The default `make prepare-sft` now uses `configs/data/prepare_sft_v3.yaml`.
V3 preserves v2 training (14,621 rows) and its 1,360 test rows, then appends the
frozen benchmark's 250 Malay and 250 Mandarin rows to test only (1,860 total).
Frozen prompts and official answers are preserved; dev rows remain excluded.
Training overlaps, count mismatches and language ID misalignment fail publication.
Outputs use fresh `inkling2-mini-sft-v3` paths. Existing releases stay unchanged.
The frozen rehearsal selection is reused without resampling. The following
section describes the v2 foundation; reproduce it with an explicit v2 config.

The v2 configuration builds the additive `inkling2-mini-sft-v2` release:

```sh
make prepare-sft
```

`configs/data/prepare_sft_v2.yaml` verifies and extends the completed v1 release.
It preserves all 14,421 Kimi training rows and 760 Kimi test rows in their original
order and split, then appends 100 Global-MMLU Malay and 100 Mandarin examples to
training, and the exact 600 frozen `external_eval_v2/test` SEAT examples to test.
The resulting messages-only exports are `data/SFT/train/inkling2-mini-sft-v2.jsonl`
(14,621 rows) and `data/SFT/test/inkling2-mini-sft-v2.jsonl` (1,360 rows).
The 131 Kimi translation benchmark examples already belong to the 760 test rows;
they are not duplicated. Benchmark and v1 releases remain unchanged.

The pipeline verifies the base manifests, assignments, audits, group integrity
and split checksums, both external benchmark splits and their release manifest,
and every existing reference in `data/benchmarks/CHECKSUMS`. SEAT uses frozen
benchmark prompts and human references verbatim, belongs only to test, and is
checked for normalized exact source/prompt overlap with base training data.

MMLU selection uses the benchmark's pinned source revision and subject-category
sampler with seed 42. It selects 100 aligned question IDs shared by Malay and
Mandarin, excluding current benchmark dev/test and recorded historical IDs
(currently 570), plus normalized question-and-option duplicates. The existing
language-specific prompts are paired with official A–D answers. No reasoning is
invented for either supplement. MMLU rows go only to training to provide rehearsal
exposure; effectiveness against forgetting still needs post-training evaluation.

The first run freezes MMLU rows, prompts, provenance, source hashes, exclusions,
selection and file checksums in `data/processed/sft-mmlu-rehearsal-v1/`. It may fetch
the two pinned source files if absent from the Hugging Face cache. Subsequent runs
verify and reuse that selection without fetching or resampling. Use
`HF_HUB_OFFLINE=1 make prepare-sft` when source files and tokenizer assets are
already cached and network access is unwanted. Missing prerequisites, selection
shortfalls, corruption and changed frozen identities fail explicitly.

The new preparation audit lives at `data/processed/inkling2-mini-sft-v2/`, with
aligned cleaned rows, assignments, reasoning audits, warnings, representative
supplement renderings, source/split counts and input/output hashes. Supplemental
length bins use v1's cutoffs; the original 95/5 split is never recomputed. New rows
are schema-validated and rendered with the same pinned native low-effort template;
sequences above 4,096 tokens are reported without truncation. Outputs are staged,
input hashes rechecked, and the completion manifest published last. Existing
output paths are refused. To rebuild into a fresh release, copy the v2 config and
choose fresh processed/train/test paths; keep the supplement directory to reuse
the frozen selection, or choose a fresh supplement version if its identity changes.
Generated v2 data remains ignored and is not committed automatically.

The original dedup-to-95/5 preparation mode remains available explicitly:

```sh
make prepare-sft ARGS="--config configs/data/prepare_sft.yaml"
```

`configs/data/prepare_sft.yaml` prepares the completed dedup export at
`data/processed/post-dedup/post-dedup-candidates.jsonl`. It verifies the dedup
manifest and group checksums, removes teacher system prompts and the known
trailing user JSON-format instruction, and exports conversational JSONL. Each
training row contains only `messages`: a user turn and an assistant turn with
plain-text `content` and, when nonempty, separate `reasoning_content`. Valid
legacy `{"answer": "..."}` responses are unwrapped; malformed apparent wrappers,
empty answers, invalid conversations, and unrecognized prompt suffixes block
publication and produce a timestamped errors file beside the processed release.

Reasoning sanitization removes entire sentences mentioning JSON or answer-wrapper
keys, values, or strings. Standalone lines are segmented separately using English
sentence spans. Other sentences and the final answer remain unchanged, including
Unicode and paragraph boundaries. A sentence combining formatting instructions
with useful reasoning is removed in full. If all reasoning is removed, the
assistant retains its final answer and omits `reasoning_content`. This is a
rule-based cleanup, not a semantic quality review; inspect its audit before
training, especially quoted uses of `"answer"` and mixed-purpose sentences.

The official `thinkingmachines/Inkling-2-Mini` tokenizer is pinned to a full Hub
commit in the config. The command downloads tokenizer assets only, validates
native rendering at low reasoning effort, and reports full sequence lengths
above 4,096 tokens without truncating or excluding them. The final JSONL does
not contain rendered text, model special tokens, token IDs, labels, or effort
metadata. The future trainer must apply this same native template with
`reasoning_effort="low"`; its default effort may differ. TRL integration and
assistant-only loss masking still need separate verification.

Answer length is measured using native tokens in final assistant `content`,
excluding reasoning and template tokens. Nearest-rank 1/3 and 2/3 quantiles define
short, medium, and long; equal token lengths stay together. Seed 42 selects a
95/5 split, with `ceil(0.05 * N)` test rows and proportional bin allocation using
largest-remainder rounding. Related source, contrast, and duplicate groups stay
in one split; infeasible grouped allocations fail rather than leak groups.
The source candidate's requested `length` metadata is not used for stratification.

Outputs are ignored data artifacts by default; the `inkling2-mini-sft-v1` release
listed below has been force-added to the repository:

- `data/processed/inkling2-mini-sft-v1/cleaned.jsonl`: converted examples before splitting.
- `reasoning_audit.jsonl` in that directory: original/sanitized reasoning and removed sentence spans and rules.
- `assignments.jsonl`: IDs, original candidate provenance, length bins, token counts, and split assignments in cleaned-row order. Filtering its rows by split gives the corresponding train/test file order.
- `warnings.jsonl` and `rendered_samples.jsonl`: empty-reasoning/long-sequence warnings and six native renderings.
- `manifest.json`: completion marker, resolved config, source/tokenizer identities, counts, sanitization totals, and output checksums.
- `data/SFT/train/inkling2-mini-sft-v1.jsonl` and `data/SFT/test/inkling2-mini-sft-v1.jsonl`: messages-only files for the future trainer.

The command stages and checks all outputs before publication and publishes the
completion manifest last. Treat a release as complete only when its processed
manifest exists and all checksums match. Existing release destinations are
refused. For changed inputs or preprocessing, copy the config, choose fresh
processed/train/test paths, and use `make prepare-sft ARGS="--config path/to/config.yaml"`.
This preparation does not run the mix pipeline's quality judging or additional
benchmark screening, and it does not start training or make generation calls.

## MLflow tracking server pilot

The local Optuna and one-H100-per-container SFT workflow is implemented in
`src/[1]-sft/`. Start with `make sft-check`; deployment, pilot, scaling from one
to four workers, optional MLflow, and adapter/merged Hub export are documented in
[docs/modal_sft.md](docs/modal_sft.md). This workflow uses
`configs/train/sft_modal.yaml` and dedicated `sft-*` Make targets; legacy
`train-sft` targets retain their existing scaffold semantics.

The default SFT config runs exactly one full three-epoch configuration. Set
`INKLING_SFT_CONFIG=configs/train/sft_modal_hpo.yaml` for the separate six-dimension
categorical TPE search, using the same config for deployment and controller.
Both profiles have configurable DataLoaders and optional MLflow curves, performance
metrics, resolved configuration, and retained/removed artifact references.

`src/ml_flow_erver.py` defines a standalone CPU-only Modal service with proxy
authentication, one container and one MLflow worker. SQLite metadata and proxied
artifacts live on the dedicated `mlflow-data` Volume. Deploy when ready:

```sh
uv run --locked --isolated --python 3.12 --group modal \
  python -m modal deploy src/ml_flow_erver.py
```

Use the actual HTTPS URL printed by deployment as `MLFLOW_TRACKING_URI`.
Create a Modal proxy token separately and supply `Modal-Key: <token-id>` and
`Modal-Secret: <token-secret>` headers on requests. Modal also accepts
`Authorization: Bearer <token-id>.<token-secret>`; MLflow clients can set
`MLFLOW_TRACKING_TOKEN` to that combined value and `MLFLOW_EXPERIMENT_NAME` to
their experiment, after verifying the connection. Leave MLflow username/password
variables unset when using bearer authentication. Keep credentials in environment
variables or Modal Secrets, never source control. See
[Modal authentication](https://modal.com/docs/guide/webhook-proxy-auth) and
[MLflow client authentication](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).

The browser dashboard also requires these authentication headers; opening the bare
URL does not authenticate it. Browser authentication tooling is deferred. The
SFT client logs metrics, configuration and checkpoint paths while keeping large
checkpoints on its training Volume. Tracking is disabled until configured.

Before GPU training with tracking enabled, smoke-test the deployed endpoint: confirm unauthenticated
requests are rejected, then use an authenticated MLflow client to create a fresh
connection-test run, log a parameter and metric, upload and retrieve a small
artifact, and read them back by run ID after the server container shuts down and
restarts. Verify concurrent clients before parallel trials. This skeleton has not
been deployed or live-tested. SQLite on a Modal Volume is a pilot choice, not a
validated production database; managed PostgreSQL and backups are deferred.
SFT HPO and explicit Hub export are implemented in the workflow linked above;
large checkpoints are not uploaded to MLflow.
