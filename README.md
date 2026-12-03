# Singlish Inkling

A post-training scaffold for improving Singlish generation and comprehension. The planned workflow compares a base model, supervised fine-tuning (SFT), and direct preference optimization (DPO) on held-out benchmarks.

## Codebase Structure

```text
./
├── README.md                  # Overview, reproduction steps, and results
├── pyproject.toml + uv.lock   # Project metadata and dependencies locked with uv
├── Makefile                   # make generate / train-sft / eval-fast ...
├── .env.example               # Kimi, GPT-6.2, W&B, and HF settings. Never commit .env.
│
├── configs/                   # One YAML file per experiment
│   ├── data/   gen_sft.yaml, gen_replay.yaml, gen_replay_v3.yaml, mix_v3.yaml
│   ├── train/  sft_pilot.yaml, sft_v1.yaml, dpo_v1.yaml
│   ├── eval/   fast.yaml, full.yaml
│   └── serve/  sglang.yaml
│
├── prompts/                   # Versioned prompt templates
│   ├── distill/     5 system + 5 user templates per subtype (<mix>/<task>/<subtype>.yaml)
│   ├── generation/  en2sg.jinja, sg2en.jinja, comprehension.jinja, replay.jinja
│   ├── judge/       rubric_gen.jinja, pairwise_dpo.jinja
│   └── style_guide.md         # What counts as good Singlish
│
├── data/                      # Gitignored. Create the directory tree with make init-data.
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
│   ├── preference/dpo_v1/     # SFT samples, 50 human labels, GPT-6.2 labels, judge agreement, and pairs
│   └── benchmarks/            # dev and test splits, plus CHECKSUMS
│       ├── singlish/          # sg_gen, sg_comp, minimal_pairs, mcq, register_leakage
│       └── regression/        # ifeval, gsm8k (test), math_500, bfcl (subset), flores_200 (devtest), xstest, rabakbench
│
├── src/singlish/              # Importable library code
│   ├── data/      schema.py, grid.py, generate.py, filters.py, dedup.py,
│   │              mix.py, decontaminate.py
│   ├── train/     sft.py, dpo.py, merge.py
│   ├── eval/      tasks.py, metrics.py, judge.py, harness.py, report.py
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
│   └── eval.py
│
├── tests/                     # Fast regression checks
│   ├── test_chat_template.py
│   ├── test_loss_mask.py
│   ├── test_schema.py
│   └── test_decontam.py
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

The generation and dataset assembly commands execute the SFT data pipeline. Training, evaluation, labeling, and deployment remain scaffold integration points. `--check` validates configuration without inference; it does not certify missing source data, native model templates, benchmark references, or provider connectivity. Copy `.env.example` to `.env` when connecting providers. Set `OPENAI_JUDGE_MODEL` to the actual GPT-6.2 Sol ID available to your account, `INKLING_BASE_MODEL` to the base model, and `INKLING_BASE_REVISION` to its pinned tokenizer revision.

The `pipeline` dependency group includes the external-source tools, chrF, symbolic maths, grouped quota selection, and native chat-template validation. Use `uv run --locked --isolated --python 3.12 --group pipeline` for direct pipeline commands; `make test`, `make generate-replay`, and `make build-mix` select this group automatically.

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

A completed source has `inputs.jsonl` and `manifest.json` under `data/external/<source>/<release>/`. The current configuration exports `v2`; prior `v1` exports remain untouched. The manifest records the pinned source, filters, counts, and checksums. The script leaves completed sources in place and reuses matching artifacts on retry. To publish a changed export, copy the config, increment its `release`, and pass the copy using `ARGS="--config path/to/config.yaml"`.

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

Configure `generation_runs` in `configs/data/mix_v3.yaml` with run directories,
or use `input_files` for versioned candidate JSONL. The default output is a new
`data/processed/sft_v3` release. `mix_v3` matches `mix_v1` without the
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

The `mix_v3` main release contains 11,950 records with a 5% grouped validation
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
