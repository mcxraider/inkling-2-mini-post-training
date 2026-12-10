# Data generation from an empty workspace to the SFT split

This is the end-to-end map for the current `inkling2-mini-sft-v1` data release. It explains the inputs, prompt design, generation, combination, deduplication, cleanup, and final train/test split. Paths are relative to the repository root. The recorded release lineage below comes from the saved generation reports and dataset manifests, inspected on 5 December 2026.

The current release follows this path:

```text
Style guide + coverage plan + vocabulary + prompt pools
                         |
                seeded generation jobs
                         |
          author model creates the user's input
                         |
          Kimi distills the assistant response
                         |
       generator gates + schema validation + checkpoints
                         |
     kimi-main-v1: 13,006      kimi-pilot-01: 2,175
                  \             /
              combined: 17 shards, 15,181 records
                         |
             standalone exact -> fuzzy dedup
                    15,181 retained
                         |
       remove generation instructions + sanitize reasoning
                         |
           pinned Inkling native-template validation
                         |
         answer-length stratification + grouped split
                    /                  \
          SFT/train: 14,421       SFT/test: 760
```

There is also a separate `build-mix` workflow with quality judging, benchmark contamination screening, quotas, and refill. It is described below because it is part of the repository's design, but it is not an evidenced ancestor of the current `data/SFT/` release. Deduplication and SFT formatting alone do not establish those quality and contamination guarantees.

## 1. Starting from nothing

Required local files are `pyproject.toml`, `uv.lock`, `Makefile`, the Python source tree, configs, and prompts. Use `uv` with the committed lockfile; the pipeline dependencies require Python 3.12. Commands run from the repository root.

```sh
make init-data
```

This creates the initial data and benchmark directory skeleton. It does not acquire benchmarks, download external sources, generate examples, or create a finished SFT dataset. Later stages create their own output directories.

Copy `.env.example` to ignored `.env` and configure the providers before live generation. The relevant generation variables are:

| Variable | Purpose |
| --- | --- |
| `AI_PLATFORM_BASE_URL`, `AI_PLATFORM_API_KEY` | Shared generation gateway URL and credential |
| `KIMI_BASE_URL`, `KIMI_API_KEY` | Supported alternative gateway settings |
| `AUTHOR_MODEL` | Model that writes input text |
| `KIMI_MODEL` or `AI_PLATFORM_MODEL` | Distillation model that writes the training response |
| `HF_TOKEN` | Access to gated assets when the selected workflow needs them |

Model IDs are environment configuration, not committed generation YAML. The saved pilot and main manifests identify the historical author as `bedrock.gpt-6.1-terra` and distiller as `kimi-k3`; those identities describe these runs, not hardcoded defaults for future runs. Do not include credentials in documentation or artifacts.

## 2. Defining what to generate

| File | Responsibility |
| --- | --- |
| `configs/data/gen_sft.yaml` | Provider, seed, output root, prompt and coverage paths, concurrency, rate limits, token limits, optional approved inputs |
| `configs/data/sft_coverage.yaml` | Task/subtype weights, domains and scenarios, register and length distributions, linguistic feature targets, neighbouring-language scenarios |
| `configs/data/vocabulary.yaml` | Vocabulary inventory and usage constraints |
| `prompts/style_guide.md` | Singlish linguistic and style expectations |
| `src/singlish/data/grid.py` | Deterministic job planning and compatible feature/scenario assignments |
| `src/singlish/data/prompt_builder.py` | Pool loading, metadata validation, seeded template selection, prompt rendering |
| `scripts/render_prompt_samples.py` | Review renders and template pairing grids in `reports/prompt_samples.md` |

The plan covers Singlish rewriting, Singlish-to-English translation, comprehension, contextual replies, paragraph tasks, and dual-register output. Formal English and neighbouring languages provide retention examples. The neighbouring set includes Manglish, Malay, Mandarin, Tamil, and Indonesian.

Each synthetic Singlish job has one primary requested feature, drawn from nine parent feature groups, plus compatible contextual settings. Optional tone and contextual speaker relationships diversify the jobs. Requested features describe intent; observed realization is a separate measurement. A requested feature in metadata does not prove it appeared correctly in the text.

The pilot and main are independent plans. Pilot plans 2,217 candidates; main plans 13,300. Main does not subtract or resume pilot jobs. Together they plan 15,517 distillation calls and 15,226 author calls before retries. The smaller 24-job spike is for provider/prompt testing and should be excluded from training exports.

## 3. Turning plans into training candidates

The entry point is `scripts/02_generate_sft.py`, backed by `src/singlish/data/generate.py`. Provider calls live in `src/singlish/data/kimi.py`; record contracts live in `src/singlish/data/schema.py`.

### Prompt files and the two model roles

Task pools live at `prompts/distill/<mix>/<task>/<subtype>.yaml`. Each declares `kind`, `input`, `feature_in`, and whether its output is Singlish. Pools contain five system and five user variants. Shared behavior lives in `prompts/distill/_shared_system.jinja`; generation answer formatting lives in `prompts/distill/_answer_format.jinja` and `src/singlish/data/answer_format.py`.

1. The **author**, using enforced low reasoning effort, writes the text that becomes the user's input. Singlish authors use `prompts/distill/_author/singlish_system.txt`; other inputs use the corresponding `_author/*.yaml` pool. Input gates check such properties as commentary, script, length, requested features, and repeated input text. Failed author gates retry with a new template, up to three attempts.
2. The **distiller**, using enforced medium reasoning effort, answers the constructed user request. Template selection is seeded by run seed and job ID. Kimi's response and `reasoning_content` become the assistant training target.

`dual_register/side_by_side` uses a single distillation call. Jobs supplied with an approved `source_text` skip the author call. Author output is audit metadata in `source_generation`; author reasoning is discarded. Training uses the distillation response.

The distiller is instructed to produce a JSON answer wrapper. The parser extracts the answer string for the saved assistant content. The saved user turn includes a common output-format instruction so its request matches the reasoning trace. Final SFT preparation removes that generation-specific instruction and sanitizes corresponding reasoning sentences.

Generator response checks reject missing side-by-side sections, replies that only ask a question back, and missing required lexical output features. Structurally valid candidates still need any downstream quality and contamination policy selected for a release.

### Commands and execution state

```sh
make generate ARGS=--check
make generate ARGS="--spike --run-id example-spike-v1"
make generate ARGS="--run-id example-pilot-v1"
make generate ARGS="--profile main --run-id example-main-v1"
```

These are examples for fresh runs. Live commands make paid provider calls. Current config uses seed 42, nine workers, a shared author/distiller budget of 60 requests per minute, and shards of at most 1,000 records. A 429 pauses both roles through the shared limiter.

Each run writes under `data/generated/<run_id>/kimi/`:

| Artifact | Purpose |
| --- | --- |
| `manifest.json` | Model/prompt/plan identities and resolved job plan |
| `checkpoint.sqlite3` | Durable job/call state for matching-input resumes |
| `candidates/part-NNNNN.jsonl` | Exported valid candidates with messages and audit metadata |
| `candidates/index.json` | Ordered shard inventory, counts, SHA-256 checksums |
| `report.json` | Planned/exported/rejected counts, reasons, feature coverage, model usage and call accounting |
| `progress.json` | Progress snapshot during execution |

Repeat the same run ID only to resume identical inputs. Changed prompts, source content, or generation behavior require a new run ID. Indexed shard readers verify checksums. A candidate index alone does not certify the run has finished; also inspect completion counts and the report.

### Recorded generation results

| Run | Planned | Exported | Rejected | Shards |
| --- | ---: | ---: | ---: | ---: |
| `kimi-main-v1` | 13,300 | 13,006 | 294 | 14 |
| `kimi-pilot-01` | 2,217 | 2,175 | 42 | 3 |
| Total | 15,517 | 15,181 | 336 | 17 |

The exported pool contains 11,342 Singlish, 1,748 formal-English, and 2,091 neighbouring-language examples, according to the generation reports. These are candidate counts, not the 11,950-record quota target of `build-mix`.

### Human validation of Kimi training data

Jerry manually approved, corrected, and validated 100 Kimi-generated training examples. This is a completed human review step, reported by Jerry on 5 December 2026, in addition to the generator's automated gates. It establishes human validation of those 100 examples; it does not imply that every generated candidate was manually reviewed.

The reviewed example IDs, correction artifact, and the point at which corrections entered the released training files have not yet been identified here. The saved release counts and checksum lineage above describe the existing artifacts; this account does not assume those files were rewritten by the review.

## 4. Combining the selected runs

Entry point: `scripts/export_generated.py`. Implementation: `src/singlish/data/export_generated.py`.

```sh
make export-generated ARGS="--output data/generated/combined-new-v1 --exclude example-spike-v1"
```

The command discovers immediate run folders with `kimi/candidates/index.json`. Review all discovered runs and exclude every unwanted run, including spikes; it does not select only the two historical runs automatically. Legacy single-file and replay-only runs are not included by this discovery rule.

Runs are sorted by folder name, then read in indexed shard order. Shards are copied byte-for-byte and renamed consecutively. The modern exporter verifies source and copied checksums, writes a provenance index, and publishes to a fresh destination only. It performs no quality judging, benchmark screening, or deduplication.

For the saved release, `data/generated/combined/` has 17 shards: parts 00000–00013 match main, followed by pilot in parts 00014–00016. Its dedup manifest records `index_sha256: null`; no combined `index.json` is present in this workspace. Therefore the recorded artifact does not establish that the modern indexed export command was used historically. The per-shard hashes in the dedup manifest can still be compared with the original run indexes to verify the handoff.

## 5. Exact and fuzzy deduplication

Config: `configs/data/dedup.yaml`. Implementation: `src/singlish/data/dedup_cli.py`, `dedup.py`, and `datatrove_dedup.py`.

```sh
make dedup-all ARGS=--check
make dedup-all
```

The committed config reads `data/generated/combined/`, expects 17 immediate shards, and writes `data/processed/post-dedup/`. Those release paths already exist: preserve them. For a new run, set a fresh input/output and ensure `expected_shards` matches the new source inventory.

The standalone workflow validates shards, merges them in filename/row order into `pre-dedup-candidates.jsonl`, runs exact matching, then fuzzy matching. It uses pinned DataTrove 0.10.1 with no judge, embedding API, benchmark dependency, or model download.

Exact removal is checked against canonical conversation/tool content; string equality guards against hash collisions. Fuzzy retrieval uses five-word shingles, 14 bands of eight hashes, 64-bit hashes, and seed 42. Retrieved pairs require actual shingle Jaccard similarity at least 0.91 plus compatible system instructions, message/tool structure and fixtures before automatic removal. Protected contrast variants remain. Fuzzy scores exclude system text and reasoning and strip the common output-format block. LSH retrieval is approximate and can miss qualifying duplicates.

Outputs include:

- `post-dedup-candidates.jsonl`: canonical retained records.
- `survivors.jsonl`: byte-identical compatibility copy.
- `pre-dedup-candidates.jsonl`: merged input.
- `decisions.jsonl` and `groups.jsonl`: decisions and related-record links.
- `intermediate/`: signatures, candidate pairs, positions, and settings.
- `manifest.json`: input inventory, implementation identities, counts, and output checksums.

The saved run records 15,181 input records, 15,181 retained, and zero removals. Its decisions and groups files are empty. Zero removals is the recorded algorithm result, not a guarantee that all possible semantic duplicates were absent.

## 6. Converting retained candidates to native Inkling SFT

Config: `configs/data/prepare_sft.yaml`. Entry point: `scripts/prepare_sft.py`. Implementation: `src/singlish/data/prepare_sft.py`.

```sh
make prepare-sft
```

There is no `--check` mode for this entry point. It performs conversion, loads the pinned tokenizer, and writes a new release. The existing configured destinations are protected against overwrite. For a new version, copy the config and change `input`, `processed_dir`, `train_output`, and `test_output`, then pass the new config through `ARGS="--config ..."`.

Preparation first verifies the completed dedup manifest and the checksums of its input and groups. For each record it:

1. Validates the candidate schema and requires a single user/assistant pair after removing an initial system message.
2. Requires and removes the exact trailing generation output-format instruction.
3. Unwraps any remaining valid one-key JSON answer wrapper; malformed apparent wrappers block conversion.
4. Removes reasoning sentences matching JSON/answer-wrapper formatting rules, while preserving the remaining task reasoning.
5. Writes only `messages`, with assistant `content` and nonempty sanitized `reasoning_content`. IDs, provenance, generation prompts, and audit metadata remain outside the training export.
6. Renders the pair with the native tokenizer template and verifies thinking/answer blocks, preserved message text, termination markers, and the native low-effort header.

The tokenizer is `thinkingmachines/Inkling-2-Mini`, pinned to revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Final rendering uses low reasoning effort; this differs from the medium effort used by Kimi to generate the original response. Tokenizer assets may require a download if not cached.

Conversion errors block the release and produce a separate errors file. Empty reasoning produces a warning. Sequences over the configured 4,096-token reporting threshold are reported, not truncated or silently dropped.

For the saved release, 9,324 reasoning traces were modified, 19,746 sentences removed, and 333 records had empty reasoning after processing. No residual answer wrappers needed unwrapping. The maximum native sequence length was 3,329; none exceeded 4,096.

## 7. The final train and test split

The split uses seed 42 and the token length of the cleaned assistant **answer**, excluding reasoning and the user prompt. It builds three approximately equal population bins, then allocates `ceil(N × 0.05)` test examples proportionally across them using largest remainders. Related source, contrast, and duplicate-linked groups stay together; when groups exist, a constrained solver must satisfy the bin targets or preparation fails.

| Bin | Answer tokens | All | Train | Test |
| --- | --- | ---: | ---: | ---: |
| Short | ≤54 | 5,097 | 4,842 | 255 |
| Medium | 55–173 | 5,032 | 4,780 | 252 |
| Long | ≥174 | 5,052 | 4,799 | 253 |
| Total | | 15,181 | 14,421 | 760 |

The final trainer-facing files are:

```text
 data/SFT/train/inkling2-mini-sft-v1.jsonl
 data/SFT/test/inkling2-mini-sft-v1.jsonl
```

Each line is a messages-only JSON object containing one user turn and one assistant turn. The assistant can also contain `reasoning_content`.

Audit outputs live under `data/processed/inkling2-mini-sft-v1/`:

| File | Purpose |
| --- | --- |
| `cleaned.jsonl` | All converted messages before train/test separation |
| `assignments.jsonl` | Original ID, source row, split, length bin, token counts, and provenance |
| `reasoning_audit.jsonl` | Original/sanitized reasoning and exact removed sentences |
| `warnings.jsonl` | Records with warnings |
| `rendered_samples.jsonl` | Six native-template renders |
| `manifest.json` | Config, tokenizer/template identity, counts, sanitization statistics, and checksums |

Use `assignments.jsonl` to trace a messages-only output back to its candidate ID and source run. Within each split, examples preserve input order; filter assignments by split to align them with output rows.

This SFT `test` is the dataset's held-out split. A selected subset of its Singlish translation examples subsequently became the `sft_holdout_v1` benchmark supplement described below. The external benchmark test set has a separate origin.

### Benchmark review and the initial baseline report

Jerry reports that Opus 5.5 performed a round of checking on the external benchmark test data. This review concerns evaluation data, separately from Jerry's manual validation of the 100 Kimi training examples. The benchmark release paths are `data/benchmarks/external_eval_v2/{dev,test}/`; `data/benchmarks/external_eval/` retains the earlier version. These evaluation datasets should not be confused with `data/external/`, which holds external inputs for training/replay. The exact reviewed version and whether the review led to published corrections remain to be confirmed.

The external benchmark results were subsequently brought together with Singlish translation results from the SFT test split for the initial baseline presentation, identified by Jerry as the PDF report. The saved supplement manifest confirms **131 examples**, rather than the approximately 113 recalled: of 760 SFT test rows, 132 were eligible English-to-Singlish rewrites and one was excluded for normalized overlap with a training source. The supplement is frozen at `data/benchmarks/sft_holdout_v1/test/`.

The workflow and its required files are:

1. `make bench-sft-prepare` runs `scripts/prepare_sft_holdout.py` and `src/singlish/data/sft_holdout.py`, configured by `configs/eval/sft_holdout_v1.yaml`. It reads the SFT train/test files and preparation provenance, reconstructs the English sources, and screens normalized source overlap with training and frozen SEAT sources.
2. `configs/eval/multilingual_bench_sft_holdout_v1.yaml` configures inference and judging for that supplement through the `bench-*` commands. The recorded supplement run is `bench-sft-holdout-v1`.
3. `make bench-combine ARGS="--base-run bench-test-20261204-8192-v1 --supplement-run bench-sft-holdout-v1 --report-id bench-test-plus-sft-holdout-v1"` uses `src/singlish/eval/bench_combine.py` to combine the result artifacts offline.
4. The combined report artifacts live at `outputs/multilingual_bench/combined/bench-test-plus-sft-holdout-v1/`, including `report.md`, `comparison.csv`, `summary.json`, `per_sample.jsonl`, and `manifest.json`. The baseline PDF is `data/eval/singlish_project_baseline_20261205.pdf`.

“Combined” here means the external benchmark and SFT translation supplement are presented together with separate suite results. The combine workflow does not pool their scores or merge the frozen datasets into a new sampling population. The SFT test files remain unchanged.

## 8. Where external sources and replay fit

External ingestion and replay support the broader retention/safety mix. They are not required to create synthetic author inputs with the default `gen_sft.yaml`, whose `authentic_inputs` and `wikipedia_inputs` are null.

| Component | Files and workflow |
| --- | --- |
| External pull | `src/data/pull_external.py`; default `configs/data/external_v4.yaml`; `make pull-external` |
| External artifacts | `data/external/<source>/<release>/inputs.jsonl` and `manifest.json` |
| HTTP replay | `src/singlish/data/replay.py`, `prompts/generation/replay.jinja`, explicit `configs/data/gen_replay_v4.yaml` for new v4 inputs |
| Offline replay | `infra/modal/replay.py`, `src/singlish/data/replay_prepare.py`, `configs/serve/vllm_replay.yaml`; workflow in `docs/modal_replay.md` |
| Approved authentic inputs | `src/singlish/data/authentic.py`; optional generation config inputs |

Public sources cover Tulu mixture/instruction-following, NuminaMath, xLAM, Hermes function calling, UltraChat, Wikipedia, WildGuardMix, and CoCoNot. Original answers, constraints, and tool fixtures are verification metadata; regenerated assistant responses are the training targets. Tool replay uses fixtures and must not execute live tools.

Full ingestion requires the configured frozen benchmark references and `data/benchmarks/CHECKSUMS`, with relative paths, as well as approved access to gated sources. Authentic inputs additionally require approved rights/consent, redaction review, and provenance; their wording is preserved. Optional sources replace jobs within the generation plan rather than automatically increasing it.

Version boundaries matter: the Modal replay documentation describes its v3 offline workflow; the current new HTTP replay inputs use external v4 and `gen_replay_v4.yaml`. `make generate-replay` still defaults to the older `gen_replay.yaml`. Select a compatible explicit config rather than assuming all replay commands use v4.

The current SFT lineage contains the two Kimi runs above; it does not record replay/safety candidate runs being merged into these 15,181 records.

## 9. The separate quality-controlled build-mix workflow

`make build-mix` runs `scripts/03_build_mix.py` and `src/singlish/data/mix.py` with `configs/data/mix_v6.yaml`. It reads the two configured Kimi generation runs directly. Replay/safety runs must be added to `generation_runs` or supplied through `input_files` for the complete planned mix.

Its workflow includes schema and native rendering checks, task verification, quality judging, observed feature annotation, benchmark contamination screening, exact/fuzzy deduplication, coverage-aware quota selection, grouped train/validation splitting, and bounded automatic refill.

Supporting code includes `filters.py`, `verifiers.py`, `decontaminate.py`, `embeddings.py`, `similarity.py`, `refill.py`, and `tokenization.py`. It uses frozen checksummed benchmark references, a configured judge, and a pinned native tokenizer. The committed mix tokenizer fields are null and require real identities before a live build.

Current contamination screening uses OpenAI `text-embedding-3-small` at 1,536 dimensions and flags cosine similarity strictly greater than 0.90 for adjudication. This requires `OPENAI_API_KEY` and sends benchmark/candidate text to the embeddings endpoint. Semantic embeddings are used for benchmark contamination, not duplicate removal. Exact and fuzzy deduplication handle duplicates.

```sh
make build-mix ARGS=--check
make build-mix ARGS="--run-id example-dataset-v6"
```

A real build can call judges, embeddings, and refill generation. A complete main selection targets 11,950 records and a 5% grouped validation split. Exact quota shortfalls block complete publication. Its output is `data/processed/sft_v6/{train.jsonl,val.jsonl,manifest.json}`, with audits in `data/filtered/<run_id>/`. These outputs are distinct from the messages-only `data/SFT/{train,test}` route. The committed `prepare_sft` input points to standalone post-dedup output, not this mix output.

## 10. Training handoff and reproducibility

`configs/train/sft_v1.yaml` currently points to `data/processed/sft_v2`, not the new `data/SFT/` files, and has null base-model identities. `scripts/04_train_sft.py` invokes the generic scaffold stage runner. A successful `make train-sft ARGS=--check` does not establish that a real trainer consumes these files. Actual integration must explicitly select the train/test files, pinned base model, native rendering, and assistant-only loss masking while retaining task reasoning.

For a fresh generation-to-SFT run, the dependency order is:

1. Set up locked dependencies, provider settings, coverage, and prompt pools.
2. Validate/render prompts; optionally run an excluded spike.
3. Generate fresh pilot/main runs and confirm their completion reports.
4. Export only intended runs to a fresh combined directory.
5. Deduplicate into a fresh release with the correct shard count.
6. Prepare SFT with a versioned config and fresh audit/train/test destinations.
7. Verify manifest checksums, counts, warnings, native renders, and provenance assignments before handing files to a trainer.

Keep previous releases immutable. Preserve configs, pinned revisions, source indexes, generation checkpoints/reports, dedup intermediates, tokenizer identity, and manifests. Matching-input retries may reuse supported completed stages; content changes require fresh versions. Never rerun existing release paths simply to document them.

`data/` is ignored except selected candidate shards and force-added historical releases. This document is saved locally under `data/`; it is also ignored by the existing rules unless explicitly added later. No generation, provider calls, source downloads, or training are needed to read the saved lineage.
