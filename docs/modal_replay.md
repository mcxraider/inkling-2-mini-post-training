# Offline replay on Modal

This workflow prepares public-source inputs on CPU and generates replay with two
independent Inkling replicas on two H100s. It uses continuously replenished offline
vLLM inference, with no HTTP server. Each replica uses TP=1 and DSpark with three
speculative tokens. All model, engine, sampling, parser, worker-count and timeout
settings live in **`configs/serve/vllm_replay.yaml`**; edit that file before preparing
an experiment. A custom file can be selected with `INKLING_VLLM_CONFIG=/absolute/path.yaml`.
The selected file is copied into both Modal images.

## Data and prerequisites

The new training release is `v3`; existing `v2` files are untouched. Training
exports contain 3,960 inputs, including 1,300 Wikipedia inputs retained for the
translation workflow. Generation uses the remaining 2,660 inputs:

| Source | Training | Held out |
|---|---:|---:|
| Tulu general | 700 | 180 |
| Tulu instruction-following | 250 | 90 |
| NuminaMath | 475 | 135 |
| xLAM | 375 | 75 |
| Hermes function calling | 300 | 60 |
| UltraChat | 300 | 60 |
| WildGuardMix | 195 | 39 |
| CoCoNot | 65 | 13 |
| Wikipedia | 1,300 | 0 |

Training exports are under `external/<source>/v3/`; the additional 652 held-out
inputs are under `heldout/<source>/v3/`. Held-out exports exclude training IDs,
source groups and normalized prompts. They are not used for generation or refill.
Training and held-out sampling use seeds 42 and 43 respectively. Instruction and
math strata use proportional largest-remainder allocations. All safety inputs
remain their original English wording: the Singlish safety rewrite has been removed
from the code, and no Kimi calls occur.

`configs/data/external_heldout_v3.yaml` is an overlay: it names its training base
and sets only the release, seed and per-source quotas. Source revisions, filters,
embedding and benchmark splits are inherited, so the two exports cannot drift.
Singlish suites are screened on `dev` and `test`; the regression benchmarks are
test-only, so their test splits are screened.

Before a cloud run:

1. Authenticate Modal in the intended workspace (`modal setup`).
2. Create a Modal Secret named `huggingface` containing `HF_TOKEN` for an account
   with access to the configured datasets, including xLAM and WildGuardMix.
3. Prepare the benchmark splits and `CHECKSUMS` required by
   `configs/data/external_v3.yaml`. Benchmark acquisition is separate from this
   implementation; missing references block preparation before any GPU request.
4. Upload those frozen benchmark files with the command below.

Modal SDK 1.6.3 is locked in the `modal` dependency group. The CPU image installs
the locked pipeline dependencies. The GPU image uses the immutable official
vLLM nightly digest recorded in the dedicated config. Its actual H100/Inkling/
DSpark compatibility still requires the runtime smoke checks; settings are never
silently reduced on failure.

## Commands

Run these from the repository root. `replay-check` performs only local validation:

```sh
make replay-check
make replay-upload-benchmarks ARGS="--benchmark-dir data/benchmarks"
make replay-prepare ARGS="--preparation-id base-v3-main"
make replay-generate ARGS="--preparation-id base-v3-main --run-id base-v3-main"
```

Or combine CPU preparation and GPU generation:

```sh
make replay-all ARGS="--preparation-id base-v3-main --run-id base-v3-main"
```

A spike selects one generation job from each replay source. The CPU pull and
held-out preparation still complete their full quotas:

```sh
make replay-all ARGS="--job-profile spike --preparation-id base-v3-spike --run-id base-v3-spike"
```

Use `--job-profile`, not `--profile`: Modal reserves `--profile` for selecting the
Modal account profile.

Resume by repeating `replay-generate` with the same preparation ID, run ID and
configuration. Download artifacts to a new local directory:

```sh
make replay-fetch ARGS="--run-id base-v3-main --output outputs/modal/base-v3-main"
```

Use `uv run --locked --isolated --python 3.12 --group modal python -m modal run
infra/modal/replay.py --help` to inspect the entrypoint. Existing HTTP replay
commands and their `v2` configuration remain available. The new
`gen_replay_v3.yaml` is an offline job-selection config; it does not duplicate
engine or sampling settings.

The downloader also accepts an alternate data root:

```sh
uv run --locked --isolated --python 3.12 --group external \
  python src/data/pull_external.py --config configs/data/external_v3.yaml \
  --data-root /path/to/data --check
```

## Checkpoints and model identity

HF revisions are resolved and pinned on CPU. Model files, tokenizer files, native
chat template, exports, jobs, implementation and resolved settings are
fingerprinted. A mismatch requires a fresh preparation/run ID. Full or merged
SFT checkpoints can use `model.source: volume`, a `model.volume_name`, and
`model.name_or_path: /checkpoints/<checkpoint-directory>`. The directory must be a
complete HF checkpoint with tokenizer and safetensors weights; LoRA merging is
separate. If it lacks DSpark support, explicitly set
`engine.speculative_config: null` before preparing that experiment.

Artifacts remain in `generated/<run_id>/inkling_base/`, with the actual model
identified in manifests. Each shard owns its SQLite writer. The database is local
to the worker, and consistent backups are published every ten completed requests
or 60 seconds, plus on orderly exit. Raw text, token IDs, parsed responses and
request hashes and per-request seeds are stored in that database. Resume
reconstructs conversation state from cached stages. A crash can repeat work since
the last durable backup.

Each attempt has an ID. Every worker loads its engine, runs its smoke probes and
writes `ready.json`, then waits. Only when every worker is ready does the parent
write `shards/start.json` for that attempt, so neither GPU starts the full workload
while the other could still fail initialisation.

Eight active sequences are no longer the client limit: each engine admits up to
256 requests, schedules up to 16,384 tokens per step, and replenishes completed
requests continuously. Conversations and fixture-tool continuations remain
sequential within a job. Capacity limits are ceilings, not a memory-fit promise.

Every request reserves 2,048 completion tokens within an 8,192-token context.
Overlong prompts and length-limited completions are rejected explicitly. Tool
results are replayed only for matching generated calls; no live tools execute.
Output streaming and logprobs are disabled. Per-request seeds are stable, but do
not guarantee bit-identical results across runtime versions or scheduling changes.

A complete run accounts for every job as successful or rejected. There is no
automatic refill. Rejections carry a kind: `context_limit`, `truncated`,
`parse_error`, `tool_mismatch` or `other`. `report.json` contains per-source and
per-worker outcomes, `by_kind` and `per_source_by_kind` counts, usage, rejection
reasons, speculative-decoding counters (drafts, draft and accepted tokens,
acceptance rate) where the runtime exposes them, and throughput over the summed
duration of all attempts, plus the last attempt's duration. Parser and startup
errors appear in shard logs. Missing outcomes prevent publication. A GPU failure
stops both replicas and retains durable progress for resume.

Publication writes `rejected.jsonl` and `report.json` first and `candidates.jsonl`
last. `candidates.jsonl` seals the run: a sealed run is reported, never regenerated
or re-merged, and `replay-generate` on it allocates no GPU. Regenerate under a fresh
run ID.

Before the full run, use the spike report's `per_source_by_kind` to check the
truncation and context-limit rates per source. `sampling.max_tokens: 2048` and
`engine.max_model_len: 8192` stay as configured until that check. Temperature 0.8
is deliberate and differs from v2's greedy decoding.

Named volumes default to `inkling-replay-artifacts`, `inkling-replay-models`, and
`inkling-replay-vllm-cache`. Override with `INKLING_ARTIFACT_VOLUME`,
`INKLING_MODEL_VOLUME`, and `INKLING_CACHE_VOLUME`; override the HF secret name
with `INKLING_HF_SECRET`. Select these before creating a preparation.

A Modal Dict lease prevents simultaneous export writers or duplicate generation
writers. The holder refreshes its heartbeat every 60 seconds. A lease without a
heartbeat for 10 minutes (crashed or pre-empted container) is taken over
automatically by the next run, and a holder that finds its lease taken over stops
its workers and fails. Keys are `preparation-exports-v3` and `generation:<run_id>`.
To clear a lease by hand, first confirm in the Modal dashboard that no run is
active:

```sh
make replay-release-lease ARGS="--lease-key generation:base-v3-main --force"
```

GPU container CPU and memory come from `execution.cpu` and `execution.memory_mib`.
The Modal container start limit comes from
`runtime.container_startup_timeout_seconds`, separate from the per-worker engine
`runtime.startup_timeout_seconds`.

Regression scoring, benchmark downloads, LoRA merging and automatic refill are
not part of this workflow. The SFT mix `configs/data/mix_v3.yaml` therefore has no
`safety/harmful_singlish` quota.
