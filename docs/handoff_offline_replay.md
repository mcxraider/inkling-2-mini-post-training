# Handoff: offline Inkling replay on Modal (post-review fixes)

Status as of 2026-12-03. Everything below is **uncommitted** in the working tree on `main`.
The tree also contains unrelated, uncommitted Kimi distillation prompt work
(`prompts/distill/**`, `src/singlish/data/{prompt_builder,generate,kimi,grid}.py`, …).
Do not mix the two when committing.

Read first: `AGENTS.md` (repo rules, identical to `CLAUDE.md`), `docs/modal_replay.md`
(operator guide for this workflow), `configs/serve/vllm_replay.yaml`.

## What this workflow is

CPU preparation on Modal pulls pinned public datasets into a v3 training export
(3,960 inputs) and a separate held-out export (652 inputs). It then builds 2,660
generation jobs; Wikipedia's 1,300 inputs are exported but not generated. GPU
generation runs two independent vLLM engines (TP=1, DSpark with 3 speculative tokens)
on one 2×H100 container. They use offline continuous batching, with no HTTP server.
Outputs go to `generated/<run_id>/inkling_base/` on the artifact Volume.

## File map

| File | Role |
|---|---|
| `configs/serve/vllm_replay.yaml` | Single source for model, engine, sampling, parsers, runtime, image digest, container CPU/memory. |
| `configs/data/external_v3.yaml` | v3 training export (sources, revisions, quotas, benchmark splits). |
| `configs/data/external_heldout_v3.yaml` | **Overlay**: `base`, `release`, `seed: 43`, `quotas` only. Expanded by `load_heldout_config`. |
| `configs/data/gen_replay_v3.yaml` | Offline job selection (`backend: offline`); no engine/sampling values. |
| `configs/data/mix_v3.yaml` | SFT mix = `mix_v1` minus `safety/harmful_singlish` (11,950 records). `make build-mix` uses it. |
| `src/singlish/data/replay_prepare.py` | Config validation (`load_config`), data-config loaders, CPU `prepare`, `verify_preparation`, fingerprints. |
| `src/singlish/data/replay.py` | Shared job selection (`build_replay_jobs`), conversation/tool replay (`replay_steps`), v2 HTTP path (`run_replay`), error types `Truncated`, `ToolMismatch`. |
| `src/singlish/serve/offline_replay.py` | Worker: SQLite `Checkpoint`, `VLLMBackend` adapter, `run_scheduler`, `smoke`, start barrier, `merge`. |
| `src/singlish/serve/replay_run.py` | Orchestration (Modal-free, tested): `Lease`, `init_run`, `supervise`, `run_status`, `write_benchmarks`, `fetch`. |
| `infra/modal/replay.py` | Thin Modal wiring: images, volumes, functions, `main` stages. |
| `tests/test_offline_replay.py`, `tests/test_replay_generation.py` | Coverage for all of the above. |

## Decisions already made (do not re-litigate)

- **Safety rewrite removed entirely.** No Kimi in this workflow. All WildGuardMix and
  CoCoNot inputs stay original English. A `safety_rewrites` config key is now an error.
- **v2 HTTP replay refuses v2 `singlish_input` rows.** `build_replay_jobs` raises before
  any request. English-only refill (`required_strata`) from v2 still works. In practice a
  v2 *main* replay can no longer run, which is intended.
- **Mix:** the 50 `harmful_singlish` records are dropped, not reallocated. `mix_v1.yaml`
  is left unchanged for its existing releases.
- **Regression benchmarks are test-only.** Do not add `regression/*/dev` to the
  screening. The `data/benchmarks/**/{dev,test}` folders are empty scaffolding from
  `make init-data`, not evidence that dev splits exist.
- **Sampling:** temperature 0.8 is deliberate (v2 used greedy).
  `max_tokens: 2048` / `max_model_len: 8192` stay until the spike run's per-source
  truncation and context-limit rates are reviewed.
- **Lease:** heartbeat every 60s and takeover after 10 min without one. A holder that
  loses its lease fails. There is a manual `release-lease --force` stage.
- **Nothing v3 has run on Modal yet,** so v3 configs were edited in place. Once a v3
  preparation exists, any change to sources, quotas, splits or filters needs a new
  release (v4) and a fresh preparation ID.

## Behaviour to preserve

- **Start barrier:** each worker writes `shards/<n>/ready.json` with its attempt ID
  after its smoke probes pass, then waits. The parent writes `shards/start.json` only
  when every shard is ready.
- **Seal:** `merge` writes `rejected.jsonl`, then `report.json`, then
  `candidates.jsonl` **last**. `candidates.jsonl` seals the run (the SFT mix reads it):
  - A sealed run refuses re-merge.
  - Preflight reports a sealed run without allocating GPUs.
  - An unsealed run may be re-merged, overwriting the draft `rejected.jsonl` and
    `report.json`.
- **Rejection kinds:** `context_limit`, `truncated`, `parse_error`, `tool_mismatch`,
  `other`. They come from exception types (`ContextLimit`, `Truncated`, `ToolMismatch`),
  never from message text.
- **Attempts:** each run attempt and each shard's timing and spec-decode counters are
  appended to `attempts.json`, `timing.json` and `spec_decode.json`. Throughput uses the
  summed seconds across attempts.
- **Entry-point flag:** the job profile is `--job-profile main|pilot|spike`. Never use
  `--profile`: Modal reserves it for the account profile, and the clash was a real bug.
- **Single config source:** don't duplicate engine or sampling values in Python, shell
  or other YAML. Any config edit changes the fingerprint and needs fresh
  preparation/run IDs.

## Verified locally

```sh
make test                                   # 199 passed
make replay-check                           # 3960 / 652 / 2660, H100:2
make generate-replay ARGS=--check
make build-mix ARGS=--check                 # mix_v3, 11950 targets
uv run --locked --isolated --python 3.12 --group modal python -m modal run infra/modal/replay.py --help
```

`make test` ran before the final `--job-profile` rename. Afterwards the focused replay
tests passed (47), but the full suite was not re-run. Re-run `make test` first.

## Not verified (needs Modal, HF access, GPUs — only run within the user's requested scope)

- **vLLM interfaces.** vLLM isn't installed locally. Unverified calls in `VLLMBackend`:
  `ParserManager.get_parser`, `parser.parse`, `ChatCompletionRequest` import path,
  `engine.get_metrics()` and the metric names `vllm:spec_decode_num_*`,
  `engine.engine_core.shutdown()`, and `disable_log_stats` as an `EngineArgs` field.
- **Image compatibility.** Whether the pinned vLLM digest supports Inkling 2 Mini, the
  `inkling` parsers and `speculative_config.method: dspark` with
  `draft_sample_method: probabilistic`.
- **Modal SDK details.** Modal 1.6.3 `Dict.put(..., skip_if_exists=True)` returning a bool.
- **Prerequisites.** `data/benchmarks/CHECKSUMS` and benchmark files do not exist yet;
  preparation fails closed until they are supplied and uploaded
  (`make replay-upload-benchmarks`). The `huggingface` Modal secret needs xLAM and
  WildGuardMix access.

## Suggested next steps

1. Re-run `make test`, then commit the replay work separately from the distillation
   prompt work (only if the user asks; commit on a branch).
2. Have the user supply the benchmarks and `CHECKSUMS`, then run the spike:
   `make replay-all ARGS="--job-profile spike --preparation-id base-v3-spike --run-id base-v3-spike"`.
3. From the spike's `report.json`, check `per_source_by_kind` (truncation and context
   limits), `spec_decode`, parser behaviour on tool and reasoning examples, and that both
   shards passed the barrier. Then interrupt and resume once to confirm persistence.
   Any settings change goes into `vllm_replay.yaml` with fresh IDs, never automatic
   fallbacks.

## Known gaps (out of scope so far)

- `mix.attempted_source_ids` (`src/singlish/data/mix.py:115`) reads `manifest["jobs"]`,
  which offline run manifests lack. Fix this before enabling refill for offline runs.
  Automatic refill, regression scoring, benchmark acquisition and LoRA merging are all
  deferred.
- Lease takeover has a documented residual race (`modal.Dict` has no compare-and-swap).
  It is mitigated by a confirmation re-read and heartbeat ownership checks.
- RabakBench has no local folder at all; its test split must be supplied like the others.
