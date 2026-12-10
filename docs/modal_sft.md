# Modal SFT and local Optuna

The laptop owns one Optuna TPE sampler, its SQLite study database, and a single
scheduling loop. Each submitted trial runs in its own container with exactly one
H100. `SFT_MAX_CONTAINERS` controls both the deployment cap and the controller's
in-flight limit: start at 1 and increase to 4 after profiling. This is independent
trial parallelism; there is no distributed gradient synchronization.

## Files and defaults

- `src/[1]-sft/train.py`: local CLI, uploads, Optuna ask/tell, recovery, MLflow run
  ownership, and explicit Hub publication commands.
- `src/[1]-sft/modal_app.py`: CPU/GPU resources, images, Volumes, optional Secrets,
  and remote entry points. GPU functions use single-use containers.
- `src/[1]-sft/sft.py`: preparation, assistant-only labels, training, metrics,
  retention, and adapter/merged export helpers. GPU imports stay inside functions.
- `src/[1]-sft/tracking.py`: resolved parameter logging, timestamped metric replay,
  delivery progress, summary metrics, artifact locations, and Hub references.
- `configs/train/sft_modal.yaml`: the default single full three-epoch run.
- `configs/train/sft_modal_hpo.yaml`: budgeted TPE over all six categorical search
  dimensions. Both YAMLs share the Python implementation and prepared datasets.
- `src/[1]-sft/requirements-gpu.txt`: Linux Python 3.12 GPU pins, including
  checksummed CUDA 12.8 PyTorch wheels. Laptop commands use the locked
  `sft-control` dependency group and do not install Unsloth or PyTorch.

| Setting | Default single run | HPO |
| --- | --- | --- |
| Study | `inkling-sft-single-v2` | `inkling-sft-hpo-v3` |
| Learning rate | 1e-4 | 1e-5, 5e-5, 1e-4, 2e-4 |
| Rank | 16 | 8, 16, 32, 64 |
| Alpha | 32 | r, 2r |
| Modules | Attention + MLP | Attention; attention + MLP |
| Effective batch | 32 | 16, 32 |
| Epochs | 3 | 1, 2, 3 |
| Trial budget | Exactly 1 | 16 by default; configurable |

The single run uses the complete training split with no step limit. Its singleton
categorical lists use the same ask/tell loop as HPO, but `--trials` cannot increase
its budget. The separate `pilot` command remains a short hardware smoke test.
The HPO search contains 384 combinations; its budget is not an exhaustive grid.
TPE may repeat configurations. Both profiles use seed 42, dropout 0.05, eight TPE
startup trials, and `constant_liar=True`. These settings are not hardware validated.

Changing search/training/loader settings or code requires a fresh study name.
Studies created before this enhancement cannot resume against the new identity.

## DataLoaders

Trainer builds the loaders inside each GPU container. Defaults are two CPU
workers, pinned memory, persistent workers, and prefetch factor two. Set
`loader.num_workers: 0` for debugging; persistence is disabled and prefetch is
omitted automatically. Collation is a module-level CPU callable that supports
worker serialization, right padding, and `-100` padding labels. Prepared IDs and
assistant masks are never replaced or truncated.

Training uses seed-controlled shuffling, evaluation uses sequential ordering,
and neither drops incomplete final batches. Train/evaluation microbatches remain
one. With one GPU per trial, accumulation equals the selected effective batch
size. Four containers still represent four independent trials, not a larger batch.
The final accumulation group can contain fewer examples than the nominal batch.

The published v3 train file contains 14,621 rows and its test file contains 1,860.
**The user selected the SFT test file for tuning.** It contains benchmark test
examples, so evaluation losses and benchmark results on these examples are tuning
results, not independent held-out scores. Every run records this distinction.

Preparation preserves the release's low-effort native template, reasoning,
assistant-only masks, and complete sequences. It refuses truncation and verifies
source checksums. The 4,096-token limit covers the current maximum of 3,329.
Unsloth model vocabulary, special tokens, and representative rendering must match
the release tokenizer before training. The published files are never rewritten.

## Local checks now

Run commands from the repository root. Quote paths containing `[1]` in the shell.

```sh
make sft-check
uv run --locked --isolated --python 3.12 --group pipeline --group sft-control --group sft \
  pytest tests/test_modal_sft.py src
make test
```

The `sft` group supplies PyTorch for CPU DataLoader tests with zero/two workers;
it is not needed on the laptop for ordinary orchestration. New tests live under
`src/[1]-sft/tests/`; pytest discovers them through the `src` test path because
an explicit path containing brackets is interpreted as a parametrization selector.

`sft-check` verifies local configuration and published data integrity. It does not
contact Modal, MLflow, or Hugging Face, and does not load model weights. Unit tests
mock the integration boundaries. A successful check does not establish GPU fit,
native model compatibility, server connectivity, or merged export feasibility.

Local tokenization uses an already cached release tokenizer (`local_files_only`).
If its assets are absent, acquire the exact configured tokenizer revision before
running preparation. No automatic tokenizer download is hidden in local checks.

## Deploy and pilot later

Modal authentication is required for these commands. No MLflow or HF Secret is
needed while both integrations are disabled. Deploy first, then prepare once:

```sh
export SFT_MAX_CONTAINERS=1
export SFT_TRACKING_ENABLED=0
export SFT_HUB_ENABLED=0
make sft-deploy
make sft-prepare
make sft-pilot
```

`prepare` tokenizes on the laptop, uploads immutable tokenized data, then downloads
the pinned Unsloth model and release tokenizer into a CPU worker's input Volume.
GPU workers mount that Volume read-only. They never stream training batches from
the laptop or download datasets. The model itself is public; private/gated model
support is outside this workflow.

The isolated pilot runs 50 optimizer steps at the highest configured rank/batch
and attention-plus-MLP adapters if available, using
the longest 32 training examples plus a deterministic shuffled sample. It evaluates
the full tuning split, saves adapters, reloads them against fresh cached base
weights, and checks finite loss. Its result is outside the Optuna study budget.
Use a fresh study name for a repeat pilot; partial outputs are never overwritten.

Inspect VRAM, load/train/evaluation time, actual non-padding tokens/sec, and reload
loss. Start with unquantized LoRA and confirm BF16 execution on H100. If it fails
for memory, explicitly change `model.load_in_4bit` to true, redeploy, and repeat
with a fresh study name. Freeze that choice before comparing trials. Model-specific
Unsloth QLoRA preserves its expert/message-gate handling.

## Sweep and resume

First run the default single three-epoch configuration:

```sh
make sft-hpo
```

For the HPO profile, choose the same YAML for deployment and controller:

```sh
export INKLING_SFT_CONFIG=configs/train/sft_modal_hpo.yaml
make sft-deploy
make sft-hpo ARGS="--trials 16"
```

This app hosts one selected profile at a time. Finish/reconcile its running calls
before redeploying a different profile. `INKLING_SFT_CONFIG` is the preferred
shared selector; the local CLI also accepts `--config`. Unset the environment
variable and redeploy to return to the default single-run profile.

The loop asks Optuna for a trial, persists its request, submits `.spawn()`, records
the Modal call ID, and polls all calls. A completion is immediately told to Optuna
and the free slot is refilled. Poll timeouts remain pending; confirmed failures
count toward the total trial budget. No automatic GPU resubmissions are made.

To expand to four independent one-H100 containers:

```sh
export SFT_MAX_CONTAINERS=4
make sft-deploy
make sft-hpo ARGS="--trials 16"
```

Use the same environment setting for deployment and controller. The controller
rejects a requested limit above the deployed cap. Raising/lowering concurrency
does not change study identity. On reduction, existing calls drain before more
are submitted. Modal provisions up to the cap according to demand and quota.

SQLite, requests, results, and selection live under `outputs/sft/<study>/`.
Prepared data lives under `outputs/sft/prepared/<identity>/`. On the output Volume,
each trial has `<study>/trial-<number>/` with metrics, request/configuration,
versions, adapter checksums, and a final result or failure manifest. A process
lock prevents two local controllers from owning the same study.

Keep the laptop awake while scheduling. Ctrl-C leaves submitted deployed calls
running; repeat the same command to reconnect by stored call ID. Results are also
persisted on the Volume for recovery after Modal output expiration. A changed
model/data/training/search/code identity requires a new study. Failed trials count
toward `--trials`; increasing the budget adds trials without resubmitting old ones.

If submission is ambiguous and no call ID was saved, the controller stops. Inspect
the Modal dashboard for the matching study/trial before resuming. Once identified,
attach its call ID to the existing trial with Optuna from an authorized local
Python session:

```python
import optuna

study = optuna.load_study(
    study_name="inkling-sft-hpo-v3",
    storage="sqlite:////absolute/path/to/outputs/sft/inkling-sft-hpo-v3/optuna.db",
)
trial = next(t for t in study.trials if t.number == 3)
optuna.trial.Trial(study, trial._trial_id).set_user_attr("modal_call_id", "fc-actual-id")
```

If you establish that no remote call exists, explicitly mark that trial `FAIL`
using `study.tell(3, state=optuna.trial.TrialState.FAIL)` instead. Do not mark it
failed merely because the laptop lost connectivity. Asynchronous TPE suggestions
can differ with completion order or after restarting the sampler.

After the entire budget is reconciled, the finalizer verifies the best two trial
adapters, persists the selection, and commits it before deleting other model
payloads. Metrics, configuration, and failure provenance remain. Interrupted
sweeps retain their artifacts. For the HPO profile, you may later raise the study's trial budget;
the retained winners remain available while new trials are compared.

## Enable MLflow later

Use the existing separate server defined in `src/ml_flow_erver.py`. Its database
is unrelated to the laptop's Optuna database. After creating the endpoint and
credentials, provide these values locally and in the configured Modal Secret:

```text
MLFLOW_TRACKING_URI=https://actual-endpoint.modal.run
MLFLOW_TRACKING_TOKEN=<Modal proxy token ID>.<Modal proxy token secret>
```

Do not set MLflow username/password with bearer authentication. Set the
`tracking.secret` YAML field to your Secret name, then set
`SFT_TRACKING_ENABLED=1` and redeploy. The controller creates one run per trial;
workers log learning curves against optimizer step through a small explicit
callback. Automatic Trainer reporting is disabled to prevent duplicate runs.

The default experiments are `inkling-sft-single` and `inkling-sft-hpo`. Leave
`MLFLOW_EXPERIMENT_NAME` empty to use the selected YAML's name, or explicitly set
it to override. The resolved trial values are logged, including alpha, modules,
epochs, effective batch/accumulation, loader settings, revisions, and seed.

Curves include `loss`, `eval_loss`, `learning_rate`, `grad_norm`, and `epoch` at
optimizer steps. Training log intervals also record `train_tokens_per_second`,
`optimizer_steps_per_second`, `peak_allocated_gib`, and `peak_reserved_gib`.
Final timing, memory, best-step, and loss metrics use the `summary/` prefix so
they cannot create step-zero points in the learning curves.

Small artifacts include `resolved_config.json` (actual Trainer arguments, trial
settings, package versions, and dataset statistics) and `artifact_locations.json`
(Volume references, checksums, retention state, and later Hub revisions/commit IDs).
The `modal://` values describe locations; MLflow does not manage these repositories.
After selection, retained adapters are marked `retained` and deleted payloads
`removed`. Large weights and datasets are not uploaded to MLflow.

Start a fresh study when switching tracking mode. Existing untracked trials keep
their Volume metrics; historical run/curve backfill is not implemented. Metrics
and final metadata remain recoverable if MLflow fails during training. Rerunning
the completed HPO command retries final metadata reconciliation without retraining.
`metrics.json` preserves original timestamps/steps; `tracking_progress.json`
records the last acknowledged event position. Replay uses the existing run and
only pending events, allowing an occasional duplicate if interrupted between
server acknowledgement and saving progress. Both files commit with checkpoints
and final results. `tracking_pending.json` identifies outstanding delivery.

No integration code creates or deploys the MLflow server. After credentials exist,
check authenticated run/artifact round trips, restart persistence, and concurrent
clients before using tracking on expensive trials. The server's Volume-backed
SQLite remains a pilot backend with durability/concurrency limitations.

## Publish a selected model later

Create the configured `hub.secret` containing `HF_TOKEN`, then redeploy with
`SFT_HUB_ENABLED=1`. It attaches only to export functions; training does not need
HF credentials. Export is explicit and happens after all training calls finish.

```sh
export SFT_HUB_ENABLED=1
make sft-deploy
make sft-export ARGS="--repo-id OWNER/MODEL --format adapters"
make sft-export ARGS="--repo-id OWNER/MODEL --format merged"
```

The best trial is selected by default. Add `--trial NUMBER` to choose the other
retained adapter. `adapters` uploads adapter weights/config, tokenizer assets, and
provenance on CPU. `merged` uses a separate one-H100 function to produce a combined
16-bit model against the exact cached base revision, including dequantization for
QLoRA. It may need substantially more memory/disk and must be smoke-tested later.
With tracking enabled, publication updates the originating trial's artifact
manifest and MLflow Hub tags. Tracking failure never invalidates a successful
publication; its pending metadata can be reconciled by rerunning the completed
HPO command with the same profile/study.

Repositories are created private by default. Each study/trial/format gets its own
Hub branch; the command returns its revision and Hub commit ID. Consumers must
load that revision. The default branch is not promoted automatically. Matching
publication is reused; conflicting provenance is refused. Uploads use an atomic
Hub commit and do not include optimizer states or datasets. Export failure keeps
the local adapters so publication can be retried without training.

The development workflow makes no Git commits or pushes. Hub commits are created
only by an explicitly invoked export command. Initial implementation validation
does not deploy apps, create Secrets, download weights, launch GPUs, contact
MLflow, or publish models.
