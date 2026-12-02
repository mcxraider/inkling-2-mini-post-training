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
│   ├── data/   gen_sft.yaml, gen_replay.yaml, mix_v1.yaml
│   ├── train/  sft_pilot.yaml, sft_v1.yaml, dpo_v1.yaml
│   ├── eval/   fast.yaml, full.yaml
│   └── serve/  sglang.yaml
│
├── prompts/                   # Versioned prompt templates
│   ├── generation/  en2sg.jinja, sg2en.jinja, comprehension.jinja, replay.jinja
│   ├── judge/       rubric_gen.jinja, pairwise_dpo.jinja
│   └── style_guide.md         # What counts as good Singlish
│
├── data/                      # Mostly gitignored. Preserve prior artifact versions.
│   ├── gold/                  # 150–300 hand-written examples, tracked in Git
│   ├── raw/                   # Real Singlish seeds
│   ├── generated/<run_id>/    # Raw Kimi outputs saved for re-filtering
│   ├── processed/sft_v1/      # train.jsonl, val.jsonl, manifest.json
│   ├── preference/dpo_v1/     # Samples, human labels, judge labels, and pairs
│   └── benchmarks/            # sg_gen/, sg_comp/, minimal_pairs/ with dev and test splits, plus CHECKSUMS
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
make test
make generate ARGS=--check
make train-sft ARGS=--check
make eval-fast ARGS=--check
```

Make uses `uv run --locked --isolated` to install from `uv.lock` in a temporary environment. Use the same flags when running scripts directly to keep the repository free of a local `.venv`.

The numbered scripts and Make targets validate their YAML and prompt templates with `--check`. Live generation, dataset mixing, training, evaluation, labeling, and deployment are integration points awaiting datasets, model IDs, and runtime choices. Copy `.env.example` to `.env` when connecting providers. Set `OPENAI_JUDGE_MODEL` to the GPT-6.2 model ID available to your account when configuring the judge.

## Pipeline

| Step | Make targets | Intended outcome |
| --- | --- | --- |
| 01 | `screen-baseline` | Screen candidate base models on development benchmarks |
| 02 | `generate`, `generate-replay` | Preserve raw Kimi responses under `data/generated/<run_id>/` |
| 03 | `build-mix` | Filter, deduplicate, decontaminate, and create the SFT split and manifest |
| 04 | `train-sft-pilot`, `train-sft` | Train SFT adapters from a selected base checkpoint |
| 05 | `eval-fast`, `eval-full` | Evaluate development and held-out test splits, respectively |
| 06–07 | `sample-for-dpo`, `judge-pairs` | Prepare candidate responses and preference labels |
| 08 | `train-dpo` | Train on chosen and rejected response pairs |

Keep experiment settings in `configs/` and prompt text in `prompts/`. Add the 150–300 hand-written examples to `data/gold/` and keep benchmark releases under `data/benchmarks/` with SHA-256 checksums.

Store the SFT mix as `train.jsonl`, `val.jsonl`, and `manifest.json` under `data/processed/sft_v1/`. Keep candidate samples, human labels, judge labels, and final pairs under `data/preference/dpo_v1/`. Use a fresh run ID or dataset version for each revision and preserve prior artifacts. Record resolved config, metrics, and samples under `outputs/runs/<run_id>/`.

## Results

| Model | Singlish generation | Comprehension | Minimal pairs |
| --- | --- | --- | --- |
| Base | Pending | Pending | Pending |
| SFT pilot | Pending | Pending | Pending |
| SFT v1 | Pending | Pending | Pending |
| DPO v1 | Pending | Pending | Pending |
