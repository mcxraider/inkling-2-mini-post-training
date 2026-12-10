.DEFAULT_GOAL := test

UV ?= uv
RUN = $(UV) run --locked --isolated
ARGS ?=

EXTERNAL_SOURCES = tulu3_mixture tulu3_if numinamath xlam hermes_fc ultrachat wikipedia_en wildguardmix coconot
SINGLISH_BENCHMARKS = sg_gen sg_comp minimal_pairs mcq register_leakage
REGRESSION_BENCHMARKS = ifeval gsm8k math_500 bfcl flores_200 xstest rabakbench
BENCHMARK_DIRS = $(addprefix data/benchmarks/singlish/,$(SINGLISH_BENCHMARKS)) \
	$(addprefix data/benchmarks/regression/,$(REGRESSION_BENCHMARKS))

.PHONY: init-data pull-external test screen-baseline generate export-generated generate-replay build-mix train-sft train-sft-pilot eval-fast eval-full sample-for-dpo judge-pairs train-dpo

pull-external:
	$(RUN) --python 3.12 --group external $(if $(wildcard .env),--env-file .env) python src/data/pull_external.py $(ARGS)

init-data:
	mkdir -p $(addprefix data/external/,$(EXTERNAL_SOURCES)) \
		data/generated data/filtered data/processed/sft_v1 data/preference/dpo_v1 \
		$(addsuffix /dev,$(BENCHMARK_DIRS)) $(addsuffix /test,$(BENCHMARK_DIRS))

test:
	$(RUN) --python 3.12 --group pipeline pytest

screen-baseline:
	$(RUN) python scripts/01_screen_baseline.py --config configs/eval/fast.yaml $(ARGS)

generate:
	$(RUN) --python 3.12 --group pipeline $(if $(wildcard .env),--env-file .env) python scripts/02_generate_sft.py --config configs/data/gen_sft.yaml $(ARGS)

export-generated:
	$(RUN) python scripts/export_generated.py $(ARGS)

generate-replay:
	$(RUN) --python 3.12 --group pipeline $(if $(wildcard .env),--env-file .env) python scripts/02_generate_sft.py --config configs/data/gen_replay.yaml $(ARGS)

build-mix:
	$(RUN) --python 3.12 --group pipeline $(if $(wildcard .env),--env-file .env) python scripts/03_build_mix.py --config configs/data/mix_v6.yaml $(ARGS)

train-sft-pilot:
	$(RUN) python scripts/04_train_sft.py --config configs/train/sft_pilot.yaml $(ARGS)

train-sft:
	$(RUN) python scripts/04_train_sft.py --config configs/train/sft_v1.yaml $(ARGS)

eval-fast:
	$(RUN) python scripts/05_eval.py --config configs/eval/fast.yaml $(ARGS)

eval-full:
	$(RUN) python scripts/05_eval.py --config configs/eval/full.yaml $(ARGS)

sample-for-dpo:
	$(RUN) python scripts/06_sample_for_dpo.py --config configs/train/dpo_v1.yaml $(ARGS)

judge-pairs:
	$(RUN) python scripts/07_judge_pairs.py --config configs/train/dpo_v1.yaml $(ARGS)

train-dpo:
	$(RUN) python scripts/08_train_dpo.py --config configs/train/dpo_v1.yaml $(ARGS)

# API benchmark (SEAT chrF++ + Global-MMLU zh/ms): settings live in configs/eval/multilingual_bench.yaml.
BENCH = $(RUN) --python 3.12 --group bench python -m singlish.eval.multilingual_bench
.PHONY: bench-check bench-prepare bench-pilot bench-infer bench-judge bench-score bench-report
bench-check:
	$(BENCH) check $(ARGS)
bench-prepare:
	$(BENCH) prepare $(ARGS)
bench-pilot:
	$(BENCH) pilot $(ARGS)
bench-infer:
	$(BENCH) infer $(ARGS)
bench-judge:
	$(BENCH) judge $(ARGS)
bench-score:
	$(BENCH) score $(ARGS)
bench-report:
	$(BENCH) report $(ARGS)

.PHONY: bench-sft-prepare bench-combine
bench-sft-prepare:
	$(RUN) --python 3.12 --group pipeline python scripts/prepare_sft_holdout.py $(ARGS)
bench-combine:
	$(BENCH) combine $(ARGS)

# Offline replay: all inference settings live in configs/serve/vllm_replay.yaml.
MODAL_REPLAY = $(RUN) --python 3.12 --group modal python -m modal run infra/modal/replay.py
.PHONY: replay-check replay-upload-benchmarks replay-prepare replay-generate replay-all replay-fetch replay-release-lease
replay-check:
	$(RUN) --python 3.12 python -m singlish.data.replay_prepare $(ARGS)
replay-upload-benchmarks:
	$(MODAL_REPLAY) --stage upload-benchmarks $(ARGS)
replay-prepare:
	$(MODAL_REPLAY) --stage prepare $(ARGS)
replay-generate:
	$(MODAL_REPLAY) --stage generate $(ARGS)
replay-all:
	$(MODAL_REPLAY) --stage all $(ARGS)
replay-fetch:
	$(MODAL_REPLAY) --stage fetch $(ARGS)
replay-release-lease:
	$(MODAL_REPLAY) --stage release-lease $(ARGS)

# Offline vLLM external eval (SEAT en->Singlish chrF++, Global-MMLU zh/ms accuracy).
# Source of truth: data/benchmarks/external_eval_v2/ (eval-ext-set builds it; prepare/all upload it first).
# Data: configs/eval/external_eval_v2.yaml; inference: configs/serve/vllm_eval.yaml (or INKLING_VLLM_CONFIG).
MODAL_EVAL = $(RUN) --python 3.12 --group modal python -m modal run infra/modal/eval.py
.PHONY: eval-ext-check eval-ext-set eval-ext-upload eval-ext-prepare eval-ext-generate eval-ext-all eval-ext-fetch eval-ext-score eval-ext-release-lease
eval-ext-check:
	$(RUN) --python 3.12 --group pipeline python -m singlish.data.eval_prepare $(ARGS)
eval-ext-set:
	$(RUN) --python 3.12 --group pipeline $(if $(wildcard .env),--env-file .env) python -m singlish.data.eval_prepare --build-eval-set $(ARGS)
eval-ext-upload:
	$(MODAL_EVAL) --stage upload $(ARGS)
eval-ext-prepare:
	$(MODAL_EVAL) --stage prepare $(ARGS)
eval-ext-generate:
	$(MODAL_EVAL) --stage generate $(ARGS)
eval-ext-all:
	$(MODAL_EVAL) --stage all $(ARGS)
eval-ext-fetch:
	$(MODAL_EVAL) --stage fetch $(ARGS)
eval-ext-score:
	$(RUN) --python 3.12 --group pipeline python -m singlish.eval.metrics $(ARGS)
eval-ext-release-lease:
	$(MODAL_EVAL) --stage release-lease $(ARGS)

.PHONY: eval-ext-screening
eval-ext-screening:
	$(RUN) --python 3.12 --group pipeline python -m singlish.data.eval_prepare --publish-screening $(ARGS)

.PHONY: dedup-exact dedup-fuzzy dedup-all

dedup-exact dedup-fuzzy dedup-all:
	$(RUN) --python 3.12 --group dedup python -m singlish.data.dedup_cli --stage $(patsubst dedup-%,%,$@) --config configs/data/dedup.yaml $(ARGS)

.PHONY: prepare-sft
prepare-sft:
	$(RUN) --python 3.12 --group pipeline python scripts/prepare_sft.py --config configs/data/prepare_sft_v3.yaml $(ARGS)

SFT_CONTROL = $(RUN) --python 3.12 --group sft-control $(if $(wildcard .env),--env-file .env) python "src/[1]-sft/train.py"
.PHONY: sft-check sft-prepare sft-pilot sft-hpo sft-export sft-deploy
sft-check:
	$(SFT_CONTROL) check $(ARGS)
sft-prepare:
	$(SFT_CONTROL) prepare $(ARGS)
sft-pilot:
	$(SFT_CONTROL) pilot $(ARGS)
sft-hpo:
	$(SFT_CONTROL) hpo $(ARGS)
sft-export:
	$(SFT_CONTROL) export $(ARGS)
sft-deploy:
	$(RUN) --python 3.12 --group sft-control $(if $(wildcard .env),--env-file .env) python -m modal deploy "src/[1]-sft/modal_app.py"
