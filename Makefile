.DEFAULT_GOAL := test

UV ?= uv
RUN = $(UV) run --locked --isolated
ARGS ?=

.PHONY: test screen-baseline generate generate-replay build-mix train-sft train-sft-pilot eval-fast eval-full sample-for-dpo judge-pairs train-dpo

test:
	$(RUN) pytest

screen-baseline:
	$(RUN) python scripts/01_screen_baseline.py --config configs/eval/fast.yaml $(ARGS)

generate:
	$(RUN) python scripts/02_generate_sft.py --config configs/data/gen_sft.yaml $(ARGS)

generate-replay:
	$(RUN) python scripts/02_generate_sft.py --config configs/data/gen_replay.yaml $(ARGS)

build-mix:
	$(RUN) python scripts/03_build_mix.py --config configs/data/mix_v1.yaml $(ARGS)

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
