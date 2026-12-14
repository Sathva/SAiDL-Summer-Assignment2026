#!/usr/bin/env bash
# Part 3 -- train each PE at L_train=512, then eval its best checkpoint at
# 512/1024/2048. Usage: sweep_pe.sh [seed] [extra Hydra overrides...]
# Set PES to run only some of them, e.g. PES="relative" sweep_pe.sh 1
set -e
cd "$(dirname "$0")/../.."
SEED="${1:-42}"
shift || true

for PE in ${PES:-sinusoidal rope alibi relative}; do
    RUN="outputs/part3_pe/${PE}_seed${SEED}"
    python core_ml/train.py pe=$PE seed=$SEED context_length=512 \
        experiment_name=part3_$PE hydra.run.dir="$RUN/train" "$@"
    for L in 512 1024 2048; do
        python core_ml/eval.py pe=$PE seed=$SEED context_length=$L \
            experiment_name=part3_$PE hydra.run.dir="$RUN/eval_ctx$L" \
            checkpoint="$RUN/train/model_best.pt" "$@"
    done
done
