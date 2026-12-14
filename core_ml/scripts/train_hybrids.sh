#!/usr/bin/env bash
# Part 4 -- conv hybrids with the best attention (Part 2) and best PE (Part 3), plus
# the same model without convolution as the reference.
# Usage: train_hybrids.sh [seed] [extra Hydra overrides...]
# Set MODELS to run only some of them, e.g. MODELS="baseline" train_hybrids.sh 1
set -e
cd "$(dirname "$0")/../.."
SEED="${1:-42}"
shift || true

for MODEL in ${MODELS:-baseline hybrid_conv_attn hybrid_interleaved}; do
    python core_ml/train.py model=$MODEL attention=sliding_window pe=relative \
        context_length=1024 seed=$SEED experiment_name=part4_$MODEL \
        hydra.run.dir="outputs/part4/${MODEL}_seed${SEED}" "$@"
done
