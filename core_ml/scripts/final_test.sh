#!/usr/bin/env bash
# Final comparison on the test split: the original baseline against the best model,
# both fixed in advance from the validation results of Parts 2-4.
# Usage: final_test.sh [seed] [extra Hydra overrides...]
set -e
cd "$(dirname "$0")/../.."
SEED="${1:-42}"
shift || true

run() {
    local NAME=$1 ATTENTION=$2 PE=$3
    shift 3
    local RUN="outputs/final/${NAME}_seed${SEED}"
    local CONFIG="attention=$ATTENTION pe=$PE context_length=1024 seed=$SEED experiment_name=final_$NAME"
    python core_ml/train.py $CONFIG hydra.run.dir="$RUN/train" "$@"
    python core_ml/eval.py $CONFIG hydra.run.dir="$RUN/test" split=test \
        checkpoint="$RUN/train/model_best.pt" "$@"
}

run baseline vanilla sinusoidal "$@"
run best sliding_window relative "$@"
