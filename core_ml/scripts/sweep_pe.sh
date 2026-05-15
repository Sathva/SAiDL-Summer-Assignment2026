#!/usr/bin/env bash
# Day 8: Part 3 -- train each PE at L_train=512, eval at 512/1024/2048.
set -e
cd "$(dirname "$0")/../.."

# Training pass
python core_ml/train.py -m \
    pe=rope,alibi,relative \
    context_length=512 \
    experiment_name=part3_pe_train512

# Eval pass at multiple test lengths.
# Note: checkpoint paths need to be filled in from the training run outputs.
# Easier path: extend train.py to save checkpoints, then eval loads each.
echo "Now run: python core_ml/eval.py -m pe=rope,alibi,relative context_length=512,1024,2048 \\"
echo "    checkpoint=<path_per_pe>"
