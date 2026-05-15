#!/usr/bin/env bash
# Day 6: Part 2 -- attention variants x context lengths.
# 4 attentions x 3 context lengths = 12 runs. Hydra -m runs them sequentially.
set -e
cd "$(dirname "$0")/../.."
python core_ml/train.py -m \
    +experiment=part1_baseline \
    attention=vanilla,sliding_window,linear,gqa \
    context_length=512,1024,2048 \
    experiment_name=part2_sweep
