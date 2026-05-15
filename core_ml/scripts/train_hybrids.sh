#!/usr/bin/env bash
# Day 10: Part 4 -- conv hybrid architectures with best attention + best PE.
set -e
cd "$(dirname "$0")/../.."
python core_ml/train.py +experiment=part4_hybrid_conv_attn
