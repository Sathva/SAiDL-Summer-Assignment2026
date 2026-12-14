#!/usr/bin/env bash
# Part 1 -- baseline Transformer on WikiText-2.
set -e
cd "$(dirname "$0")/../.."
python core_ml/train.py +experiment=part1_baseline
