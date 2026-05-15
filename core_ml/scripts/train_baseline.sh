#!/usr/bin/env bash
# Day 2: baseline Transformer on WikiText-2.
set -e
cd "$(dirname "$0")/../.."
python core_ml/train.py +experiment=part1_baseline
