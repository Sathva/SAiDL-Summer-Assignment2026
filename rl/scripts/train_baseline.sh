#!/usr/bin/env bash
# Day 3: TD3 MLP baseline on Hopper-v5, 3 seeds.
set -e
cd "$(dirname "$0")/../.."
python rl/train.py -m +experiment=baseline_mlp seed=0,1,2
