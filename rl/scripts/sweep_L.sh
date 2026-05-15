#!/usr/bin/env bash
# Days 5-7: Transformer-TD3 L sweep on Hopper-v5.
set -e
cd "$(dirname "$0")/../.."
python rl/train.py -m \
    +experiment=transformer_td3 \
    policy.context_length=4,8,16,32 \
    seed=0
