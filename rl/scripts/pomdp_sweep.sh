#!/usr/bin/env bash
# Days 9-11: POMDP modifications. Each env x {MLP, Transformer L=best, Transformer L=32}.
set -e
cd "$(dirname "$0")/../.."

# Hidden velocities
python rl/train.py -m \
    +experiment=mlp_hidden_velocity \
    seed=0,1,2
python rl/train.py -m \
    +experiment=transformer_hidden_velocity \
    policy.context_length=8,32 \
    seed=0

# Observation noise sigma=0.1
python rl/train.py -m \
    policy=mlp,transformer \
    env=hopper_noisy_0p1 \
    experiment_name=noisy_0p1_sweep \
    seed=0

# Delayed reward K=10
python rl/train.py -m \
    policy=mlp,transformer \
    env=hopper_delayed_10 \
    experiment_name=delayed_K10_sweep \
    seed=0
