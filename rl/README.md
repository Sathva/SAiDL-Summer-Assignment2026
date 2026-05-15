# RL — Transformer Policies on Hopper-v5

TD3 with MLP and Transformer actors, evaluated under partial observability.

## Layout

```
rl/
├── train.py            Hydra entry: python rl/train.py +experiment=<name>
├── algos/              TD3 + replay buffer
├── policies/           MLP / Transformer actor + Twin Q critic
├── envs/               Wrappers (hide_velocity, noise, delayed_reward) + obs norm
├── analysis/           Attention rollout + entropy
├── configs/            Hydra configs (algo/, policy/, env/, experiment/)
└── scripts/            Shell entrypoints per task
```

## Tasks

| Task | Day | Script |
|---|---|---|
| MLP-TD3 baseline (3 seeds) | 3-4 | `scripts/train_baseline.sh` |
| Transformer-TD3 L sweep | 5-7 | `scripts/sweep_L.sh` |
| POMDP modifications | 9-11 | `scripts/pomdp_sweep.sh` |
| Attention analysis | 12 | `analysis/attention_rollout.py` (notebook) |

## POMDP scope

Per `PLAN.md`, we do 3 of 4 POMDP modifications:
- Hidden velocities (Hopper obs dims 5-10 removed)
- Observation noise sigma in {0.1, 0.3}
- Delayed rewards K in {10, 30}

RLHF (Christiano et al. preference learning) is **out of scope** for the time budget.

## Adding an env wrapper

1. Add wrapper class to `envs/wrappers.py`.
2. Register in `WRAPPER_REGISTRY` at the bottom of that file.
3. Create config in `configs/env/<name>.yaml` with `wrappers: [<name>: {kwargs}]`.

## Adding a policy

1. Add module to `policies/`.
2. Update `build_actor` in `train.py` to handle the new `name`.
3. Create config in `configs/policy/<name>.yaml`.
