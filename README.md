# SAiDL Summer 2026 — Core ML + RL

Submission for the SAiDL Summer 2026 induction assignment. Two tracks:

- **`core_ml/`** — modular long-context Transformer study on WikiText-2 (attention variants, positional encodings, conv hybrids).
- **`rl/`** — TD3 with Transformer policies on Hopper-v5, with partial-observability ablations.

Reports for each track live in `report/`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
wandb login
```

## Reproducing key results

Each row of every results table corresponds to one experiment config. Examples:

```bash
# Part 1: baseline Transformer
python core_ml/train.py +experiment=part1_baseline

# Part 2: linear attention at context 2048
python core_ml/train.py +experiment=part2_linear_ctx2048

# Part 3: train RoPE at ctx 512, eval at 512/1024/2048
python core_ml/train.py +experiment=part3_rope_train512
python core_ml/eval.py +experiment=part3_eval pe=rope context_length=1024

# RL: TD3 baseline, 3 seeds
python rl/train.py -m +experiment=baseline_mlp seed=0,1,2

# RL: Transformer-TD3 L sweep
python rl/train.py -m +experiment=transformer_td3 policy.context_length=4,8,16,32
```

Hydra writes a resolved config + W&B run ID into `outputs/YYYY-MM-DD/HH-MM-SS/.hydra/` for every run.

## Repo layout

See `PLAN.md` and `REPO_STRUCTURE.md` (you can delete these before final submission, or move to `docs/`).
