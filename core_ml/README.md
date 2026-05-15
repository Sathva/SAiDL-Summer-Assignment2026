# Core ML — Long-Context Transformer Study

Modular Transformer for WikiText-2 with swappable attention variants, positional
encodings, and conv hybrids.

## Layout

```
core_ml/
├── train.py            Main entry: python core_ml/train.py +experiment=<name>
├── eval.py             Eval-only entry for Part 3 extrapolation
├── attention/          AttentionBase + variants (vanilla, sliding_window, linear, gqa)
├── pe/                 PEBase + variants (sinusoidal, rope, alibi, relative)
├── models/             GPT, TransformerBlock, ConvAttnBlock
├── data/               WikiText-2 loader + tokenizer
├── train/              Trainer, optimizer, metrics
├── configs/            Hydra configs (model/, attention/, pe/, optim/, experiment/)
└── scripts/            Shell entrypoints for each Part's sweep
```

## How to add a new attention variant

1. Create `attention/my_attn.py`, subclass `AttentionBase`.
2. Add it to `attention/__init__.py` `REGISTRY`.
3. Create `configs/attention/my_attn.yaml` with at minimum `name: my_attn`.
4. Run: `python core_ml/train.py attention=my_attn experiment_name=test_my_attn`.

Adding a PE follows the same pattern under `pe/`.

## Parts

| Part | Day | Script |
|---|---|---|
| 1 Baseline | 2 | `scripts/train_baseline.sh` |
| 2 Attention variants | 4-6 | `scripts/sweep_attention.sh` |
| 3 Positional encodings | 7-9 | `scripts/sweep_pe.sh` |
| 4 Conv hybrids | 9-11 | `scripts/train_hybrids.sh` |
| 5 Logging table | 12-13 | Manual: W&B export -> LaTeX |

## Validating linear attention before training

```python
import torch
from core_ml.attention.vanilla import VanillaAttention
from core_ml.attention.linear import LinearAttention

torch.manual_seed(0)
B, T, D, H = 1, 16, 32, 2
x = torch.randn(B, T, D)
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))

vanilla = VanillaAttention(D, H)
linear = LinearAttention(D, H)
# Outputs won't match exactly (different normalization) but should be same order
# of magnitude and have no NaN/inf.
print("vanilla:", vanilla(x, mask=mask).abs().mean().item())
print("linear: ", linear(x).abs().mean().item())
```
