# SAiDL Summer 2026 — Core ML

Submission for the **Core ML** task of the SAiDL Summer 2026 induction assignment:
a modular, long-context **decoder-only Transformer** built from scratch in PyTorch,
used to run a controlled, **equal-token-budget** study of attention variants and
positional encodings on WikiText-2.

The study characterises the **perplexity / memory / throughput** trade-offs of each
variant and its **length-extrapolation** behaviour, and every variant is checked
against vanilla attention with **numerical-equivalence tests** before any result is
trusted.

## What's here

- **`core_ml/`** — the model, attention/PE/conv-hybrid variants, data, training,
  configs, and the numerical-equivalence + causality test suite.
- **`report/core_ml/`** — the LaTeX report (intro, baseline, attention variants,
  positional encodings, conv hybrids, summary).

## Design

The code is structured so that **attention types, positional encodings, and
architectural blocks swap independently** via small registries + Hydra configs:

| Axis | Variants | Swap with |
|---|---|---|
| Attention | vanilla, sliding-window, linear (kernelized), GQA/MQA | `attention=<name>` |
| Positional encoding | sinusoidal, RoPE, ALiBi, relative | `pe=<name>` |
| Block | Transformer, Conv+Attention hybrid | `model=<name>` |

**Equal-token-budget:** `batch_size` is derived at runtime as
`tokens_per_batch // context_length`, so with a fixed step count every run — at any
context length — trains on the same number of tokens (~655M by default). This is what
makes context-length comparisons fair.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
wandb login                     # optional; only needed to log runs
```

## Tests (numerical equivalence)

Before trusting any metric, confirm each variant reduces exactly to the baseline
where it should:

```bash
pytest core_ml/tests -q
```

- Sliding-window with `window ≥ seq_len` **==** vanilla causal attention.
- GQA with `n_kv_heads == n_query_heads` **==** vanilla multi-head attention.
- RoPE preserves norms and encodes purely **relative** position (Toeplitz Gram matrix).
- All variants are **causal** (a perturbed future token never changes earlier outputs).

## Reproducing key results

Each row of every results table is one experiment config:

```bash
# Part 1: baseline Transformer @ ctx 1024
python core_ml/train.py +experiment=part1_baseline

# Part 2: linear attention @ ctx 2048
python core_ml/train.py +experiment=part2_linear_ctx2048

# Part 3: extrapolation — train @ L=512, eval @ 512 / 1024 / 2048 (4x)
python core_ml/train.py +experiment=part3_alibi_train512
python core_ml/eval.py  pe=alibi context_length=2048 \
    checkpoint=outputs/<date>/<time>_part3_alibi_train512/model_final.pt
```

Training saves `model_final.pt` into its Hydra run directory so the extrapolation
eval can reload the model without retraining. Hydra also writes the resolved config
and W&B run ID into `outputs/YYYY-MM-DD/HH-MM-SS_<name>/.hydra/` for every run.

See `core_ml/README.md` for the per-part scripts and how to add a new variant.
