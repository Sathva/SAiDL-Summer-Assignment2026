# SAiDL Summer 2026 — Core ML

Based on the **Core ML** task of the Summer 2026 induction assignment by the
[Society for Artificial Intelligence and Deep Learning (SAiDL)](https://www.saidl.in),
who hold the rights to the questions: a modular, long-context **decoder-only Transformer** built from scratch in PyTorch,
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
| Block | Transformer (`baseline`), conv after every attention block (`hybrid_conv_attn`), conv and attention layers interleaved (`hybrid_interleaved`) | `model=<name>` |

**Equal-token-budget:** `batch_size` is derived at runtime as
`tokens_per_batch // context_length`, so with a fixed step count every run — at any
context length — trains on the same number of tokens (~65.5M by default, about 25 epochs). This is what
makes context-length comparisons fair.

**Compatibility:** ALiBi and relative encodings work by biasing attention logits.
Linear attention has none, so those combinations raise an error; use RoPE or
sinusoidal with `attention=linear`.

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
- The block-local O(T·W) sliding window **==** full attention with a banded mask, in
  outputs and gradients.
- Cached generation **==** a full forward pass, for every attention/PE/block combination.
- GQA with `n_kv_heads == n_query_heads` **==** vanilla multi-head attention.
- RoPE preserves norms and encodes purely **relative** position (Toeplitz Gram matrix).
- All variants are **causal** (a perturbed future token never changes earlier outputs),
  including the full model with each conv hybrid.
- Linear attention under float16 autocast matches float32 at long context.
- The train/eval entry points run end to end on synthetic data (no download), and each
  sweep job keeps its own checkpoint.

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
    checkpoint=outputs/<date>/<time>_part3_alibi_train512/model_best.pt
```

```bash
# Part 4: no conv / conv after every attention block / conv replacing layers 0 and 2
bash core_ml/scripts/train_hybrids.sh 1      # the argument is the seed
```

Each training run writes three files to its Hydra run directory:

| File | Contents |
|---|---|
| `model_best.pt` | weights at the lowest validation loss; reloaded by the extrapolation eval |
| `metrics.jsonl` | loss, gradient norm, learning rate and validation curves |
| `summary.json` | final numbers: train/val loss, perplexity, peak memory, time per epoch, training and inference tokens/sec |

Gather all runs into `results/results.csv` and print a Markdown table with:

```bash
python core_ml/collect_results.py
```

How to read the numbers:

- `val_ppl` is from the best checkpoint, chosen on the same validation split.
- `train_loss` uses those same weights with dropout off.
- `train_tok_per_s` and `epoch_time_s` exclude validation and warm-up steps.
- `inference_tok_per_s` is a full-context forward pass at batch size 1, not
  token-by-token generation. For that, see below.

### Generation speed

Every variant supports cached generation (`model.generate`), but what it has to cache
differs:

| Attention | Cached per layer | Growth with context |
|---|---|---|
| vanilla | keys/values for all heads | linear |
| GQA | keys/values for `n_kv_heads` heads | linear, half of vanilla by default |
| sliding-window | keys/values of the last `window_size - 1` tokens | bounded |
| linear | two running sums | constant |

```bash
python core_ml/benchmark_generation.py     # needs no training; writes results/generation.csv
```

Set `WANDB_MODE=disabled` to run without a W&B account; the local files are still
written. Hydra also writes the resolved config
and W&B run ID into `outputs/YYYY-MM-DD/HH-MM-SS_<name>/.hydra/` for every run.

See `core_ml/README.md` for the per-part scripts and how to add a new variant.
