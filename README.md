# SAiDL Summer 2026 — Core ML

Based on the **Core ML** task of the Summer 2026 induction assignment by the
[Society for Artificial Intelligence and Deep Learning (SAiDL)](https://www.saidl.in),
who hold the rights to the questions: a modular, long-context **decoder-only Transformer** built from scratch in PyTorch,
used to run a controlled, **equal-token-budget** study of attention variants and
positional encodings on WikiText-2.

The study characterises the **perplexity / memory / throughput** trade-offs of each
variant and its **length-extrapolation** behaviour. Every variant is tested for causality,
and wherever it should reduce to vanilla attention, a **numerical-equivalence test** checks
that it does.

## Results

Every run trains a 4-layer, 5.2M-parameter model for 4,000 steps on 65.5M tokens, on one
Kaggle T4. Lower perplexity is better. Where a table shows ±, it is the mean and standard
deviation of three seeds.

**In short:** sliding-window attention with a learned relative position bias was the best
combination. On the held-out **test** split at 1,024 tokens, it cut perplexity by 37% against
the vanilla-attention, sinusoidal baseline, while training 1.5x faster with 32% less memory.
Adding convolution did not help.

| Model, 1,024 tokens | Test perplexity | Validation perplexity | Training tokens/s | Time per epoch | Peak memory (MB) |
|---|---|---|---|---|---|
| Baseline: vanilla + sinusoidal | 145.1 ± 0.8 | 145.7 ± 0.5 | 89k | 29.5 s | 4,009 |
| **Best: sliding window + relative bias** | **91.5 ± 0.3** | 91.7 ± 0.3 | 134k | 19.7 s | 2,723 |

Both models were chosen on validation results before either was scored on the test split. The
two changes do different jobs: the relative bias accounts for nearly all of the perplexity
gain, and the sliding window for the speed and memory savings. One cost is that a single
full-context forward pass takes longer (5.7 ms against 4.1 ms). Full numbers:
[`results/final_test.csv`](results/final_test.csv).

The sections below use the **validation** split, which is where the design choices were made.

### Attention variants

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/attention_tradeoffs_dark.png">
  <img alt="Perplexity, training speed and memory of four attention variants at 512, 1024 and 2048 tokens" src="results/figures/attention_tradeoffs_light.png">
</picture>

GQA is hidden behind vanilla in the speed and memory panels, because the two are almost
identical there. One seed each, sinusoidal positions; cells show 512 / 1,024 / 2,048 tokens.

| Attention | Perplexity | Training tokens/s | Peak memory (MB) |
|---|---|---|---|
| Vanilla | 132.5 / 147.0 / 163.4 | 138k / 95k / 54k | 3,110 / 4,009 / 5,813 |
| **Sliding window (128)** | 132.2 / 144.5 / 161.5 | 163k / 163k / 163k | 2,725 / 2,726 / 2,727 |
| GQA (4 query, 2 key/value heads) | 133.4 / 148.4 / 167.8 | 137k / 94k / 54k | 3,138 / 4,037 / 5,841 |
| Linear (elu + 1) | 156.9 / 173.0 / 185.0 | 35k / 34k / 34k | 8,412 / 8,412 / 8,412 |

- **Sliding window matches vanilla's perplexity at a fixed cost.** At 2,048 tokens it trains
  3x faster with 53% less memory. Its small perplexity lead is too close to call on one seed.
- **Linear attention scales as promised but starts from a high cost.** Speed and memory do
  not change with context, yet it is the slowest and largest at every length tested. This
  implementation stores a running sum of key-value outer products for every token.
- **GQA pays off in generation, not training.** It halves the key/value cache for 1-3%
  higher perplexity.

**Generation.** At 4,096 tokens, caching makes vanilla generation 13x faster for one sequence
and 191x faster for a batch of 16. Per sequence, the cache takes 16 MB for vanilla, 8 MB for
GQA, 0.5 MB for sliding window and 0.25 MB for linear. With a cache, all four generate at
similar speeds, so these numbers do not rank them. Full table:
[`results/part2_generation.csv`](results/part2_generation.csv).

### Positional encodings

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/positional_extrapolation_dark.png">
  <img alt="Validation perplexity of four positional encodings trained at 512 tokens and tested up to 2048" src="results/figures/positional_extrapolation_light.png">
</picture>

Vanilla attention, trained at 512 tokens, then tested on longer contexts without retraining:

| Encoding | 512 | 1,024 | 2,048 | Change, 512 to 2,048 |
|---|---|---|---|---|
| **Learned relative bias** | 91.3 ± 0.3 | 90.2 ± 0.3 | 90.9 ± 0.3 | -0.5% |
| ALiBi | 96.6 ± 0.9 | 94.9 ± 1.0 | 93.9 ± 1.1 | -2.8% |
| RoPE | 95.9 ± 1.1 | 119.2 ± 0.8 | 172.7 ± 7.6 | +80% |
| Sinusoidal | 131.1 ± 1.2 | 183.3 ± 3.6 | 249.3 ± 6.4 | +90% |

- **Relative bias and ALiBi hold up at 4x the training length.** RoPE ties with ALiBi at 512
  tokens, then degrades.
- **Relative bias trains about 26% slower** than ALiBi with vanilla attention (88k against
  119k tokens/s).

**The relative bias first came last.** It scored 138.3 at 512 tokens, worse than sinusoidal.
In all three seeds, every head's learned values had stopped at about ±0.62. The learning-rate
schedule adds up to only about 0.65, and Adam moves a parameter by roughly the learning rate
per step, so the table could not reach the values it needed. Giving it 30x the base learning
rate, and no weight decay, brought it to 91.3. The multiplier came from short trial runs, and
no other encoding was tuned this way. The original runs are in
[`results/part3_relative_before_fix.csv`](results/part3_relative_before_fix.csv).

### Convolution hybrids

Sliding window and relative bias at 1,024 tokens:

| Model | Perplexity | Training tokens/s | Peak memory (MB) | Parameters |
|---|---|---|---|---|
| **No convolution** | 91.7 ± 0.3 | 142k | 2,723 | 5.20M |
| Convolution after every attention block | 94.3 ± 0.6 | 103k | 3,104 | 6.03M |
| Convolution replacing attention in 2 of 4 layers | 97.5 ± 2.2 | 160k | 2,538 | 5.09M |

Neither design improved perplexity. The interleaved model is a trade: 13% faster and 7%
smaller for 6% higher perplexity. One possible reason, not tested here, is that a 128-token
window with a learned bias already captures local context well.

### Limitations

- The validation split chose both the checkpoints and the designs, so the validation scores
  are slightly optimistic. Only the baseline and the best model were scored on the test split.
- The relative bias had its learning rate tuned and the baseline did not, so some of the gap
  may come from tuning.
- Training speed varies between Kaggle sessions: the best model ran at 142k tokens/s in one
  and 134k in another. Compare speeds within a table, not across tables.
- The attention comparison has one seed. Differences of 1-2% there may be noise.
- These are small models on a small dataset, with one window size (128) and one convolution
  width (31). The ranking may change at a larger scale.

## What's here

- **`core_ml/`** — the model, attention/PE/conv-hybrid variants, data, training,
  configs, and the numerical-equivalence + causality test suite.
- **`results/`** — the recorded numbers behind the tables above, and the figures.

## Design

The code is structured so that **attention types, positional encodings, and
architectural blocks swap independently** via small registries + Hydra configs:

| Axis | Variants | Swap with |
|---|---|---|
| Attention | vanilla, sliding-window, linear (kernelized), GQA/MQA | `attention=<name>` |
| Positional encoding | sinusoidal, RoPE, ALiBi, learned relative bias (T5-style, no buckets) | `pe=<name>` |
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
# Part 3 in full: every encoding, trained once and tested at three lengths
bash core_ml/scripts/sweep_pe.sh 1           # the argument is the seed

# Part 4: no conv / conv after every attention block / conv replacing layers 0 and 2
bash core_ml/scripts/train_hybrids.sh 1

# Baseline against best model on the held-out test split
bash core_ml/scripts/final_test.sh 1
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

`python core_ml/plot_results.py` redraws the figures from the recorded CSVs in `results/`.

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
