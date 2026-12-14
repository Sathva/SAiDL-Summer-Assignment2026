# Core ML — Long-Context Transformer Study

Modular Transformer for WikiText-2 with swappable attention variants, positional
encodings, and conv hybrids.

## Layout

```
core_ml/
├── train.py            Main entry: python core_ml/train.py +experiment=<name>
├── eval.py             Eval-only entry for Part 3 extrapolation
├── benchmark_generation.py  Generation speed and cache size per attention variant
├── collect_results.py  Gather every run's summary.json into results/results.csv
├── plot_results.py     Draw the README figures from results/
├── attention/          AttentionBase + variants (vanilla, sliding_window, linear, gqa)
├── pe/                 PEBase + variants (sinusoidal, rope, alibi, relative)
├── models/             GPT, TransformerBlock, conv hybrids (ConvAttnBlock, ConvBlock)
├── data/               WikiText-2 loader + tokenizer
├── train/              Trainer, optimizer, metrics, equal-token-budget helper
├── tests/              Numerical-equivalence + causality tests (pytest)
├── configs/            Hydra configs (model/, attention/, pe/, optim/, experiment/)
└── scripts/            Shell entrypoints for each Part's sweep
```

## How to add a new attention variant

1. Create `attention/my_attn.py`, subclass `AttentionBase`.
2. Add it to `attention/__init__.py` `REGISTRY`.
3. Support generation: when given a `cache` (see `attention/cache.py`), process only the
   new tokens and advance `cache.pos`. Add the variant to `ATTENTION` in
   `tests/test_model.py` so that causality and caching are tested.
4. Create `configs/attention/my_attn.yaml` with at minimum `name: my_attn`.
5. Run: `python core_ml/train.py attention=my_attn experiment_name=test_my_attn`.

Adding a PE follows the same pattern under `pe/`.

## Parts

| Part | Script |
|---|---|
| 1 Baseline | `scripts/train_baseline.sh` |
| 2 Attention variants | `scripts/sweep_attention.sh` |
| 3 Positional encodings | `scripts/sweep_pe.sh` |
| 4 Conv hybrids | `scripts/train_hybrids.sh` |
| 5 Logging table | `python core_ml/collect_results.py` |
| Final test-split comparison | `scripts/final_test.sh` |

## Numerical-equivalence tests

Every variant is verified against vanilla attention *before* its perplexity /
throughput numbers are trusted. Run from the repo root:

```bash
pytest core_ml/tests -q
```

What is checked (`tests/test_numerical_equivalence.py`, `tests/test_causality.py`):

- **Sliding-window → vanilla:** with `window_size ≥ T` the banded mask *is* the
  causal mask, so outputs match vanilla to floating point (and a narrow window
  provably does *not*, so the test isn't vacuous).
- **GQA → vanilla MHA:** with `n_kv_heads == n_query_heads` the group size is 1;
  a VanillaAttention whose fused QKV stacks GQA's separate projections produces
  identical output. MQA (`n_kv_heads == 1`) is exercised as the other extreme.
- **RoPE:** rotations preserve per-token norms, and `⟨R_m q, R_n k⟩` depends only
  on `m − n` (the rotated Gram matrix is Toeplitz) — RoFormer's relative-position claim.
- **Causality:** for every variant, perturbing the last token leaves all earlier
  outputs unchanged (fed the causal mask exactly as `GPT` feeds it).

`tests/test_model.py` and `tests/test_pipeline.py` cover the assembled model and the
entry points: whole-model causality for each attention/PE/block combination, both conv
hybrids being wired in, float16 safety of linear attention, rejection of logit-bias PEs
with linear attention, per-run checkpoints, eval reloading, and peak-memory resets.

`tests/test_fast_attention.py` checks the two optimisations against the slow versions
they replace: the block-local sliding window against a banded T x T mask, and cached
generation against a full forward pass. It also checks that the window's memory grows
linearly with context, and the relative cache sizes.

## Equal-token-budget

`batch_size` is derived at runtime as `tokens_per_batch // context_length`
(see `train/trainer.py::derive_batch_size`). With `max_steps` fixed, every run —
at any context length — trains on the same total number of tokens, so
context-length comparisons are controlled rather than confounded by token count.
