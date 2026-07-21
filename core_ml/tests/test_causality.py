"""Causality tests for every attention variant.

A decoder-only LM is only valid if position t cannot see positions > t.
We check this directly: perturbing the *last* input token must leave the
outputs at all earlier positions unchanged. This catches mask bugs (vanilla,
sliding-window, GQA) and cumsum-direction bugs (linear attention) that a
perplexity number alone would hide.

Note on how causality is enforced: `vanilla` and `gqa` are masked operators --
they become causal only when the block hands them the causal mask (which
``GPT`` always does). `sliding_window` builds its own banded causal mask and
`linear` is causal by construction (a left-to-right cumsum), so both ignore a
missing mask. We therefore feed the causal mask exactly as ``GPT`` does.

Run from the repo root:  pytest core_ml/tests -q
"""
import pytest
import torch

from core_ml.attention.vanilla import VanillaAttention
from core_ml.attention.sliding_window import SlidingWindowAttention
from core_ml.attention.linear import LinearAttention
from core_ml.attention.gqa import GroupedQueryAttention


B, T, D, H = 2, 16, 32, 4


def _causal_mask(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def _build(name):
    if name == "vanilla":
        return VanillaAttention(D, H, dropout=0.0)
    if name == "sliding_window":
        return SlidingWindowAttention(D, H, dropout=0.0, window_size=8)
    if name == "linear":
        return LinearAttention(D, H, dropout=0.0)
    if name == "gqa":
        return GroupedQueryAttention(D, n_query_heads=H, n_kv_heads=2, dropout=0.0)
    raise ValueError(name)


@pytest.mark.parametrize("name", ["vanilla", "sliding_window", "linear", "gqa"])
@torch.no_grad()
def test_future_tokens_do_not_leak(name):
    """Changing token T-1 must not change outputs at positions 0..T-2."""
    torch.manual_seed(0)
    attn = _build(name).eval()

    x = torch.randn(B, T, D)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(B, D)  # perturb only the final position

    mask = _causal_mask(T)             # fed exactly as GPT feeds it
    out1 = attn(x, mask=mask)
    out2 = attn(x2, mask=mask)

    # Earlier positions must be identical; the last position may differ.
    assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-5), (
        f"{name}: future token leaked into earlier positions"
    )


@pytest.mark.parametrize("name", ["vanilla", "sliding_window", "linear", "gqa"])
@torch.no_grad()
def test_output_shape_and_finiteness(name):
    torch.manual_seed(0)
    attn = _build(name).eval()
    out = attn(torch.randn(B, T, D), mask=_causal_mask(T))
    assert out.shape == (B, T, D)
    assert torch.isfinite(out).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
