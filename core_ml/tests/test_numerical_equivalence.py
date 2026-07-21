"""Numerical-equivalence tests: each attention variant must reduce *exactly* to
vanilla multi-head softmax attention in the limit where it is defined to.

These are the tests referenced in the report/README: before trusting any
perplexity/throughput number, we confirm that every variant is a faithful
generalisation of the baseline rather than a subtly different operator.

    - Sliding window with window >= seq_len  ==  vanilla causal attention.
    - GQA with n_kv_heads == n_query_heads    ==  vanilla multi-head attention.
    - RoPE preserves norms and encodes purely *relative* position (Toeplitz
      Gram matrix), which is the numerical property RoFormer claims.

Run from the repo root:  pytest core_ml/tests -q
"""
import math

import pytest
import torch

from core_ml.attention.vanilla import VanillaAttention
from core_ml.attention.sliding_window import SlidingWindowAttention
from core_ml.attention.gqa import GroupedQueryAttention
from core_ml.pe.rope import RotaryPositionalEmbedding


ATOL = 1e-5
RTOL = 1e-5


def _causal_mask(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def _copy_weights(src, dst):
    """Copy qkv/out projection weights from one VanillaAttention into another."""
    dst.qkv.weight.data.copy_(src.qkv.weight.data)
    dst.out.weight.data.copy_(src.out.weight.data)


@torch.no_grad()
def test_sliding_window_equals_vanilla_when_window_covers_sequence():
    """With window_size >= T the banded mask *is* the causal mask, so the
    sliding-window output must match vanilla attention to floating point."""
    torch.manual_seed(0)
    B, T, D, H = 2, 16, 32, 4
    x = torch.randn(B, T, D)

    sw = SlidingWindowAttention(D, H, dropout=0.0, window_size=T + 8).eval()
    vanilla = VanillaAttention(D, H, dropout=0.0).eval()
    _copy_weights(sw, vanilla)  # SlidingWindowAttention subclasses VanillaAttention

    out_sw = sw(x)                              # builds window mask internally
    out_vanilla = vanilla(x, mask=_causal_mask(T))

    assert torch.allclose(out_sw, out_vanilla, atol=ATOL, rtol=RTOL)


@torch.no_grad()
def test_sliding_window_differs_when_window_is_narrow():
    """Sanity: a genuinely narrow window must NOT match full attention,
    otherwise the equivalence test above would be vacuous."""
    torch.manual_seed(0)
    B, T, D, H = 2, 16, 32, 4
    x = torch.randn(B, T, D)

    sw = SlidingWindowAttention(D, H, dropout=0.0, window_size=4).eval()
    vanilla = VanillaAttention(D, H, dropout=0.0).eval()
    _copy_weights(sw, vanilla)

    out_sw = sw(x)
    out_vanilla = vanilla(x, mask=_causal_mask(T))
    assert not torch.allclose(out_sw, out_vanilla, atol=1e-3)


@torch.no_grad()
def test_gqa_equals_vanilla_when_kv_heads_equal_query_heads():
    """GQA with n_kv_heads == n_query_heads has group size 1, so its
    repeat_interleave is a no-op and it computes standard multi-head attention.
    We build a VanillaAttention whose fused qkv weight stacks GQA's separate
    q/k/v projections and check the two produce identical outputs."""
    torch.manual_seed(0)
    B, T, D, H = 2, 12, 32, 4
    x = torch.randn(B, T, D)

    gqa = GroupedQueryAttention(D, n_query_heads=H, n_kv_heads=H, dropout=0.0).eval()
    vanilla = VanillaAttention(D, H, dropout=0.0).eval()

    # VanillaAttention.qkv produces [q; k; v] stacked along the output dim.
    fused = torch.cat(
        [gqa.q_proj.weight.data, gqa.k_proj.weight.data, gqa.v_proj.weight.data],
        dim=0,
    )
    vanilla.qkv.weight.data.copy_(fused)
    vanilla.out.weight.data.copy_(gqa.out.weight.data)

    mask = _causal_mask(T)
    out_gqa = gqa(x, mask=mask)
    out_vanilla = vanilla(x, mask=mask)

    assert torch.allclose(out_gqa, out_vanilla, atol=ATOL, rtol=RTOL)


@torch.no_grad()
def test_mqa_is_gqa_with_single_kv_head():
    """MQA (n_kv_heads == 1) must run and preserve shape; it is the opposite
    extreme of the GQA family from MHA."""
    torch.manual_seed(0)
    B, T, D, H = 2, 12, 32, 4
    x = torch.randn(B, T, D)
    mqa = GroupedQueryAttention(D, n_query_heads=H, n_kv_heads=1, dropout=0.0).eval()
    out = mqa(x, mask=_causal_mask(T))
    assert out.shape == (B, T, D)
    assert torch.isfinite(out).all()


@torch.no_grad()
def test_rope_preserves_norm():
    """A rotation is orthogonal, so RoPE must preserve the per-token norm of q/k."""
    torch.manual_seed(0)
    B, H, T, Dh = 2, 4, 20, 16
    q = torch.randn(B, H, T, Dh)
    k = torch.randn(B, H, T, Dh)
    rope = RotaryPositionalEmbedding(d_head=Dh, max_seq_len=64)

    q_rot, k_rot = rope.apply_to_qk(q, k)
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=ATOL)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=ATOL)


@torch.no_grad()
def test_rope_encodes_relative_position():
    """RoFormer's central claim: <R_m q, R_n k> depends only on (m - n).
    With position-independent base vectors, the Gram matrix of rotated q/k is
    Toeplitz (constant along each diagonal)."""
    torch.manual_seed(0)
    T, Dh = 24, 16
    # Same base q/k vector at every position, so any variation in the Gram
    # matrix is due to the rotation (i.e. position) alone.
    q0 = torch.randn(Dh)
    k0 = torch.randn(Dh)
    q = q0.view(1, 1, 1, Dh).expand(1, 1, T, Dh).contiguous()
    k = k0.view(1, 1, 1, Dh).expand(1, 1, T, Dh).contiguous()

    rope = RotaryPositionalEmbedding(d_head=Dh, max_seq_len=64)
    q_rot, k_rot = rope.apply_to_qk(q, k)
    gram = (q_rot[0, 0] @ k_rot[0, 0].transpose(-2, -1))  # (T, T), gram[i, j] = <R_i q0, R_j k0>

    # Every diagonal (constant i - j) must hold a single value.
    for offset in range(-(T - 1), T):
        diag = torch.diagonal(gram, offset=offset)
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-4), (
            f"RoPE Gram matrix not Toeplitz at offset {offset}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
