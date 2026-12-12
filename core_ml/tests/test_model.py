"""Whole-model tests: GPT assembled from each attention / PE / block choice.

Run from the repo root:  pytest core_ml/tests -q
"""
import pytest
import torch

from core_ml.attention.linear import LinearAttention
from core_ml.models import GPT, ConvAttnBlock


VOCAB = 50
BASE = dict(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0, vocab_size=VOCAB)
HYBRID = dict(BASE, use_conv_module=True, conv_kernel_size=7)
ATTENTION = {
    "vanilla": dict(name="vanilla"),
    "sliding_window": dict(name="sliding_window", window_size=8),
    "linear": dict(name="linear"),
    "gqa": dict(name="gqa", n_query_heads=4, n_kv_heads=2),
}
PES = ["sinusoidal", "rope", "alibi", "relative"]
LOGIT_BIAS_PES = ["alibi", "relative"]
VALID = [(a, p) for a in ATTENTION for p in PES
         if not (a == "linear" and p in LOGIT_BIAS_PES)]


@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("model_cfg", [BASE, HYBRID], ids=["baseline", "hybrid"])
@pytest.mark.parametrize("attention,pe", VALID)
@torch.no_grad()
def test_model_is_causal(attention, pe, model_cfg, training):
    """Train mode matters: BatchNorm, for example, only leaks while training."""
    torch.manual_seed(0)
    model = GPT(model_cfg, ATTENTION[attention], dict(name=pe)).train(training)
    T, cut = 24, 12
    a = torch.randint(0, VOCAB, (2, T))
    b = a.clone()
    b[:, cut:] = (b[:, cut:] + 1) % VOCAB

    out_a, out_b = model(a)[0], model(b)[0]
    assert torch.allclose(out_a[:, :cut], out_b[:, :cut], atol=1e-5)
    assert not torch.allclose(out_a[:, cut:], out_b[:, cut:], atol=1e-3)


def test_hybrid_config_builds_conv_blocks():
    pe = dict(name="rope")
    base = GPT(BASE, ATTENTION["gqa"], pe)
    hybrid = GPT(HYBRID, ATTENTION["gqa"], pe)
    assert all(isinstance(b, ConvAttnBlock) for b in hybrid.blocks)
    assert all(b.conv.dw.kernel_size == (7,) for b in hybrid.blocks)
    assert hybrid.num_params() > base.num_params()


@pytest.mark.parametrize("pe", LOGIT_BIAS_PES)
def test_linear_attention_rejects_logit_bias_pe(pe):
    with pytest.raises(ValueError, match="no logits to bias"):
        GPT(BASE, ATTENTION["linear"], dict(name=pe))


@torch.no_grad()
def test_linear_attention_does_not_overflow_in_float16():
    """With d_head=64 the normaliser exceeds the float16 maximum near T=1000."""
    torch.manual_seed(0)
    attn = LinearAttention(64, 1).eval()
    x = torch.randn(1, 2048, 64)
    full = attn(x)
    with torch.autocast("cpu", dtype=torch.float16):
        half = attn(x)
    assert half.dtype == torch.float16  # autocast really was active
    assert torch.allclose(half.float(), full, atol=1e-2)
