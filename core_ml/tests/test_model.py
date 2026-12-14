"""Whole-model tests: GPT assembled from each attention / PE / block choice.

Run from the repo root:  pytest core_ml/tests -q
"""
import math

import pytest
import torch

from core_ml.attention.linear import LinearAttention
from core_ml.models import GPT, ConvAttnBlock, ConvBlock, TransformerBlock


VOCAB = 50
BASE = dict(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0, vocab_size=VOCAB)
HYBRID = dict(BASE, use_conv_module=True, conv_kernel_size=7)
# Conv first: the model must not rely on layer 0 having attention.
INTERLEAVED = dict(BASE, conv_layers=[0], conv_kernel_size=7)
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
@pytest.mark.parametrize("model_cfg", [BASE, HYBRID, INTERLEAVED],
                         ids=["baseline", "hybrid", "interleaved"])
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


def test_interleaved_config_replaces_only_the_listed_layers():
    cfg = dict(INTERLEAVED, n_layers=4, conv_layers=[0, 2])
    model = GPT(cfg, ATTENTION["sliding_window"], dict(name="alibi"))
    assert [type(b) for b in model.blocks] == [ConvBlock, TransformerBlock] * 2
    assert not any("attn" in name for name, _ in model.blocks[0].named_parameters())
    assert all(b.conv.dw.kernel_size == (7,) for b in (model.blocks[0], model.blocks[2]))

    model(torch.randint(0, VOCAB, (2, 12)), targets=torch.randint(0, VOCAB, (2, 12)))[1].backward()
    assert all(p.grad is not None and p.grad.any() for p in model.parameters())


@pytest.mark.parametrize("change,message", [
    (dict(conv_layers=[0, 1]), "at least one attention layer"),
    (dict(conv_layers=[2]), "layers are 0..1"),
    (dict(use_conv_module=True), "not both"),
])
def test_invalid_conv_layers_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        GPT(dict(INTERLEAVED, **change), ATTENTION["vanilla"], dict(name="rope"))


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


@torch.no_grad()
def test_sinusoidal_scales_embeddings_by_sqrt_d_model():
    """x * sqrt(d_model) + PE, as in section 3.4 of Attention Is All You Need."""
    pe = GPT(BASE, ATTENTION["vanilla"], dict(name="sinusoidal")).pe
    x = torch.randn(2, 10, BASE["d_model"])
    position = pe.apply_to_embeddings(torch.zeros_like(x))
    assert torch.allclose(pe.apply_to_embeddings(x) - position,
                          x * math.sqrt(BASE["d_model"]), atol=1e-5)


@pytest.mark.parametrize("pe", PES)
@torch.no_grad()
def test_position_signal_does_not_drown_tokens(pe):
    """At the real model width, whatever a PE adds to the embeddings must be
    comparable in size to the token signal it is added to."""
    torch.manual_seed(0)
    cfg = dict(BASE, n_layers=1, d_model=256, vocab_size=1000)
    model = GPT(cfg, ATTENTION["vanilla"], dict(name=pe))
    emb = model.tok_emb(torch.randint(0, 1000, (1, 64)))
    position = model.pe.apply_to_embeddings(torch.zeros_like(emb))
    token = model.pe.apply_to_embeddings(emb) - position
    assert position.norm(dim=-1).mean() < 4 * token.norm(dim=-1).mean()
