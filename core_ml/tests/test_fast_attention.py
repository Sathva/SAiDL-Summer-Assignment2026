"""Block-local sliding window and generation cache: both are optimisations, so
each must match the slow version it replaces.

Run from the repo root:  pytest core_ml/tests -q
"""
import pytest
import torch

from core_ml.attention.gqa import GroupedQueryAttention
from core_ml.attention.sliding_window import SlidingWindowAttention
from core_ml.attention.vanilla import VanillaAttention
from core_ml.models import GPT
from core_ml.pe import build_pe
from core_ml.tests.test_model import ATTENTION, BASE, HYBRID, INTERLEAVED, PES, VALID, VOCAB

D, H = 32, 4


def _pe(name):
    kwargs = {"rope": dict(d_head=D // H), "sinusoidal": dict(d_model=D)}
    pe = build_pe(name, **kwargs.get(name, dict(n_heads=H)))
    if name == "relative":                      # starts at zero, which would test nothing
        torch.nn.init.normal_(pe.bias_table)
    return pe


def _model(attention, pe, cfg=BASE):
    torch.manual_seed(0)
    model = GPT(cfg, ATTENTION[attention], dict(name=pe)).eval()
    if pe == "relative":
        torch.nn.init.normal_(model.pe.bias_table)
    return model


@pytest.mark.parametrize("pe_name", PES)
@pytest.mark.parametrize("T,window", [(24, 8), (25, 8), (31, 8), (9, 8), (20, 1), (16, 15), (8, 8)])
def test_sliding_window_matches_masked_full_attention(T, window, pe_name):
    """Same outputs and gradients as full T x T attention with a banded mask."""
    torch.manual_seed(0)
    fast = SlidingWindowAttention(D, H, window_size=window)
    slow = VanillaAttention(D, H)
    slow.load_state_dict(fast.state_dict())
    pe = _pe(pe_name)
    x = torch.randn(2, T, D)
    pos = torch.arange(T)
    banded = (pos[:, None] >= pos[None]) & (pos[:, None] - pos[None] < window)

    out_fast, out_slow = fast(x, pe=pe), slow(x, mask=banded, pe=pe)
    assert torch.allclose(out_fast, out_slow, atol=1e-5)
    out_fast.square().sum().backward()
    out_slow.square().sum().backward()
    assert torch.allclose(fast.qkv.weight.grad, slow.qkv.weight.grad, rtol=1e-4, atol=1e-3)


def _bytes_saved_for_backward(attn, x, mask):
    sizes = {}

    def pack(t):
        storage = t.untyped_storage()
        sizes[storage.data_ptr()] = (storage.nbytes(), t)     # keep t so the pointer stays unique
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        attn(x, mask=mask)
    return sum(n for n, _ in sizes.values())


def test_sliding_window_memory_is_linear_in_context():
    def cost(attn, T):
        mask = torch.ones(T, T, dtype=torch.bool).tril() if attn.uses_mask else None
        return _bytes_saved_for_backward(attn, torch.randn(1, T, D), mask)

    sliding, vanilla = SlidingWindowAttention(D, H, window_size=32), VanillaAttention(D, H)
    assert cost(sliding, 1024) < 2.2 * cost(sliding, 512)     # linear: 2x
    assert cost(vanilla, 1024) > 3.5 * cost(vanilla, 512)     # quadratic: 4x
    assert cost(sliding, 1024) < cost(vanilla, 1024) / 5


@pytest.mark.parametrize("model_cfg", [BASE, HYBRID, INTERLEAVED],
                         ids=["baseline", "hybrid", "interleaved"])
@pytest.mark.parametrize("attention,pe", VALID)
@torch.no_grad()
def test_cached_logits_match_full_forward(attention, pe, model_cfg):
    """Feed a prompt, then chunks of 1 and 3 tokens. Covers prompts shorter and
    longer than the window (8) and the conv kernel (7)."""
    model = _model(attention, pe, model_cfg)
    ids = torch.randint(0, VOCAB, (2, 40))
    full = model(ids)[0]
    for prompt in (3, 19):
        cache = model.init_cache(40)
        pieces, start = [], 0
        for size in [prompt, 1, 1, 3] + [1] * (40 - prompt - 5):
            pieces.append(model(ids[:, start:start + size], cache=cache)[0])
            start += size
        assert start == 40
        assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-4)


@pytest.mark.parametrize("attention,pe", VALID)
def test_generate_is_the_same_with_and_without_cache(attention, pe):
    model = _model(attention, pe).train()
    prompt = torch.randint(0, VOCAB, (2, 5))
    fast = model.generate(prompt, 20, temperature=0)
    slow = model.generate(prompt, 20, temperature=0, use_cache=False)
    assert fast.shape == (2, 25) and torch.equal(fast[:, :5], prompt)
    assert torch.equal(fast, slow)
    assert model.training                       # left as it was found


@torch.no_grad()
def test_cache_sizes():
    def size(attention, context):
        model = _model(attention, "rope")
        cache = model.init_cache(context)
        model(torch.randint(0, VOCAB, (1, context)), cache=cache)
        return sum(layer["attn"].num_bytes() for layer in cache)

    assert size("gqa", 64) == size("vanilla", 64) / 2         # 2 of 4 KV heads
    assert size("vanilla", 128) == 2 * size("vanilla", 64)
    assert size("sliding_window", 128) == size("sliding_window", 64)
    assert size("linear", 128) == size("linear", 64)


@torch.no_grad()
def test_cache_overflow_is_an_error():
    model = _model("gqa", "rope")
    with pytest.raises(ValueError, match="cache holds 8 tokens"):
        model(torch.randint(0, VOCAB, (1, 9)), cache=model.init_cache(8))


@torch.no_grad()
def test_gqa_matches_explicitly_repeated_kv_heads():
    """GQA is vanilla attention whose K/V heads are repeated within each group."""
    torch.manual_seed(0)
    gqa = GroupedQueryAttention(D, n_query_heads=H, n_kv_heads=2).eval()
    vanilla = VanillaAttention(D, H).eval()
    Dh = D // H

    def repeat(weight):
        return weight.reshape(2, Dh, D).repeat_interleave(H // 2, dim=0).reshape(D, D)

    vanilla.qkv.weight.copy_(torch.cat([gqa.q_proj.weight, repeat(gqa.k_proj.weight),
                                        repeat(gqa.v_proj.weight)]))
    vanilla.out.weight.copy_(gqa.out.weight)
    x, mask = torch.randn(2, 12, D), torch.ones(12, 12, dtype=torch.bool).tril()
    for name in PES:
        pe = _pe(name)
        assert torch.allclose(gqa(x, mask=mask, pe=pe), vanilla(x, mask=mask, pe=pe), atol=1e-5)
