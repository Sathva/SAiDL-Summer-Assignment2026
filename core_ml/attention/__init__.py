"""Attention registry. Add new variants here."""
from core_ml.attention.base import AttentionBase
from core_ml.attention.vanilla import VanillaAttention
from core_ml.attention.sliding_window import SlidingWindowAttention
from core_ml.attention.linear import LinearAttention
from core_ml.attention.gqa import GroupedQueryAttention

REGISTRY = {
    "vanilla": VanillaAttention,
    "sliding_window": SlidingWindowAttention,
    "linear": LinearAttention,
    "gqa": GroupedQueryAttention,
}


def build_attention(name: str, **kwargs) -> AttentionBase:
    if name not in REGISTRY:
        raise KeyError(f"Unknown attention '{name}'. Known: {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = ["AttentionBase", "REGISTRY", "build_attention"]
