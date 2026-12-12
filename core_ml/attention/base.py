"""Attention base class. All variants must implement this interface."""
from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class AttentionBase(nn.Module, ABC):
    """Abstract base for all attention variants.

    Every variant takes (B, T, D) input and returns (B, T, D) output.
    PE modules may be applied inside (RoPE) or as additive biases to logits (ALiBi).
    The `pe` argument lets the block pass its PE module through; variants that
    don't need it can ignore it.
    """

    # False for variants with no attention logits, which therefore cannot use a
    # bias-style PE (ALiBi, relative). GPT rejects that combination.
    supports_logit_bias = True

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model {d_model} not divisible by n_heads {n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout_p = dropout

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,           # (B, T, D)
        mask: torch.Tensor = None, # (T, T) causal mask, True = keep
        pe=None,                   # Optional PE module
    ) -> torch.Tensor:
        ...
