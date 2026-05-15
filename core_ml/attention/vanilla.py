"""Vanilla multi-head softmax attention. The baseline."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from core_ml.attention.base import AttentionBase


class VanillaAttention(AttentionBase):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__(d_model, n_heads, dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, pe=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)               # each (B, T, H, Dh)
        q = q.transpose(1, 2)                      # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # PE hook: RoPE rotates q, k here. ALiBi adds bias to logits below.
        if pe is not None and hasattr(pe, "apply_to_qk"):
            q, k = pe.apply_to_qk(q, k)

        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, T, T)

        if pe is not None and hasattr(pe, "bias"):
            logits = logits + pe.bias(T, device=x.device)            # (1, H, T, T)

        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))

        attn = F.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v                                                # (B, H, T, Dh)
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out(out)
