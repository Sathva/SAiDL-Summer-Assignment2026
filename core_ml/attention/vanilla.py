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

    def project(self, x, pe, offset):
        """q, k, v as (B, H, T, Dh), with RoPE applied if that is the PE."""
        B, T, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if pe is not None and hasattr(pe, "apply_to_qk"):
            q, k = pe.apply_to_qk(q, k, offset)
        return q, k, v

    def attend(self, q, k, v, mask=None, bias=None):
        """Softmax attention over the last two dims; leading dims are batch dims."""
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if bias is not None:
            logits = logits + bias
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        return self.dropout(F.softmax(logits, dim=-1)) @ v

    def merge_heads(self, out):
        B, _, T, _ = out.shape
        return self.out(out.transpose(1, 2).reshape(B, T, self.d_model))

    def forward(self, x, mask=None, pe=None, cache=None):
        offset = cache.pos if cache is not None else 0
        q, k, v = self.project(x, pe, offset)
        if cache is not None:
            k, v = cache.append_kv(k, v)
        k_pos = torch.arange(k.size(2), device=x.device)
        bias = self.logit_bias(pe, k_pos[offset:], k_pos)
        return self.merge_heads(self.attend(q, k, v, mask, bias))
