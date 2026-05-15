"""Grouped Query Attention (GQA).

Multiple query heads share fewer KV heads. n_query_heads / n_kv_heads groups.
When n_kv_heads == 1 this is MQA; when n_kv_heads == n_query_heads this is MHA.

TODO Day 5: complete.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from core_ml.attention.base import AttentionBase


class GroupedQueryAttention(AttentionBase):
    def __init__(self, d_model, n_query_heads, n_kv_heads, dropout=0.0):
        super().__init__(d_model, n_query_heads, dropout)
        assert n_query_heads % n_kv_heads == 0, "n_query_heads must be divisible by n_kv_heads"
        self.n_kv_heads = n_kv_heads
        self.n_q_per_kv = n_query_heads // n_kv_heads

        d_kv = self.d_head * n_kv_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_kv, bias=False)
        self.v_proj = nn.Linear(d_model, d_kv, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, pe=None):
        B, T, D = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        if pe is not None and hasattr(pe, "apply_to_qk"):
            q, k = pe.apply_to_qk(q, k)

        # Repeat K/V to match Q heads
        k = k.repeat_interleave(self.n_q_per_kv, dim=1)
        v = v.repeat_interleave(self.n_q_per_kv, dim=1)

        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        if pe is not None and hasattr(pe, "bias"):
            logits = logits + pe.bias(T, device=x.device)

        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))

        attn = F.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(out)
