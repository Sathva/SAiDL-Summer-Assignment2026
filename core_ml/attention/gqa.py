"""Grouped Query Attention (GQA).

Multiple query heads share fewer KV heads. n_query_heads / n_kv_heads groups.
When n_kv_heads == 1 this is MQA; when n_kv_heads == n_query_heads this is MHA.

The gain is at generation time: the KV cache holds n_kv_heads heads rather than
n_query_heads, so it is smaller and less of it is read for every new token.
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

        d_kv = self.d_head * n_kv_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_kv, bias=False)
        self.v_proj = nn.Linear(d_model, d_kv, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, pe=None, cache=None):
        B, T, D = x.shape
        offset = cache.pos if cache is not None else 0
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        if pe is not None and hasattr(pe, "apply_to_qk"):
            q, k = pe.apply_to_qk(q, k, offset)
        if cache is not None:
            k, v = cache.append_kv(k, v)
        K = k.size(2)

        # Query heads in a group share one K/V head, so stack their queries along
        # the time dim. Repeating K/V to n_query_heads instead would copy the
        # whole cache for every token and undo the saving.
        q = q.reshape(B, self.n_kv_heads, -1, self.d_head)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits.reshape(B, self.n_heads, T, K)

        k_pos = torch.arange(K, device=x.device)
        bias = self.logit_bias(pe, k_pos[offset:], k_pos)
        if bias is not None:
            logits = logits + bias
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))

        attn = self.dropout(F.softmax(logits, dim=-1))
        out = attn.reshape(B, self.n_kv_heads, -1, K) @ v
        out = out.reshape(B, self.n_heads, T, self.d_head).transpose(1, 2).reshape(B, T, D)
        return self.out(out)
