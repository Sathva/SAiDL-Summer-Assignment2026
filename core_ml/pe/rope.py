"""Rotary Positional Embedding (RoPE).

Cleanest reference: nanoGPT's implementation, ~15 lines.
The math (RoFormer 3.1-3.4): treat consecutive dim pairs (2i, 2i+1) as a complex
number, rotate by angle theta_i * position. Equivalent in real arithmetic to
multiplying by a 2x2 rotation matrix per pair.

TODO Day 7: implement.
"""
import torch
from core_ml.pe.base import PEBase


class RotaryPositionalEmbedding(PEBase):
    def __init__(self, d_head: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        assert d_head % 2 == 0, "RoPE requires even d_head"
        self.d_head = d_head
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        t = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", t, inv_freq)              # (T, Dh/2)
        cos = freqs.cos()
        sin = freqs.sin()
        # Stored as (1, 1, T, Dh/2) for broadcasting with (B, H, T, Dh).
        self.register_buffer("cos", cos[None, None, :, :], persistent=False)
        self.register_buffer("sin", sin[None, None, :, :], persistent=False)

    @staticmethod
    def _rotate_half(x):
        # Split into even/odd along last dim, rotate.
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out = torch.stack((-x2, x1), dim=-1)
        return out.flatten(-2)

    def apply_to_qk(self, q, k, offset: int = 0):
        # offset: position of the first token, non-zero when generating with a cache.
        end = offset + q.size(-2)
        # Interleave cos/sin to match full Dh.
        cos = self.cos[:, :, offset:end, :].repeat_interleave(2, dim=-1)
        sin = self.sin[:, :, offset:end, :].repeat_interleave(2, dim=-1)
        q = (q * cos) + (self._rotate_half(q) * sin)
        k = (k * cos) + (self._rotate_half(k) * sin)
        return q, k
