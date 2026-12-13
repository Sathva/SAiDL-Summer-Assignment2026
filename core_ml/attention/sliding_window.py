"""Sliding window (local) causal attention in O(T * W) time and memory.

Each token attends to itself and the window_size - 1 tokens before it. The
sequence is cut into blocks of W = window_size tokens; every token a block can
see lies in that block or the one before, so each block computes W x 2W logits:

    vanilla   T * T  logits per head
    here      T * 2W logits per head     (T/2W times fewer: 4x at T=1024, W=128)

Masking a full T x T matrix gives the same output with none of the savings. That
version is the reference in tests/test_fast_attention.py.
"""
import torch
import torch.nn.functional as F

from core_ml.attention.vanilla import VanillaAttention


class SlidingWindowAttention(VanillaAttention):
    uses_mask = False

    def __init__(self, d_model, n_heads, dropout=0.0, window_size: int = 128):
        super().__init__(d_model, n_heads, dropout)
        assert window_size >= 1
        self.window_size = window_size

    def window_mask(self, q_pos, k_pos):
        """(Q, K) bool, True where the key is in the query's causal window."""
        distance = q_pos[:, None] - k_pos[None, :]
        return (distance >= 0) & (distance < self.window_size)

    def forward(self, x, mask=None, pe=None, cache=None):
        T, offset = x.size(1), cache.pos if cache is not None else 0
        q, k, v = self.project(x, pe, offset)

        if offset > 0:                         # continuing from a cache
            k = torch.cat([cache.tensors["k"], k], dim=2)
            v = torch.cat([cache.tensors["v"], v], dim=2)
        if offset > 0 or T <= self.window_size:
            end = offset + T
            q_pos = torch.arange(offset, end, device=x.device)
            k_pos = torch.arange(end - k.size(2), end, device=x.device)
            out = self.attend(q, k, v, self.window_mask(q_pos, k_pos),
                              self.logit_bias(pe, q_pos, k_pos))
        else:
            out = self.attend_in_blocks(q, k, v, pe)

        if cache is not None:
            # Older tokens can never be seen again. clone() so the cache does not
            # keep the whole sequence alive through a view.
            start = max(0, k.size(2) - (self.window_size - 1))
            cache.tensors = {"k": k[:, :, start:].clone(), "v": v[:, :, start:].clone()}
            cache.pos += T
        return self.merge_heads(out)

    def attend_in_blocks(self, q, k, v, pe):
        B, H, T, Dh = q.shape
        W = self.window_size
        pad = -T % W
        n_blocks = (T + pad) // W

        q = F.pad(q, (0, 0, 0, pad)).reshape(B, H, n_blocks, W, Dh)
        # One empty block on the left, so the first block has a predecessor too.
        # unfold gives (B, H, n_blocks, Dh, 2W).
        k = F.pad(k, (0, 0, W, pad)).unfold(2, 2 * W, W).transpose(-1, -2)
        v = F.pad(v, (0, 0, W, pad)).unfold(2, 2 * W, W).transpose(-1, -2)

        # Relative positions are the same in every block.
        q_pos = torch.arange(W, device=q.device)
        k_pos = torch.arange(-W, W, device=q.device)
        mask = self.window_mask(q_pos, k_pos).repeat(n_blocks, 1, 1)
        mask[0, :, :W] = False                 # the empty block
        bias = self.logit_bias(pe, q_pos, k_pos)
        if bias is not None:
            bias = bias.unsqueeze(2)           # (1, H, 1, W, 2W)

        out = self.attend(q, k, v, mask, bias)
        return out.reshape(B, H, T + pad, Dh)[:, :, :T]
