"""Per-module state for token-by-token generation.

What is stored depends on the variant, and that is the point of comparing them:
  vanilla          keys/values of every past token, all heads       grows with context
  gqa              the same, but only n_kv_heads heads              grows, n_kv/n_q as large
  sliding_window   keys/values of the last window_size - 1 tokens   bounded
  linear           two running sums                                 constant
"""
import torch


class LayerCache:
    def __init__(self, max_len: int):
        self.max_len = max_len
        self.pos = 0                 # tokens processed so far
        self.tensors = {}

    def append_kv(self, k, v):
        """Store new (B, H, T, Dh) keys/values; return all of them so far.

        The buffer is allocated once at max_len: growing it by concatenation
        would copy the whole cache for every generated token."""
        end = self.pos + k.size(2)
        if end > self.max_len:
            raise ValueError(f"cache holds {self.max_len} tokens, got {end}")
        if not self.tensors:
            shape = (k.size(0), k.size(1), self.max_len, k.size(3))
            self.tensors = {"k": k.new_empty(shape), "v": v.new_empty(shape)}
        self.tensors["k"][:, :, self.pos:end] = k
        self.tensors["v"][:, :, self.pos:end] = v
        self.pos = end
        return self.tensors["k"][:, :, :end], self.tensors["v"][:, :, :end]

    def num_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors.values())
