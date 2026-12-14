"""Learned relative position bias: one scalar per (head, distance), added to the
attention logits and shared by all layers. Distances are clipped at max_distance.

This is the T5 form of the idea without its distance buckets. Shaw et al. (2018),
who introduced relative positions, learn vectors added to the keys and values.

The table needs its own learning rate; see train/optim.py.
"""
import torch
import torch.nn as nn
from core_ml.pe.base import PEBase


class RelativePE(PEBase):
    def __init__(self, n_heads: int, max_distance: int = 128):
        super().__init__()
        self.n_heads = n_heads
        self.max_distance = max_distance
        # Learned: one scalar per (head, relative_distance). Clipped distances.
        # Range of distances: [-max_distance, max_distance], total 2*max_distance + 1.
        self.bias_table = nn.Parameter(torch.zeros(n_heads, 2 * max_distance + 1))

    def bias(self, q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
        """(1, H, Q, K) bias for queries and keys at the given positions."""
        rel = (k_pos[None, :] - q_pos[:, None]).clamp(-self.max_distance, self.max_distance)
        idx = rel + self.max_distance                        # (Q, K), range [0, 2*max_distance]
        return self.bias_table[:, idx].unsqueeze(0)
