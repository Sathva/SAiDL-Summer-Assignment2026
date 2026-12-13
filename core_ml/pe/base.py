"""PE base class. PEs come in two flavours:
- Additive to embeddings (sinusoidal): override `apply_to_embeddings`.
- Modifies Q/K (RoPE) OR adds logit bias (ALiBi, Relative): override the matching method.

The attention modules check for these methods via hasattr().
"""
import torch
import torch.nn as nn


class PEBase(nn.Module):
    """Default no-op. Subclasses override one of the following methods."""

    def apply_to_embeddings(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x

    # `offset` is the position of the first token; non-zero when generating with a cache.
    # def apply_to_qk(self, q, k, offset=0) -> (q, k):  # RoPE-style
    # def bias(self, q_pos, k_pos) -> (1, H, Q, K):  # ALiBi / Relative style
