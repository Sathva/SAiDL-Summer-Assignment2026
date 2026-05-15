"""PE base class. PEs come in two flavours:
- Additive to embeddings (sinusoidal): override `apply_to_embeddings`.
- Modifies Q/K (RoPE) OR adds logit bias (ALiBi, Relative): override the matching method.

The attention modules check for these methods via hasattr().
"""
import torch
import torch.nn as nn


class PEBase(nn.Module):
    """Default no-op. Subclasses override one of the following methods."""

    def apply_to_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return x

    # def apply_to_qk(self, q, k) -> (q, k):  # RoPE-style
    # def bias(self, T, device) -> torch.Tensor:  # ALiBi / Relative style
