"""ALiBi: Attention with Linear Biases. Press et al.

Bias attention logits by -m * |i - j| where m is a per-head slope from a fixed
geometric sequence (2^{-8/n_heads}). Zero learned parameters. Extrapolates
naturally to longer sequences because the bias is defined for any relative
distance.

TODO Day 7: implement.
"""
import torch
from core_ml.pe.base import PEBase


class ALiBi(PEBase):
    def __init__(self, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        slopes = self._get_slopes(n_heads)
        self.register_buffer("slopes", slopes, persistent=False)

    @staticmethod
    def _get_slopes(n_heads):
        # Geometric sequence as in the paper. Handles non-power-of-2 heads gracefully.
        def _power_of_2(n):
            start = 2 ** (-(2 ** -(torch.log2(torch.tensor(n)).item() - 3)))
            return torch.tensor([start * (start ** i) for i in range(n)])

        if (n_heads & (n_heads - 1)) == 0:
            return _power_of_2(n_heads)
        # Mix two power-of-2 sequences for non-power-of-2 case.
        closest = 2 ** (n_heads.bit_length() - 1)
        return torch.cat([
            _power_of_2(closest),
            _power_of_2(2 * closest)[0::2][: n_heads - closest],
        ])

    def bias(self, T: int, device) -> torch.Tensor:
        # Returns (1, H, T, T) bias to be added to logits.
        i = torch.arange(T, device=device).unsqueeze(0)
        j = torch.arange(T, device=device).unsqueeze(1)
        rel = -(j - i).abs().float()                       # (T, T), negative distance
        slopes = self.slopes.to(device).view(1, self.n_heads, 1, 1)
        return slopes * rel.unsqueeze(0).unsqueeze(0)      # (1, H, T, T)
