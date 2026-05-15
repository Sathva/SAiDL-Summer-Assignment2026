"""Sliding window (local) causal attention.

Implementation note: the simplest correct version is to construct a banded
causal mask (lower triangular AND within `window_size` of diagonal) and pass
it to vanilla attention. This is NOT memory-efficient (still O(T^2) for the
mask construction), but it is correct and easy to verify. Optimising to
O(T * W) is out of scope for the assignment.

TODO Day 3: implement.
"""
import torch
from core_ml.attention.vanilla import VanillaAttention


class SlidingWindowAttention(VanillaAttention):
    def __init__(self, d_model, n_heads, dropout=0.0, window_size: int = 128):
        super().__init__(d_model, n_heads, dropout)
        self.window_size = window_size

    @staticmethod
    def make_window_mask(T: int, window: int, device) -> torch.Tensor:
        """Lower-triangular mask, additionally bounded by `window` tokens back.
        True = keep (attend to), False = block.
        """
        i = torch.arange(T, device=device).unsqueeze(1)
        j = torch.arange(T, device=device).unsqueeze(0)
        causal = j <= i
        within_window = (i - j) < window
        return causal & within_window

    def forward(self, x, mask=None, pe=None):
        B, T, D = x.shape
        window_mask = self.make_window_mask(T, self.window_size, x.device)
        # Combine with any incoming mask (usually None at this point).
        if mask is not None:
            window_mask = window_mask & mask
        return super().forward(x, mask=window_mask, pe=pe)
