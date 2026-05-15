"""Conv + Attention hybrid blocks (Part 4).

Two designs to implement:
1. ConvAttnBlock: depthwise-separable Conv1D inserted between attention and FFN.
2. InterleavedBlock: every other layer is a pure Conv1D block instead of attention.

TODO Day 9-10: implement.
"""
import torch.nn as nn

from core_ml.models.block import FeedForward, TransformerBlock


class ConvModule(nn.Module):
    """Conformer-style depthwise-separable Conv1D block."""
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        # Pointwise -> GLU -> Depthwise -> norm -> activation -> pointwise -> dropout
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D) -> (B, D, T) for conv -> back
        residual = x
        x = self.ln(x).transpose(1, 2)
        x = nn.functional.glu(self.pw1(x), dim=1)
        x = self.dw(x)
        x = self.act(self.bn(x))
        x = self.pw2(x)
        x = self.dropout(x).transpose(1, 2)
        return residual + x


class ConvAttnBlock(nn.Module):
    """Attention -> Conv -> FFN within a single block (Conformer-lite)."""
    def __init__(self, d_model, n_heads, d_ff, dropout, attention_cfg, kernel_size=31):
        super().__init__()
        self.attn_block = TransformerBlock(d_model, n_heads, d_ff, dropout, attention_cfg)
        self.conv = ConvModule(d_model, kernel_size, dropout)

    def forward(self, x, mask=None, pe=None):
        x = self.attn_block(x, mask=mask, pe=pe)
        x = self.conv(x)
        return x
