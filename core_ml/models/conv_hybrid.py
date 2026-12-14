"""Conv + Attention hybrid blocks (Part 4).

Designs:
1. ConvAttnBlock: a causal depthwise-separable Conv1D module after each
   attention + FFN block. Enabled by `use_conv_module: true` in the model config.
2. ConvBlock: a Transformer block whose attention is replaced by the same Conv1D
   module. The layers listed in `conv_layers` in the model config use it, and the
   rest keep attention.

Design 1 adds convolution to the baseline, so it costs extra parameters and compute.
Design 2 swaps it in for attention, at slightly fewer parameters than the baseline.
"""
import torch
import torch.nn as nn

from core_ml.models.block import FeedForward, TransformerBlock


class ConvModule(nn.Module):
    """Conformer-style depthwise-separable Conv1D block, made causal for an LM.

    Two changes from Conformer, which is a bidirectional encoder: the depthwise
    conv is padded on the left only, and BatchNorm is replaced by LayerNorm
    because batch statistics are pooled over time and so include future tokens.
    """
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.left_pad = kernel_size - 1
        # Pointwise -> GLU -> Depthwise -> norm -> activation -> pointwise -> dropout
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            groups=d_model,
        )
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        # x: (B, T, D) -> (B, D, T) for conv -> back
        residual, n_new = x, x.size(1)
        x = self.ln(x).transpose(1, 2)
        x = nn.functional.glu(self.pw1(x), dim=1)
        if cache is not None and cache.tensors:
            x = torch.cat([cache.tensors["x"], x], dim=2)      # the real left context
        else:
            x = nn.functional.pad(x, (self.left_pad, 0))
        if cache is not None:
            cache.tensors = {"x": x[:, :, x.size(2) - self.left_pad:].clone()}
            cache.pos += n_new
        x = self.dw(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.act(x)
        x = self.pw2(x)
        x = self.dropout(x).transpose(1, 2)
        return residual + x


class ConvAttnBlock(nn.Module):
    """Attention -> FFN -> Conv within a single block (Conformer-lite)."""
    def __init__(self, d_model, n_heads, d_ff, dropout, attention_cfg, kernel_size=31):
        super().__init__()
        self.attn_block = TransformerBlock(d_model, n_heads, d_ff, dropout, attention_cfg)
        self.conv = ConvModule(d_model, kernel_size, dropout)

    def forward(self, x, mask=None, pe=None, cache=None):
        x = self.attn_block(x, mask=mask, pe=pe, cache=cache)
        x = self.conv(x, cache["conv"] if cache is not None else None)
        return x


class ConvBlock(nn.Module):
    """Conv -> FFN: a Transformer block with convolution in place of attention.

    It sees only the last kernel_size tokens and has no use for a mask or a
    logit-bias PE; longer context reaches it through the attention layers."""
    def __init__(self, d_model, d_ff, dropout, kernel_size=31):
        super().__init__()
        self.conv = ConvModule(d_model, kernel_size, dropout)      # has its own LN + residual
        self.ln = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None, pe=None, cache=None):
        x = self.conv(x, cache["conv"] if cache is not None else None)
        return x + self.ffn(self.ln(x))
