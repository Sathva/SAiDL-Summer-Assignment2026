"""Sinusoidal PE from Attention Is All You Need. Baseline.

As in section 3.4 of the paper, embeddings are multiplied by sqrt(d_model) before
the encoding is added. Without it the encoding drowns the tokens: at d_model = 256
and init std 0.02 a token vector has norm ~0.3 against ~11.3 for its position.
"""
import math
import torch

from core_ml.pe.base import PEBase


class SinusoidalPE(PEBase):
    def __init__(self, d_model: int, max_seq_len: int = 4096):
        super().__init__()
        self.embedding_scale = math.sqrt(d_model)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def apply_to_embeddings(self, x, offset: int = 0):
        return x * self.embedding_scale + self.pe[:, offset:offset + x.size(1)]
