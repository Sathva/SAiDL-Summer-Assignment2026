"""Sinusoidal PE from Attention Is All You Need. Baseline."""
import math
import torch

from core_ml.pe.base import PEBase


class SinusoidalPE(PEBase):
    def __init__(self, d_model: int, max_seq_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def apply_to_embeddings(self, x):
        T = x.size(1)
        return x + self.pe[:, :T]
