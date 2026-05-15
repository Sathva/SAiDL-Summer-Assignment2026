"""Attention entropy tracking, per the assignment Part 3."""
import numpy as np


def attention_entropy(attn_weights, eps=1e-12):
    """attn_weights: array of shape (..., L) summing to 1 along last dim.
    Returns entropy along last dim with shape (...)."""
    a = np.clip(attn_weights, eps, 1.0)
    return -np.sum(a * np.log(a), axis=-1)
