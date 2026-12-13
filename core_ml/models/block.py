"""Transformer block: attention + FFN with residuals and pre-LN."""
import torch.nn as nn

from core_ml.attention import build_attention


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, attention_cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        # Resolve attention config: strip 'name' field, pass the rest.
        attn_kwargs = dict(attention_cfg)
        attn_name = attn_kwargs.pop("name")
        attn_kwargs.pop("_target_", None)        # In case Hydra _target_ is set
        # Inject d_model / dropout from model config if not provided in attention config.
        attn_kwargs.setdefault("d_model", d_model)
        attn_kwargs.setdefault("dropout", dropout)
        # For vanilla/sliding/linear, n_heads. For GQA, n_query_heads/n_kv_heads.
        if "n_heads" not in attn_kwargs and "n_query_heads" not in attn_kwargs:
            attn_kwargs["n_heads"] = n_heads
        self.attn = build_attention(attn_name, **attn_kwargs)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None, pe=None, cache=None):
        attn_cache = cache["attn"] if cache is not None else None
        x = x + self.attn(self.ln1(x), mask=mask, pe=pe, cache=attn_cache)
        x = x + self.ffn(self.ln2(x))
        return x
