"""GPT-style decoder-only Transformer."""
import torch
import torch.nn as nn

from core_ml.models.block import TransformerBlock
from core_ml.pe import build_pe


class GPT(nn.Module):
    def __init__(self, model_cfg, attention_cfg, pe_cfg):
        super().__init__()
        self.cfg = model_cfg
        d_model = model_cfg["d_model"]
        n_heads = model_cfg["n_heads"]
        self.tok_emb = nn.Embedding(model_cfg["vocab_size"], d_model)
        self.drop = nn.Dropout(model_cfg["dropout"])

        # Build PE. The PE's role depends on its type.
        pe_kwargs = dict(pe_cfg)
        pe_name = pe_kwargs.pop("name")
        pe_kwargs.pop("_target_", None)
        # Inject d_head if PE wants it (RoPE).
        if pe_name == "rope":
            pe_kwargs.setdefault("d_head", d_model // n_heads)
        if pe_name in ("alibi", "relative"):
            pe_kwargs.setdefault("n_heads", n_heads)
        if pe_name == "sinusoidal":
            pe_kwargs.setdefault("d_model", d_model)
        self.pe = build_pe(pe_name, **pe_kwargs)
        self.pe_type = pe_name

        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=model_cfg["d_ff"],
                dropout=model_cfg["dropout"],
                attention_cfg=attention_cfg,
            )
            for _ in range(model_cfg["n_layers"])
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, model_cfg["vocab_size"], bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @staticmethod
    def causal_mask(T, device):
        return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        x = self.pe.apply_to_embeddings(x)
        x = self.drop(x)

        mask = self.causal_mask(T, idx.device)
        for block in self.blocks:
            x = block(x, mask=mask, pe=self.pe)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
