"""GPT-style decoder-only Transformer."""
import torch
import torch.nn as nn

from core_ml.attention import REGISTRY as ATTENTION_REGISTRY
from core_ml.attention.cache import LayerCache
from core_ml.models.block import TransformerBlock
from core_ml.models.conv_hybrid import ConvAttnBlock, ConvBlock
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

        # ALiBi/relative encode position only as a bias on the attention logits.
        # An attention with no logits would silently train with no position
        # information at all, so refuse the combination.
        attn_name = attention_cfg["name"]
        self.uses_mask = ATTENTION_REGISTRY[attn_name].uses_mask
        if hasattr(self.pe, "bias") and not ATTENTION_REGISTRY[attn_name].supports_logit_bias:
            raise ValueError(
                f"pe='{pe_name}' adds a bias to attention logits, but attention='{attn_name}' "
                "has no logits to bias. Use pe=rope or pe=sinusoidal instead."
            )

        self.blocks = self._build_blocks(model_cfg, attention_cfg)
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, model_cfg["vocab_size"], bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _build_blocks(model_cfg, attention_cfg):
        n_layers = model_cfg["n_layers"]
        conv_layers = set(model_cfg.get("conv_layers") or [])
        conv_everywhere = model_cfg.get("use_conv_module", False)
        if conv_layers and conv_everywhere:
            raise ValueError("Set either use_conv_module or conv_layers, not both.")
        if not conv_layers <= set(range(n_layers)):
            raise ValueError(f"conv_layers={sorted(conv_layers)} but layers are 0..{n_layers - 1}")
        if len(conv_layers) == n_layers:
            raise ValueError("conv_layers covers every layer; keep at least one attention layer.")

        shared = dict(d_model=model_cfg["d_model"], d_ff=model_cfg["d_ff"],
                      dropout=model_cfg["dropout"])
        attention = dict(shared, n_heads=model_cfg["n_heads"], attention_cfg=attention_cfg)

        def build(layer):
            if layer in conv_layers:
                return ConvBlock(**shared, kernel_size=model_cfg["conv_kernel_size"])
            if conv_everywhere:
                return ConvAttnBlock(**attention, kernel_size=model_cfg["conv_kernel_size"])
            return TransformerBlock(**attention)

        return nn.ModuleList([build(layer) for layer in range(n_layers)])

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @staticmethod
    def causal_mask(T, device, past=0):
        """(T, past + T): T new tokens attending to `past` cached ones and themselves."""
        return torch.ones(T, past + T, dtype=torch.bool, device=device).tril(past)

    def init_cache(self, max_len):
        """Empty generation cache for sequences of up to max_len tokens."""
        return [{"attn": LayerCache(max_len), "conv": LayerCache(max_len)} for _ in self.blocks]

    def forward(self, idx, targets=None, cache=None):
        """With a cache, idx holds only the tokens after those already cached."""
        B, T = idx.shape
        # Not every layer has attention, so take the position from whichever cache is in use.
        past = max(c.pos for c in cache[0].values()) if cache is not None else 0
        x = self.tok_emb(idx)
        x = self.pe.apply_to_embeddings(x, past)
        x = self.drop(x)

        mask = self.causal_mask(T, idx.device, past) if self.uses_mask else None
        for i, block in enumerate(self.blocks):
            x = block(x, mask=mask, pe=self.pe, cache=cache[i] if cache is not None else None)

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

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, use_cache=True):
        """Append max_new_tokens sampled tokens to idx; temperature=0 is greedy.

        use_cache=False reprocesses the whole sequence for every token. It gives
        the same logits and exists to check and benchmark the cache."""
        was_training = self.training
        self.eval()
        cache = self.init_cache(idx.size(1) + max_new_tokens) if use_cache else None
        new = idx
        for _ in range(max_new_tokens):
            logits = self(new, cache=cache)[0][:, -1]
            if temperature == 0:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                token = torch.multinomial(torch.softmax(logits.float() / temperature, dim=-1), 1)
            idx = torch.cat([idx, token], dim=1)
            new = token if use_cache else idx
        self.train(was_training)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
