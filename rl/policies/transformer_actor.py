"""Causal Transformer actor. Takes a sliding window of last L (obs, action) pairs.

Architecture: linear embed (obs, prev_action) -> add PE -> N transformer layers
-> take last token -> linear -> tanh.

TODO Day 5: implement, validate that L=1 case roughly matches MLPActor performance.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Standard causal MHA, kept simple. We're not swapping attention variants
    in the RL track unless we do the bonus."""
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attn = None  # For attention analysis (Part 3 of RL)

    def forward(self, x, store_attn=False):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits.masked_fill(~mask, float("-inf"))
        attn = F.softmax(logits, dim=-1)
        if store_attn:
            self.last_attn = attn.detach()
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(out)


class TransformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, store_attn=False):
        x = x + self.attn(self.ln1(x), store_attn=store_attn)
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerActor(nn.Module):
    def __init__(self, obs_dim, act_dim, context_length=8, n_layers=2,
                 n_heads=4, d_model=128, d_ff=512, dropout=0.0,
                 pe_type="sinusoidal", action_scale=1.0):
        super().__init__()
        self.context_length = context_length
        self.act_dim = act_dim
        self.obs_dim = obs_dim
        self.action_scale = action_scale

        # Each token = concat(obs, prev_action). prev_action zeros for first step.
        self.token_proj = nn.Linear(obs_dim + act_dim, d_model)

        # Sinusoidal PE for now. Bonus would swap learned/RoPE.
        pe = torch.zeros(context_length, d_model)
        pos = torch.arange(context_length).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        self.layers = nn.ModuleList([
            TransformerLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, act_dim)

        # Buffer for online inference: maintain rolling history.
        self.register_buffer("obs_history", torch.zeros(1, context_length, obs_dim),
                              persistent=False)
        self.register_buffer("act_history", torch.zeros(1, context_length, act_dim),
                              persistent=False)
        self.history_filled = 0

    def forward(self, history, store_attn=False):
        """history: (B, L, obs_dim + act_dim) OR dict with separate obs_seq/act_seq.

        For TD3.update we pass (B, L, obs_dim+act_dim) directly built by the trainer.
        """
        if isinstance(history, dict):
            x = torch.cat([history["obs_seq"], history["act_seq"]], dim=-1)
        else:
            x = history
        T = x.size(1)
        h = self.token_proj(x) + self.pe[:, :T]
        for layer in self.layers:
            h = layer(h, store_attn=store_attn)
        h = self.ln_final(h)
        last = h[:, -1]                          # (B, d_model)
        return torch.tanh(self.head(last)) * self.action_scale

    @torch.no_grad()
    def select_action(self, obs):
        """For environment stepping: push obs onto history, return action."""
        device = next(self.parameters()).device
        obs = obs.to(device) if isinstance(obs, torch.Tensor) else torch.as_tensor(obs, device=device, dtype=torch.float32)
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        # Roll history.
        self.obs_history = torch.roll(self.obs_history, -1, dims=1)
        self.obs_history[:, -1] = obs
        # Action history: previous action remains at [-1] until we update it after this call.
        x = torch.cat([self.obs_history, self.act_history], dim=-1)
        a = self.forward(x).squeeze(0)
        # Update action history so the *next* step's input includes this action.
        self.act_history = torch.roll(self.act_history, -1, dims=1)
        self.act_history[:, -1] = a
        return a

    def reset_history(self):
        self.obs_history.zero_()
        self.act_history.zero_()
        self.history_filled = 0
