"""Kernelized linear attention (Katharopoulos et al., 'Transformers are RNNs').

The trick: replace softmax(QK^T)V with phi(Q) (phi(K)^T V) using a positive
feature map phi. With elu(x)+1, phi guarantees non-negativity.

Causal form: cumulative sum of phi(K)^T V over time, normalized by cumulative
sum of phi(K)^T. Below is the parallel-friendly causal form using cumsum.

VALIDATE BEFORE TRAINING: on a tiny (B=1, T=4, D=8) tensor, the linear-attention
output should be a reasonable approximation of vanilla attention's, especially
with a smoothed kernel. If outputs are wildly different or NaN, you have a bug.

Precision: the normaliser phi(q_t) . sum_{s<=t} phi(k_s) grows linearly with t and
passes the float16 maximum (65504) at around 1000 tokens for d_head = 64, so the
kernel computation always runs in float32, even under autocast.
"""
import torch
import torch.nn as nn

from core_ml.attention.base import AttentionBase


def elu_plus_one(x):
    return torch.nn.functional.elu(x) + 1.0


FEATURE_MAPS = {
    "elu_plus_one": elu_plus_one,
    "relu": torch.nn.functional.relu,
}


class LinearAttention(AttentionBase):
    supports_logit_bias = False
    uses_mask = False

    def __init__(self, d_model, n_heads, dropout=0.0, feature_map: str = "elu_plus_one"):
        super().__init__(d_model, n_heads, dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.phi = FEATURE_MAPS[feature_map]
        self.eps = 1e-6

    def forward(self, x, mask=None, pe=None, cache=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)              # (B, T, H, Dh) each
        q = q.transpose(1, 2)                     # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # PE: RoPE applies here. ALiBi/relative have no logits to bias, so GPT
        # rejects them for this variant.
        if pe is not None and hasattr(pe, "apply_to_qk"):
            q, k = pe.apply_to_qk(q, k, cache.pos if cache is not None else 0)

        with torch.autocast(device_type=x.device.type, enabled=False):
            phi_q = self.phi(q.float())                   # (B, H, T, Dh)
            phi_k = self.phi(k.float())

            # Causal cumulative: KV[t] = sum_{s<=t} phi(k_s)^T v_s
            # Implemented via einsum + cumsum across time dim.
            kv = torch.einsum("bhtd,bhte->bhtde", phi_k, v.float())  # (B, H, T, Dh, Dh)
            kv_cum = kv.cumsum(dim=2)                     # cumulative over T

            k_cum = phi_k.cumsum(dim=2)                   # (B, H, T, Dh)

            if cache is not None:
                # The two running sums are all the past this attention needs.
                if cache.tensors:
                    kv_cum = kv_cum + cache.tensors["kv_sum"]
                    k_cum = k_cum + cache.tensors["k_sum"]
                cache.tensors = {"kv_sum": kv_cum[:, :, -1:].clone(),
                                 "k_sum": k_cum[:, :, -1:].clone()}
                cache.pos += T

            num = torch.einsum("bhtd,bhtde->bhte", phi_q, kv_cum)   # (B, H, T, Dh)
            denom = torch.einsum("bhtd,bhtd->bht", phi_q, k_cum).unsqueeze(-1) + self.eps

            out = num / denom                             # (B, H, T, Dh)
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out(out)
