"""AdamW + cosine LR schedule with warmup."""
import math
import torch


def build_optimizer(model, lr, weight_decay, betas, bias_table_lr_mult=1.0):
    """Every group carries an `lr_mult`; the training loop sets lr = schedule * lr_mult.

    The learned relative-position table gets its own multiplier. Its entries are
    added straight to attention logits, so they need to reach magnitudes of
    several units. Adam moves a parameter by at most about lr per step, and the
    default schedule sums to only ~0.65, so at multiplier 1 the table saturates."""
    # Decay only on 2D+ params (matrices), no decay on biases/LayerNorm.
    decay, no_decay, bias_tables = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith("bias_table"):
            bias_tables.append(p)
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay, "lr_mult": 1.0},
            {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
            *([{"params": bias_tables, "weight_decay": 0.0, "lr_mult": bias_table_lr_mult,
                "lr": lr * bias_table_lr_mult}] if bias_tables else []),
        ],
        lr=lr,
        betas=tuple(betas),
    )


def lr_at_step(step, warmup_steps, max_steps, base_lr, min_lr):
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(1.0, progress)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
