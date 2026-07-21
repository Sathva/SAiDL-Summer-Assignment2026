"""Training loop. Plain PyTorch; no Accelerate, no Lightning."""
import os
import time
import torch
import wandb

from core_ml.train.optim import build_optimizer, lr_at_step
from core_ml.train.metrics import evaluate, perplexity_from_loss, peak_memory_mb


def derive_batch_size(resolved: dict) -> int:
    """Equal-token-budget: batch_size = tokens_per_batch // context_length.

    Holding tokens-per-step (and max_steps) constant makes every run see the
    same total training-token budget, so context-length and variant
    comparisons are fair. Falls back to the explicit batch_size if
    tokens_per_batch is unset."""
    tokens_per_batch = resolved.get("tokens_per_batch")
    if not tokens_per_batch:
        return resolved["batch_size"]
    ctx = resolved["context_length"]
    bs = max(1, tokens_per_batch // ctx)
    total_tokens = bs * ctx * resolved["max_steps"]
    print(
        f"[equal-token-budget] ctx={ctx} tokens_per_batch={tokens_per_batch} "
        f"-> batch_size={bs}, total tokens ~= {total_tokens / 1e6:.1f}M"
    )
    return bs


def train(model, train_loader, val_loader, cfg, device):
    model.to(device)
    optim_cfg = cfg["optim"]
    opt = build_optimizer(model, optim_cfg["lr"], optim_cfg["weight_decay"], optim_cfg["betas"])

    scaler = torch.amp.GradScaler("cuda", enabled=cfg["mixed_precision"] and device.type == "cuda")
    step = 0
    train_iter = iter(train_loader)
    t_start = time.perf_counter()

    while step < cfg["max_steps"]:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        lr = lr_at_step(step, optim_cfg["warmup_steps"], cfg["max_steps"],
                        optim_cfg["lr"], optim_cfg["min_lr"])
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=cfg["mixed_precision"] and device.type == "cuda"):
            _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), optim_cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()

        if step % cfg["log_every"] == 0:
            wandb.log({
                "train/loss": loss.item(),
                "train/ppl": perplexity_from_loss(loss.item()),
                "train/lr": lr,
                "train/step": step,
            }, step=step)

        if step > 0 and step % cfg["eval_every"] == 0:
            val_loss = evaluate(model, val_loader, device, max_batches=50)
            wandb.log({
                "val/loss": val_loss,
                "val/ppl": perplexity_from_loss(val_loss),
                "perf/peak_memory_mb": peak_memory_mb(device),
                "perf/elapsed_s": time.perf_counter() - t_start,
            }, step=step)

        step += 1

    # Final eval over full val set.
    val_loss = evaluate(model, val_loader, device)
    wandb.log({
        "val/final_loss": val_loss,
        "val/final_ppl": perplexity_from_loss(val_loss),
        "perf/peak_memory_mb": peak_memory_mb(device),
        "perf/total_time_s": time.perf_counter() - t_start,
    }, step=step)

    # Save a checkpoint so the Part-3 extrapolation test (train @ L=512, eval @
    # 1024/2048) can reload this model without retraining. Hydra sets cwd to the
    # run directory, so this lands next to the resolved config.
    if cfg.get("save_checkpoint", True):
        ckpt_path = os.path.join(os.getcwd(), "model_final.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[checkpoint] saved final model -> {ckpt_path}")

    return val_loss
