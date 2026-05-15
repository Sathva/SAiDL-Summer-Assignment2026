"""Training loop. Plain PyTorch; no Accelerate, no Lightning."""
import time
import torch
import wandb

from core_ml.train.optim import build_optimizer, lr_at_step
from core_ml.train.metrics import evaluate, perplexity_from_loss, peak_memory_mb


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
    return val_loss
