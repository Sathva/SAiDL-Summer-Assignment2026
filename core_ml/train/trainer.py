"""Training loop. Plain PyTorch; no Accelerate, no Lightning."""
import json
import math
import time
from pathlib import Path

import torch
import wandb

from core_ml.train.optim import build_optimizer, lr_at_step
from core_ml.train.metrics import (
    evaluate, perplexity_from_loss, peak_memory_mb, reset_peak_memory,
    synchronize, measure_inference,
)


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


def train(model, train_loader, val_loader, cfg, device) -> dict:
    """Train, keep the best checkpoint by validation loss, and return a summary.

    Files written to cfg["output_dir"]:
      metrics.jsonl   one line per train/val log point
      summary.json    the row this run contributes to the results table
      model_best.pt   weights at the best validation loss (if save_checkpoint)

    On return, `model` holds the best weights, not the last ones.
    """
    out_dir = Path(cfg["output_dir"])
    max_steps = cfg["max_steps"]
    use_amp = cfg["mixed_precision"] and device.type == "cuda"
    tokens_per_step = cfg["batch_size"] * cfg["context_length"]

    reset_peak_memory(device)
    model.to(device)
    model.train()
    optim_cfg = cfg["optim"]
    opt = build_optimizer(model, optim_cfg["lr"], optim_cfg["weight_decay"], optim_cfg["betas"],
                          bias_table_lr_mult=optim_cfg.get("bias_table_lr_mult", 1.0))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metrics_file = open(out_dir / "metrics.jsonl", "w")

    def log(step, **values):
        metrics_file.write(json.dumps({"step": step, **values}) + "\n")
        metrics_file.flush()
        wandb.log(values, step=step)

    best_loss, best_step, best_state = math.inf, None, None
    val_loss = math.nan
    # Throughput covers training steps only: the clock stops during validation
    # and checkpointing, and skips the first few (slow, warm-up) steps.
    warmup = min(10, max_steps // 2)
    train_seconds, timed_steps = 0.0, 0
    segment_start, segment_step = None, None

    train_iter = iter(train_loader)
    t_start = time.perf_counter()

    for step in range(max_steps):
        if step >= warmup and segment_start is None:
            synchronize(device)
            segment_start, segment_step = time.perf_counter(), step

        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        x, y = x.to(device), y.to(device)

        lr = lr_at_step(step, optim_cfg["warmup_steps"], max_steps,
                        optim_cfg["lr"], optim_cfg["min_lr"])
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), optim_cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()

        done = step + 1
        if step % cfg["log_every"] == 0:
            log(done, **{"train/loss": loss.item(), "train/grad_norm": grad_norm.item(),
                         "train/lr": lr})

        if done % cfg["eval_every"] == 0 or done == max_steps:
            if segment_start is not None:
                synchronize(device)
                train_seconds += time.perf_counter() - segment_start
                timed_steps += done - segment_step
                segment_start = None

            val_loss = evaluate(model, val_loader, device)
            if val_loss < best_loss:       # False for NaN, so a diverged model never wins
                best_loss, best_step = val_loss, done
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if cfg.get("save_checkpoint", True):
                    torch.save(best_state, out_dir / "model_best.pt")
            perf = {"perf/peak_memory_mb": peak_memory_mb(device)}
            if timed_steps:                # none yet if validation falls inside the warm-up
                perf["perf/train_tok_per_s"] = timed_steps * tokens_per_step / train_seconds
            log(done, **{"val/loss": val_loss, "val/ppl": perplexity_from_loss(val_loss), **perf})
            print(f"step {done}/{max_steps}  val_loss={val_loss:.4f}  "
                  f"best={best_loss:.4f} @ {best_step}")

    total_time = time.perf_counter() - t_start
    peak_memory = peak_memory_mb(device)   # read before the extra measurements below

    if best_state is not None:
        model.load_state_dict(best_state)
    # Dropout off and same weights as the validation number, so the two compare directly.
    train_loss = evaluate(model, train_loader, device, max_batches=10)
    train_seconds_per_step = train_seconds / timed_steps

    summary = {
        "kind": "train",
        "experiment_name": cfg["experiment_name"],
        "seed": cfg["seed"],
        "model": cfg["model"]["name"],
        "attention": cfg["attention"]["name"],
        "pe": cfg["pe"]["name"],
        "context_length": cfg["context_length"],
        "batch_size": cfg["batch_size"],
        "params": model.num_params(),
        "steps": max_steps,
        "epochs": max_steps / len(train_loader),
        "best_step": best_step,
        "train_loss": train_loss,
        "val_loss": best_loss if best_step is not None else val_loss,
        "val_ppl": perplexity_from_loss(best_loss if best_step is not None else val_loss),
        "last_val_loss": val_loss,
        "diverged": not math.isfinite(val_loss),
        "peak_memory_mb": peak_memory,
        "train_tok_per_s": tokens_per_step / train_seconds_per_step,
        "epoch_time_s": train_seconds_per_step * len(train_loader),
        "total_time_s": total_time,
        **measure_inference(model, cfg["context_length"], device, cfg["mixed_precision"]),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    write_summary(out_dir, summary)
    metrics_file.close()
    wandb.log({f"final/{k}": v for k, v in summary.items() if isinstance(v, (int, float))},
              step=max_steps)
    return summary


def write_summary(out_dir, summary: dict) -> None:
    path = Path(out_dir) / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[results] {path}")
