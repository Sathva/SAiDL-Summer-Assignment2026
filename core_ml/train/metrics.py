"""Metric helpers: perplexity, throughput, peak memory."""
import gc
import math
import statistics
import time
import torch


def perplexity_from_loss(loss: float) -> float:
    """exp(loss); inf instead of an OverflowError for a badly diverged run."""
    return math.exp(loss) if not loss > 700 else math.inf


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int = None) -> float:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    model.train()
    return total_loss / max(1, total_tokens)


def synchronize(device) -> None:
    """Wait for queued GPU work, so that wall-clock timings are real."""
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_inference(model, context_length, device, mixed_precision=True, n_repeats=20) -> dict:
    """Latency and tokens/sec of a full-context forward pass at batch size 1.

    This is the cost of *processing* a context, not of generating text token by
    token: there is no KV cache yet, so GQA's main benefit does not show here."""
    was_training = model.training
    model.eval()
    ids = torch.randint(0, model.cfg["vocab_size"], (1, context_length), device=device)
    times = []
    for i in range(n_repeats + 3):       # the first 3 are warm-up
        synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=mixed_precision and device.type == "cuda"):
            model(ids)
        synchronize(device)
        if i >= 3:
            times.append(time.perf_counter() - t0)
    model.train(was_training)
    latency = statistics.median(times)
    return {"inference_latency_ms": latency * 1000,
            "inference_tok_per_s": context_length / latency}


def reset_peak_memory(device) -> None:
    """Start a fresh peak-memory measurement. The CUDA peak counter is
    process-wide, and a Hydra sweep runs all its jobs in one process."""
    if device.type != "cuda":
        return
    gc.collect()                     # drop the previous job's model first
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)
