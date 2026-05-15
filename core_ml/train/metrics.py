"""Metric helpers: perplexity, throughput, peak memory."""
import math
import time
import torch


def perplexity_from_loss(loss: float) -> float:
    return math.exp(loss)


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


def measure_throughput(model, loader, device, n_batches: int = 10) -> float:
    """Tokens/sec on a forward+backward."""
    model.train()
    it = iter(loader)
    x, y = next(it)
    x, y = x.to(device), y.to(device)
    # Warmup
    for _ in range(3):
        _, loss = model(x, targets=y)
        loss.backward()
        model.zero_grad()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_tokens = 0
    for _ in range(n_batches):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        loss.backward()
        model.zero_grad()
        n_tokens += y.numel()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return n_tokens / dt


def peak_memory_mb(device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)
