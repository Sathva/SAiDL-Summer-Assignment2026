"""Token-by-token generation speed and cache size for each attention variant.

Uses randomly initialised models: speed and memory do not depend on the weights,
so no training is needed.

Usage (from the repo root):
    python core_ml/benchmark_generation.py
    python core_ml/benchmark_generation.py --contexts 512 1024 --batch-sizes 1 --pe rope
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core_ml.models import GPT
from core_ml.train import synchronize

CONFIGS = Path(__file__).resolve().parent / "configs"
VARIANTS = ["vanilla", "gqa", "sliding_window", "linear"]


def load(group, name):
    return OmegaConf.to_container(OmegaConf.load(CONFIGS / group / f"{name}.yaml"))


def timed(device, fn, n):
    synchronize(device)
    start = time.perf_counter()
    for i in range(n):
        fn(i)
    synchronize(device)
    return (time.perf_counter() - start) / n


@torch.no_grad()
def benchmark(attention, pe, context, batch_size, device, new_tokens):
    """Generate the last new_tokens tokens of a `context`-token sequence."""
    model = GPT(load("model", "baseline"), load("attention", attention), load("pe", pe))
    model.to(device).eval()
    ids = torch.randint(0, model.cfg["vocab_size"], (batch_size, context), device=device)
    prompt = context - new_tokens
    warmup = min(8, new_tokens // 2)

    with torch.autocast("cuda", enabled=device.type == "cuda"):
        cache = model.init_cache(context)
        model(ids[:, :prompt], cache=cache)

        def cached_step(i):
            model(ids[:, prompt + i:prompt + i + 1], cache=cache)[0].argmax(-1)

        for i in range(warmup):
            cached_step(i)
        cached = timed(device, lambda i: cached_step(warmup + i), new_tokens - warmup)

        def full_step(_):
            model(ids)[0][:, -1].argmax(-1)

        full_step(0)
        uncached = timed(device, full_step, 5)

    return {
        "attention": attention, "pe": pe, "context": context, "batch_size": batch_size,
        "cached_tok_per_s": batch_size / cached,
        "uncached_tok_per_s": batch_size / uncached,
        "speedup": uncached / cached,
        "cache_mb_per_sequence": sum(layer["attn"].num_bytes() for layer in cache)
                                 / batch_size / 2 ** 20,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attention", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--pe", default="sinusoidal")
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--out", default="results/generation.csv")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    print(f"{'attention':15s} {'ctx':>5s} {'batch':>5s} {'cached tok/s':>13s} "
          f"{'uncached tok/s':>15s} {'speedup':>8s} {'cache MB/seq':>13s}")
    for batch_size in args.batch_sizes:
        for context in args.contexts:
            for attention in args.attention:
                try:
                    r = benchmark(attention, args.pe, context, batch_size, device, args.new_tokens)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"{attention:15s} {context:5d} {batch_size:5d}  out of memory, skipped")
                    continue
                rows.append(r)
                print(f"{attention:15s} {context:5d} {batch_size:5d} {r['cached_tok_per_s']:13.0f} "
                      f"{r['uncached_tok_per_s']:15.0f} {r['speedup']:7.1f}x "
                      f"{r['cache_mb_per_sequence']:13.2f}", flush=True)

    if not rows:
        raise SystemExit("Nothing was measured")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
