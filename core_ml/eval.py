"""Standalone eval entry point.

Used for Part 3 PE extrapolation: train at ctx 512, eval at 512/1024/2048
without re-training.

Usage:
    python core_ml/eval.py pe=rope context_length=2048 \
        checkpoint=/path/to/model_best.pt
"""
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import torch
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core_ml.data import build_wikitext2_loaders
from core_ml.models import GPT
from core_ml.train import evaluate, perplexity_from_loss, derive_batch_size, write_summary


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    resolved = OmegaConf.to_container(cfg, resolve=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Same equal-token-budget batch-size rule as training, so eval memory at a
    # given context length matches what training used.
    resolved["batch_size"] = derive_batch_size(resolved)

    _, val_loader, _ = build_wikitext2_loaders(
        vocab_size=resolved["model"]["vocab_size"],
        context_length=resolved["context_length"],
        batch_size=resolved["batch_size"],
    )
    model = GPT(resolved["model"], resolved["attention"], resolved["pe"]).to(device)

    if cfg.get("checkpoint"):
        sd = torch.load(cfg.checkpoint, map_location=device)
        model.load_state_dict(sd)

    val_loss = evaluate(model, val_loader, device)
    ppl = perplexity_from_loss(val_loss)
    print(f"context_length={resolved['context_length']} val_loss={val_loss:.4f} ppl={ppl:.2f}")
    write_summary(HydraConfig.get().runtime.output_dir, {
        "kind": "eval",
        "experiment_name": resolved["experiment_name"],
        "seed": resolved["seed"],
        "model": resolved["model"]["name"],
        "attention": resolved["attention"]["name"],
        "pe": resolved["pe"]["name"],
        "context_length": resolved["context_length"],
        "val_loss": val_loss,
        "val_ppl": ppl,
        "checkpoint": cfg.get("checkpoint"),
    })

    wandb.init(project=resolved["wandb"]["project"],
               name=f"eval_{resolved['experiment_name']}_ctx{resolved['context_length']}",
               tags=list(resolved["wandb"]["tags"]) + ["eval"],
               config=resolved)
    wandb.log({"eval/loss": val_loss, "eval/ppl": ppl,
               "eval/context_length": resolved["context_length"]})
    wandb.finish()


if __name__ == "__main__":
    main()
