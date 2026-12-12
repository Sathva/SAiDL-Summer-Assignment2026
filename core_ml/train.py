"""Hydra-driven training entry point.

Usage:
    python core_ml/train.py +experiment=part1_baseline
    python core_ml/train.py attention=linear context_length=2048 experiment_name=my_run
"""
import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import torch
import wandb

# Allow running from repo root: ensure repo root is on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core_ml.data import build_wikitext2_loaders
from core_ml.models import GPT
from core_ml.train import train, derive_batch_size


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    # Resolve to plain dicts so model code doesn't depend on OmegaConf.
    resolved = OmegaConf.to_container(cfg, resolve=True)

    resolved["output_dir"] = HydraConfig.get().runtime.output_dir

    # Equal-token-budget: hold tokens-per-step constant by deriving the batch
    # size from tokens_per_batch // context_length. This makes context-length
    # comparisons fair -- every run trains on the same number of tokens.
    resolved["batch_size"] = derive_batch_size(resolved)

    # Data
    train_loader, val_loader, tokenizer = build_wikitext2_loaders(
        vocab_size=resolved["model"]["vocab_size"],
        context_length=resolved["context_length"],
        batch_size=resolved["batch_size"],
    )

    # Model
    model = GPT(
        model_cfg=resolved["model"],
        attention_cfg=resolved["attention"],
        pe_cfg=resolved["pe"],
    )
    print(f"Model params: {model.num_params() / 1e6:.2f}M")

    # W&B
    run = wandb.init(
        project=resolved["wandb"]["project"],
        entity=resolved["wandb"].get("entity"),
        name=f"{resolved['experiment_name']}_seed{resolved['seed']}",
        group=resolved["wandb"]["group"],
        tags=list(resolved["wandb"]["tags"]),
        config=resolved,
        dir=os.getcwd(),
    )

    train(model, train_loader, val_loader, resolved, device)
    wandb.finish()


if __name__ == "__main__":
    main()
