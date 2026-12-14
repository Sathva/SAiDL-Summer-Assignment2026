"""WikiText-2 dataset + tokenized DataLoader.

We tokenize all of train/val once, concatenate to a single LongTensor, then
sample non-overlapping windows of length `context_length` as a batch source.
This is the standard nanoGPT-style approach -- simple and efficient.
"""
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from core_ml.data.tokenizer import load_or_train


CACHE = Path("data/cache")
CACHE.mkdir(parents=True, exist_ok=True)


class TokenWindowDataset(Dataset):
    """Wraps a 1D LongTensor of token IDs; yields fixed-length (input, target) windows."""

    def __init__(self, ids: torch.Tensor, context_length: int):
        self.ids = ids
        self.context_length = context_length

    def __len__(self):
        return max(0, (len(self.ids) - 1) // self.context_length)

    def __getitem__(self, idx):
        start = idx * self.context_length
        end = start + self.context_length
        x = self.ids[start:end]
        y = self.ids[start + 1:end + 1]
        return x, y


def build_wikitext2_loaders(vocab_size: int, context_length: int, batch_size: int,
                             tokenizer_path: str = None, num_workers: int = 2,
                             eval_split: str = "validation"):
    """Returns (train_loader, eval_loader, tokenizer); eval_split is "validation" or "test"."""
    if eval_split not in ("validation", "test"):
        raise ValueError(f"eval_split must be 'validation' or 'test', got '{eval_split}'")
    if tokenizer_path is None:
        tokenizer_path = str(CACHE / f"tokenizer_v{vocab_size}.json")

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    def texts(split):
        return [x for x in ds[split]["text"] if x.strip()]

    # The tokenizer is trained on the training split only.
    tokenizer = load_or_train(vocab_size, tokenizer_path, train_texts=iter(texts("train")))

    def token_ids(split, short_name):
        cache = CACHE / f"{short_name}_v{vocab_size}.pt"
        if cache.exists():
            return torch.load(cache)
        ids = []
        for t in texts(split):
            ids.extend(tokenizer.encode(t).ids)
        ids = torch.tensor(ids, dtype=torch.long)
        torch.save(ids, cache)
        return ids

    train_ds = TokenWindowDataset(token_ids("train", "train"), context_length)
    eval_ids = token_ids(eval_split, "val" if eval_split == "validation" else "test")
    eval_ds = TokenWindowDataset(eval_ids, context_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, drop_last=True)
    return train_loader, eval_loader, tokenizer
