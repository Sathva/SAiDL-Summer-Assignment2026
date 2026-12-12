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
                             tokenizer_path: str = None, num_workers: int = 2):
    if tokenizer_path is None:
        tokenizer_path = str(CACHE / f"tokenizer_v{vocab_size}.json")

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_texts = [x for x in ds["train"]["text"] if x.strip()]
    val_texts = [x for x in ds["validation"]["text"] if x.strip()]

    tokenizer = load_or_train(vocab_size, tokenizer_path, train_texts=iter(train_texts))

    def encode_all(texts):
        ids = []
        for t in texts:
            ids.extend(tokenizer.encode(t).ids)
        return torch.tensor(ids, dtype=torch.long)

    cache_train = CACHE / f"train_v{vocab_size}.pt"
    cache_val = CACHE / f"val_v{vocab_size}.pt"
    if cache_train.exists() and cache_val.exists():
        train_ids = torch.load(cache_train)
        val_ids = torch.load(cache_val)
    else:
        train_ids = encode_all(train_texts)
        val_ids = encode_all(val_texts)
        torch.save(train_ids, cache_train)
        torch.save(val_ids, cache_val)

    train_ds = TokenWindowDataset(train_ids, context_length)
    val_ds = TokenWindowDataset(val_ids, context_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, drop_last=True)
    return train_loader, val_loader, tokenizer
