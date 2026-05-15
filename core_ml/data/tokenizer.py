"""BPE tokenizer training + loading.

Trained once, saved to data/cache/tokenizer.json. Cheap enough to re-train if missing.
"""
import os
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace


def train_tokenizer(text_iterator, vocab_size: int, save_path: str):
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
    )
    tokenizer.train_from_iterator(text_iterator, trainer)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    return tokenizer


def load_or_train(vocab_size: int, save_path: str, train_texts=None):
    if Path(save_path).exists():
        return Tokenizer.from_file(save_path)
    if train_texts is None:
        raise FileNotFoundError(
            f"Tokenizer not found at {save_path} and no training texts provided."
        )
    return train_tokenizer(train_texts, vocab_size, save_path)
