"""
Measure the loss with and without label smoothing on train and val samples, all in eval
mode (no dropout, no corruption), to see where the train/val gap comes from.

Usage (from the parent folder):
    python -m translator.loss_gap
"""

import random

import torch
from torch.nn import functional as F

from translator.data.readers import read_pairs
from translator.dataset import build_example, collate
from translator.model import GeneralPurposeTransformer
from translator.tokenizer import BPETokenizer
from translator.train import BATCH_SIZE, CKPT_DIR, DATA_DIR, autocast, val_loss

CHECKPOINT = CKPT_DIR / "opensub_640.pt"
N_SAMPLE = 20_000
SMOOTHING = 0.1  # the value model.py uses in training

SETS = [
    "val.tsv",
    "val_opensubtitle.tsv",
    "val_tatoeba.tsv",
    "train_opensubtitle.tsv",
    "train_tatoeba.tsv",
]


def sample_examples(tok, path, block_size: int):
    """
    A fixed random sample of up to N_SAMPLE pairs as (x, y) examples. The files are
    ordered, so the first N lines wouldn't be representative
    """
    pairs = list(read_pairs(path))
    pairs = random.Random(0).sample(pairs, min(N_SAMPLE, len(pairs)))
    examples = [build_example(tok, en, es) for en, es in pairs]
    return [example for example in examples if len(example.x) <= block_size]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(DATA_DIR / "bpe.json")
    model, _ = GeneralPurposeTransformer.load(CHECKPOINT, map_location=device)

    print(f"{'set':24} {'plain':>7} {'smoothed':>9}")
    for name in SETS:
        examples = sample_examples(tok, DATA_DIR / name, model.config.block_size)
        plain = val_loss(model, examples, tok.pad_id, device, 0.0)
        smoothed = val_loss(model, examples, tok.pad_id, device, SMOOTHING)
        print(f"{name:24} {plain:7.3f} {smoothed:9.3f}")


if __name__ == "__main__":
    main()
