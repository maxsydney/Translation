"""
Tools used for preparing the data for training and inference
"""

from translator.data_utils import read_pairs
from translator.tokenizer import BPETokenizer
import torch
import random

Batch = list[tuple[list[int], list[int]]]


def build_prompt(tok: BPETokenizer, prompt: str) -> list[int]:
    """
    Build the prompt by adding tokenizing the promp and adding special tokens
        - [<2en> + encode(en) + <2es>]
    """
    return [tok.en_id] + tok.encode(prompt) + [tok.es_id]


def build_example(tok: BPETokenizer, en: str, es: str) -> tuple[list[int], list[int]]:
    """
    Take a row from the dataset and prepare it for the training run
        - Add special tokens to encode language information
            - [<2en> + encode(en) + <2es> + encode(es) + <eos>]
        - Shift the result to split into x and y
        - Mask the prompt in the targets, so the first trained prediciton token is the
          first spanish token, made at the <2es> position
        - Returns the lists x and y
    """

    prompt = build_prompt(tok, en)
    response = tok.encode(es) + [tok.eos_id]

    ids = prompt + response

    # Create inputs and targets by offsetting by one
    x = ids[:-1]
    y = ids[1:]

    n_masked = len(prompt) - 1
    y[:n_masked] = [-100] * n_masked

    return x, y

def collate(batch: Batch, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Stack a series of (x, y) examples into one right-padded batch
        - T = length of the longest x in the batch
    Returns:
        - X: (B, T) tensor of x rows, right padded with pad_id
        - Y: (B, T) tensor of y rows, right padded with -100
    """
    B = len(batch)
    T = max(len(x) for x, _ in batch)

    # Start with all-padding tensors, then copy each example over the start of its row
    X = torch.full((B, T), pad_id, dtype=torch.long)
    Y = torch.full((B, T), -100, dtype=torch.long)

    for i, (x, y) in enumerate(batch):
        X[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        Y[i, : len(y)] = torch.tensor(y, dtype=torch.long)

    return X, Y


def load_examples(tok: BPETokenizer, path, block_size: int) -> Batch:
    """
    Read a split file and turn every pair into an (x, y) example
        - Drops examples where len(x) > block_size, since the model can't take them.
          They are dropped, not truncated, so every example keeps its <eos> target
    Returns:
        - A list of (x, y) examples, in file order
    """
    examples = []
    for en, es in read_pairs(path):
        x, y = build_example(tok, en, es)
        if len(x) <= block_size:
            examples.append((x, y))
    return examples

def corrupt_english(en: str, rng: random.Random) -> str:
    """
    Randomly apply grammar errors to an english string. Used to make the training on
    english inputs more robust to errors input by the user
    """
    if len(en) == 0:
        return en

    kind = rng.choices(
        ['lower_first', 'drop_period', 'lower_first_drop_period', 'lower_all', 'upper_all'],
        weights=[2, 3, 5, 1, 0.5],
    )[0]
    
    if kind == 'lower_first':
        en = en[0].lower() + en[1:]
    elif kind == 'drop_period':
        en = en.rstrip('.')
    elif kind == 'lower_first_drop_period':
        en = (en[0].lower() + en[1:]).rstrip('.')
    elif kind == 'lower_all':
        en = en.lower()
    elif kind == 'upper_all':
        en = en.upper()

    return en

def build_batch(tok: BPETokenizer, pairs, rng: random.Random, p_corrupt: float, block_size: int) -> Batch:
    """
    Takes a set of raw pairs and randomly applied grammatical corruptions to the english component.
    """
    batch = []
    for en, es in pairs:
        if rng.random() < p_corrupt:
            en_try = corrupt_english(en, rng)
        else:
            en_try = en
        x, y = build_example(tok, en_try, es)
        
        # If corrupting the english string pushes the tokenized length over the 
        # block size, then just use the normal input instead
        if len(x) > block_size:
            x, y = build_example(tok, en, es)

        batch.append((x, y))
    
    return batch

def filter_pairs(tok: BPETokenizer, pairs, block_size: int):
    """
    Filter out any pairs which would exceed the block size. If they can't possibly
    exceed the block_size (based on byte count), then we can skip tokenizing the
    strings since they must fit
    """

    def fits(en: str, es: str) -> bool:
        # A token is at least one byte, so the total length of the tokenized
        # promp is <= total number of bytes, + 2 (for the special language tokens)
        if len(en.encode('utf-8')) + len(es.encode('utf=8')) + 2 <= block_size:
            return True
        return len(build_example(tok, en, es)[0]) <= block_size

    return [(en, es) for en, es in pairs if fits(en, es)]
        
