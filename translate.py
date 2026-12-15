"""
Translate English to Spanish with a trained checkpoint.

translate() is shared with train.py, which uses it for the in-run sample translations
and chrF, so training and inference always build the prompt the same way.
"""

import unicodedata

import torch

from translator.dataset import build_prompt
from translator.model import GeneralPurposeTransformer
from translator.tokenizer import BPETokenizer


def translate(
    model: GeneralPurposeTransformer,
    tok: BPETokenizer,
    en: str,
    n_beams: int = 6,
    alpha: float = 0.6,
) -> tuple[str, bool]:
    """
    Beam-search a Spanish translation of one English sentence. n_beams=1 is greedy.
        - NFC-normalizes the input, as prepare_data.py did for the training data
        - Never generates past block_size, so generate() never crops the prompt
    Returns:
        - The Spanish text
        - finished: True if the model emitted <eos>, False if it hit the length limit
    """
    en = unicodedata.normalize("NFC", en).strip()
    prompt = build_prompt(tok, en)

    budget = model.config.block_size - len(prompt)
    if budget <= 0:
        raise ValueError(
            f"Input too long: {len(prompt)} tokens, block_size is {model.config.block_size}"
        )

    device = next(model.parameters()).device
    idx = torch.tensor([prompt], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    out, _, finished = model.generate(idx, max_new_tokens=budget, eos_tok=tok.eos_id, n_beams=n_beams, alpha=alpha)
    model.train(was_training)

    # generate() stops before appending <eos>, so fewer new tokens than the budget
    # means the model finished on its own
    new_ids = out[0, len(prompt):].tolist()
    return tok.decode(new_ids), finished
