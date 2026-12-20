"""
Interactive command-line interface for the English -> Spanish translator.

Usage (from the parent folder, like train.py):
    python -m translator.cli                          # interactive prompt
    python -m translator.cli "Come back here."        # translate one sentence and exit
    python -m translator.cli --tokens                 # also show BPE token counts
    python -m translator.cli --checkpoint path/to/other.pt --device cpu

In interactive mode, type a sentence and press Enter. Quit with :q, Ctrl-D or Ctrl-C.
"""

import argparse
import sys
from pathlib import Path

import torch

from translator.dataset import build_prompt
from translator.model import GeneralPurposeTransformer
from translator.tokenizer import BPETokenizer
from translator.translate import translate

ROOT = Path(__file__).parent
DEFAULT_CKPT = ROOT / "checkpoints" / "best.pt"
QUIT_COMMANDS = {":q", ":quit", ":exit"}


def load(ckpt_path: Path, tok_path: Path | None, device: str) -> tuple[GeneralPurposeTransformer, BPETokenizer]:
    """Load the tokenizer and model, and check that they agree on the vocab size."""
    model, ckpt = GeneralPurposeTransformer.load(ckpt_path, map_location=device)
    model.eval()

    if tok_path is None:
        if not ckpt.get("tokenizer"):
            raise SystemExit(
                "The checkpoint does not specify a tokenizer. "
                "Provide one using --tokenizer <path>."
            )
        tok_path = Path(ckpt["tokenizer"]) 
    tok = BPETokenizer.load(tok_path)

    if model.config.vocab_size != tok.vocab_size:
        raise SystemExit(
            f"Tokenizer vocab ({tok.vocab_size}) doesn't match the checkpoint "
            f"({model.config.vocab_size}). Was the tokenizer retrained after this checkpoint?"
        )

    # Optional metadata that train.py may have saved next to the weights
    extras = {k: v for k, v in ckpt.items() if k not in ("config", "model") and isinstance(v, (int, float))}
    summary = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in extras.items())
    print(f"Loaded {ckpt_path.name} on {device}" + (f" ({summary})" if summary else ""), file=sys.stderr)
    return model, tok


def run_one(model: GeneralPurposeTransformer, tok: BPETokenizer, en: str, show_tokens: bool,
            prefix: str = "") -> None:
    """Translate one sentence and print the result. Returns quietly on bad input."""
    try:
        es, finished = translate(model, tok, en)
    except ValueError as e:  # input longer than block_size
        print(f"  error: {e}", file=sys.stderr)
        return

    print(prefix + es)
    if show_tokens:
        n_in = len(build_prompt(tok, en))
        n_out = len(tok.encode(es))
        print(f"  [{n_in} prompt tokens + {n_out} output tokens / block_size {model.config.block_size}]",
              file=sys.stderr)
    if not finished:
        print("  warning: hit the length limit before <eos>, output may be cut off", file=sys.stderr)


def repl(model: GeneralPurposeTransformer, tok: BPETokenizer, show_tokens: bool) -> None:
    """Read sentences from the user until they quit."""
    print("English -> Spanish. Type a sentence, or :q to quit.", file=sys.stderr)
    while True:
        try:
            en = input("en> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not en:
            continue
        if en.lower() in QUIT_COMMANDS:
            break
        run_one(model, tok, en, show_tokens, prefix="es> ")


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate English to Spanish with a trained checkpoint.")
    parser.add_argument("text", nargs="*", help="sentence to translate; omit for interactive mode")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tokens", action="store_true", help="show token counts for each translation")
    args = parser.parse_args()

    model, tok = load(args.checkpoint, args.tokenizer, args.device)

    if args.text:
        run_one(model, tok, " ".join(args.text), args.tokens)
    elif not sys.stdin.isatty():
        # Piped input, e.g.  cat sentences.txt | python -m translator.cli
        for line in sys.stdin:
            if line.strip():
                run_one(model, tok, line, args.tokens)
    else:
        repl(model, tok, args.tokens)


if __name__ == "__main__":
    main()
