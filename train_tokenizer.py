"""
Train the BPE tokenizer on data/train.tsv and evaluate it on data/val.tsv.

Usage:
    python train_tokenizer.py                       # full run: 7740 merges -> data/bpe.json
    python train_tokenizer.py --num-merges 500 \\
        --out data/bpe_small.json                   # quick check of the whole pipeline
"""
import argparse
import time
from pathlib import Path

from translator.data_utils import read_pairs
from translator.tokenizer import BPETokenizer

DATA_DIR = Path(__file__).parent / "data"

EXAMPLES = [
    "I don't know where the library is.",
    "¿Dónde está la biblioteca?",
    "Tom said he would come tomorrow.",
    "Tom dijo que vendría mañana.",
]


def compression(tok: BPETokenizer, sentences: list[str]) -> float:
    """Token IDs per UTF-8 byte: 1.0 means no compression, lower is better."""
    n_ids = sum(len(tok.encode(s)) for s in sentences)
    n_bytes = sum(len(s.encode("utf-8")) for s in sentences)
    return n_ids / n_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-merges", type=int, default=7740,
                        help="number of merges to learn (default: 7740, so vocab_size = 8000 with 4 special tokens)")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "bpe.json",
                        help="where to save the trained tokenizer (default: data/bpe.json)")
    args = parser.parse_args()

    # 1. Training data: English and Spanish sentences together, one per line.
    #    Only the train split, so val/test stay unseen by every part of the pipeline.
    train_pairs = read_pairs(DATA_DIR / "train.tsv")
    text = "\n".join(s for pair in train_pairs for s in pair)
    print(f"Training on {len(train_pairs):,} pairs ({len(text.encode('utf-8')):,} bytes), "
          f"{args.num_merges} merges...")

    # 2. Train and save
    tok = BPETokenizer()
    start = time.perf_counter()
    tok.train(text, args.num_merges)
    elapsed = time.perf_counter() - start
    print(f"Learned {len(tok.merges)} merges in {elapsed:.1f}s")
    if len(tok.merges) < args.num_merges:
        print(f"  (stopped early: no pair occurred more than once after {len(tok.merges)} merges)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.out)
    print(f"Saved to {args.out}")

    # 3. Evaluate the file on disk, not the object in memory
    tok = BPETokenizer.load(args.out)
    val_pairs = read_pairs(DATA_DIR / "val.tsv")
    val_en = [en for en, _ in val_pairs]
    val_es = [es for _, es in val_pairs]

    print("\nCompression on val (token IDs per UTF-8 byte, lower is better):")
    print(f"  English: {compression(tok, val_en):.3f}")
    print(f"  Spanish: {compression(tok, val_es):.3f}")

    # Every val sentence must decode back to exactly itself
    failures = [s for s in val_en + val_es if tok.decode(tok.encode(s)) != s]
    print(f"\nRound-trip: {len(val_en) + len(val_es) - len(failures)}/{len(val_en) + len(val_es)} val sentences OK")
    for s in failures[:5]:
        print(f"  FAILED: {s!r}")

    print("\nExample tokenizations:")
    for s in EXAMPLES:
        pieces = [tok.decode([i]) for i in tok.encode(s)]
        print(f"  {len(pieces):2} tokens: {pieces}")

    # The longest learned tokens should be common words or phrases
    longest = sorted((tok.vocab[i] for i in tok.merges.values()), key=len)[-20:]
    print("\nLongest tokens:")
    print("  " + ", ".join(repr(b.decode("utf-8", errors="replace")) for b in reversed(longest)))

    if failures:
        raise SystemExit(f"{len(failures)} val sentences did not round-trip")


if __name__ == "__main__":
    main()
