"""
Train the BPE tokenizer on <data-dir>/train.tsv and evaluate it on <data-dir>/val.tsv.

Usage:
    python train_tokenizer.py                       # full run: 15996 merges -> data/bpe.json
    python train_tokenizer.py --data-dir data/prepared --sample 1000000
                                                    # 1M random pairs -> data/prepared/bpe.json
    python train_tokenizer.py --num-merges 500 \\
        --out data/bpe_small.json                   # quick check of the whole pipeline
"""
import argparse
import random
import time
from pathlib import Path

from translator.data.readers import read_pairs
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
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="folder with train.tsv and val.tsv (default: data)")
    parser.add_argument("--sample", type=int, default=None,
                        help="train on a random sample of this many pairs (default: all of them)")
    parser.add_argument("--seed", type=int, default=0, help="seed for --sample (default: 0)")
    parser.add_argument("--num-merges", type=int, default=15996,
                        help="number of merges to learn (default: 15996, so vocab_size = 256 bytes + 15996 "
                             "merges + 4 special tokens = 16256)")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to save the trained tokenizer (default: <data-dir>/bpe.json)")
    args = parser.parse_args()
    out = args.out or args.data_dir / "bpe.json"

    # 1. Training data: English and Spanish sentences together, one per line.
    #    Only the train split, so val/test stay unseen by every part of the pipeline.
    train_pairs = read_pairs(args.data_dir / "train.tsv")
    n_total = len(train_pairs)
    if args.sample is not None and args.sample < n_total:
        # A random sample, not the first N lines: a prepared train.tsv is ordered by source.
        # Own generator, so the sample is reproducible and the global random state untouched
        train_pairs = random.Random(args.seed).sample(train_pairs, args.sample)
    text = "\n".join(s for pair in train_pairs for s in pair)
    print(f"Training on {len(train_pairs):,} of {n_total:,} pairs ({len(text.encode('utf-8')):,} bytes), "
          f"{args.num_merges} merges...")

    # 2. Train and save
    tok = BPETokenizer()
    start = time.perf_counter()
    tok.train_better(text, args.num_merges, progress=True)
    elapsed = time.perf_counter() - start
    print(f"Learned {len(tok.merges)} merges in {elapsed:.1f}s")
    if len(tok.merges) < args.num_merges:
        print(f"  (stopped early: no pair occurred more than once after {len(tok.merges)} merges)")

    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out)
    print(f"Saved to {out}")

    # 3. Evaluate the file on disk, not the object in memory
    tok = BPETokenizer.load(out)
    val_pairs = read_pairs(args.data_dir / "val.tsv")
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
