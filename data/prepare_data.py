"""
Turn one or more preprocessed TSV files into train / val / test splits.

Each input is the output of preprocess_dataset.py: a TSV with the columns

    en | es | source

Run it from the parent folder, like train.py:

    python -m translator.data.prepare_data data/preprocessed_tatoeba.tsv \\
        data/preprocessed_opensubtitle.tsv \\
        --pin-train data/train.tsv --pin-val data/val.tsv --pin-test data/test.tsv

What it does, in one streaming pass over the rows:
    1. Normalizes the text and finds the row's split from the key of its English sentence
       (see "Splitting" below)
    2. Drops rows the content filters reject (see data.filters.REASONS)
    3. Drops exact duplicate pairs, then caps the pairs per English sentence in train
    4. Writes the row to its split files, then re-reads the output to check it

Splitting:
    - All pairs of one English sentence share a split. "Same sentence" ignores case and
      punctuation (data.filters.leakage_key), so "Good morning." and "good morning" can't
      end up in different splits
    - A key found in a --pin-* file takes that file's split, so earlier splits stay fixed
      and a new source can't leak sentences across them. If a key is in several pinned
      files, test beats val beats train
    - Every other key is assigned by a hash of the key and --seed, to val or test with
      probability --val-frac / --test-frac, otherwise train. The split of a sentence
      doesn't depend on the other sentences, so adding a source doesn't move old ones
    - Pairs from the pinned val and test files skip the content filters: the benchmark
      stays exactly what it was

Outputs in --out-dir (all "en<TAB>es", the format train.py reads):
    train.tsv, val.tsv, test.tsv           all sources together
    train_<source>.tsv, val_<source>.tsv, test_<source>.tsv     one source each
"""

import argparse
import hashlib
import re
import sys
import time
from collections import Counter
from pathlib import Path

from translator.data.filters import REASONS, leakage_key, normalize_text, reject_reason
from translator.data.readers import read_pairs

DATA_DIR = Path(__file__).parent
SPLITS = ("train", "val", "test")
SOURCE_RE = re.compile(r"[A-Za-z0-9_-]+")  # also used in file names, so keep it simple
OUTPUT_FILE_RE = re.compile(r"(train|val|test)(_[A-Za-z0-9_-]+)?\.tsv")


class FormatError(ValueError):
    """An input file isn't in the expected format."""


# ---------------------------------------------------------------------------------------
# Reading and validating the inputs
# ---------------------------------------------------------------------------------------


def iter_rows(path: Path, limit: int | None = None):
    """
    Yield (en, es, source) for each line of a preprocessed TSV.
        - Raises FormatError, naming the file and line, if a line doesn't have exactly
          3 tab-separated fields or has an invalid source tag
        - limit: stop after this many lines
    """
    hint = " (is this a raw file, or an old 2-column split? run preprocess_dataset.py first)"
    try:
        with open(path, "r", encoding="utf-8", newline="\n") as f:
            for line_no, line in enumerate(f, start=1):
                if limit is not None and line_no > limit:
                    return
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 3:
                    raise FormatError(
                        f"{path}:{line_no}: expected 3 tab-separated fields "
                        f"(en, es, source), got {len(fields)}" + (hint if line_no == 1 else "")
                    )
                en, es, source = fields
                if not SOURCE_RE.fullmatch(source):
                    raise FormatError(
                        f"{path}:{line_no}: source tag {source!r} must be letters, digits, "
                        f"'_' or '-' only"
                    )
                yield en, es, source.lower()
    except UnicodeDecodeError as e:
        raise FormatError(f"{path}: not valid UTF-8 ({e})") from e


def check_inputs(paths: list[Path], head_lines: int = 1000) -> None:
    """
    Fail fast, before the long run, if an input is missing, empty or in the wrong format.
    Only the first head_lines are checked here. The streaming pass checks every line.
    """
    for path in paths:
        if not path.is_file():
            raise FormatError(f"{path}: no such file")
        if not any(True for _ in iter_rows(path, limit=head_lines)):
            raise FormatError(f"{path}: file is empty")


# ---------------------------------------------------------------------------------------
# Deciding the split
# ---------------------------------------------------------------------------------------


def load_pins(pin_files: dict[str, Path | None]):
    """
    Read the pinned split files, each a 2-column "en<TAB>es" file such as the old
    train.tsv, val.tsv and test.tsv.
    Returns:
        - key_split: leakage key -> split, with test beating val beating train
        - pinned_pairs: the (en, es) pairs of the pinned val and test files, which skip
          the content filters
        - n_conflicts: keys that were in more than one pinned file
    """
    key_split: dict[str, str] = {}
    pinned_pairs: set[tuple[str, str]] = set()
    conflicts: set[str] = set()

    for split in SPLITS:  # in this order, so a later (stronger) split overwrites
        path = pin_files[split]
        if path is None:
            continue
        try:
            pairs = read_pairs(path)
        except (ValueError, UnicodeDecodeError, OSError) as e:
            raise FormatError(f"--pin-{split}: {e}") from e

        for en, es in pairs:
            en, es = normalize_text(en), normalize_text(es)
            key = leakage_key(en)
            if key in key_split and key_split[key] != split:
                conflicts.add(key)
            key_split[key] = split
            if split != "train":
                pinned_pairs.add((en, es))

    return key_split, pinned_pairs, len(conflicts)


def hash_split(key: str, seed: int, val_frac: float, test_frac: float) -> str:
    """
    Assign a sentence to a split from a hash of its key.
        - The same key and seed always give the same split, whatever else is in the data
    """
    digest = hashlib.md5(f"{seed}:{key}".encode("utf-8")).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64  # uniform in [0, 1)
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


# ---------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------


class SplitWriters:
    """Writes each pair to the joined split file and to that split's per-source file."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.files = {}
        self.counts: Counter = Counter()  # (split, source) -> pairs written

    def write(self, split: str, source: str, en: str, es: str) -> None:
        line = f"{en}\t{es}\n"
        for name in (split, f"{split}_{source}"):
            if name not in self.files:
                self.files[name] = open(self.out_dir / f"{name}.tsv", "w", encoding="utf-8", newline="\n")
            self.files[name].write(line)
        self.counts[(split, source)] += 1

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def verify_outputs(out_dir: Path, expected: dict[str, int]) -> None:
    """
    Re-read the written split files and check them, rather than trusting what we meant
    to write: the right number of rows, and no English sentence in two splits.
    """
    keys: dict[str, set[str]] = {}
    for split in SPLITS:
        path = out_dir / f"{split}.tsv"
        found: set[str] = set()
        n = 0
        if path.exists():
            with open(path, "r", encoding="utf-8", newline="\n") as f:
                for line_no, line in enumerate(f, start=1):
                    fields = line.rstrip("\n").split("\t")
                    assert len(fields) == 2, f"{path}:{line_no}: expected 2 fields, got {len(fields)}"
                    found.add(leakage_key(fields[0]))
                    n += 1
        assert n == expected[split], f"{split}.tsv has {n} rows, expected {expected[split]}"
        keys[split] = found

    assert not (keys["train"] & keys["val"]), "train/val share an English sentence"
    assert not (keys["train"] & keys["test"]), "train/test share an English sentence"
    assert not (keys["val"] & keys["test"]), "val/test share an English sentence"


# ---------------------------------------------------------------------------------------
# The main pass
# ---------------------------------------------------------------------------------------


def prepare(args: argparse.Namespace) -> None:
    key_split, pinned_pairs, n_conflicts = load_pins(
        {"train": args.pin_train, "val": args.pin_val, "test": args.pin_test}
    )

    writers = SplitWriters(args.out_dir)
    read: Counter = Counter()  # source -> rows read
    dropped: Counter = Counter()  # reason -> rows dropped
    seen: set[int] = set()  # hashes of the (en, es) pairs already kept
    train_per_key: Counter = Counter()  # leakage key -> train pairs kept
    n_total = 0
    t0 = time.perf_counter()

    try:
        for path in args.inputs:
            for en, es, source in iter_rows(path, args.limit):
                n_total += 1
                if n_total % 1_000_000 == 0:
                    print(f"  {n_total:,} rows read ({time.perf_counter() - t0:.0f}s)", file=sys.stderr)
                read[source] += 1

                en, es = normalize_text(en), normalize_text(es)
                key = leakage_key(en)
                split = key_split.get(key) or hash_split(key, args.seed, args.val_frac, args.test_frac)

                # Pairs from the pinned val/test files are the benchmark: never filter them
                if (en, es) not in pinned_pairs:
                    reason = reject_reason(en, es, args.max_chars, args.max_ratio, args.keep_copies)
                    if reason:
                        dropped[reason] += 1
                        continue

                pair_hash = hash((en, es))
                if pair_hash in seen:
                    dropped["duplicate"] += 1
                    continue
                seen.add(pair_hash)

                if split == "train" and args.max_per_sentence:
                    if train_per_key[key] >= args.max_per_sentence:
                        dropped["over per-sentence cap"] += 1
                        continue
                    train_per_key[key] += 1

                writers.write(split, source, en, es)
    finally:
        writers.close()

    expected = {s: sum(n for (sp, _), n in writers.counts.items() if sp == s) for s in SPLITS}
    verify_outputs(args.out_dir, expected)
    report(read, dropped, writers.counts, expected, len(key_split), n_conflicts, time.perf_counter() - t0)


def report(read, dropped, counts, totals, n_pinned_keys, n_conflicts, seconds) -> None:
    n_read = sum(read.values())
    n_kept = sum(totals.values())
    print(f"\nRead {n_read:,} rows in {seconds:.0f}s: " + ", ".join(f"{s} {n:,}" for s, n in sorted(read.items())))

    print("\nDropped, by the first rule that rejected the row:")
    for reason in REASONS + ["duplicate", "over per-sentence cap"]:
        if dropped[reason]:
            print(f"  {reason:24} {dropped[reason]:>12,}  {dropped[reason] / n_read:6.2%}")
    print(f"  {'kept':24} {n_kept:>12,}  {n_kept / n_read:6.2%}")

    print("\nKept, by split and source:")
    sources = sorted({s for _, s in counts})
    print(f"  {'':8}" + "".join(f"{s:>16}" for s in sources) + f"{'total':>16}")
    for split in SPLITS:
        row = "".join(f"{counts[(split, s)]:>16,}" for s in sources)
        print(f"  {split:8}{row}{totals[split]:>16,}")

    if n_pinned_keys:
        print(f"\n{n_pinned_keys:,} pinned sentences; {n_conflicts:,} were in more than one pinned file")
    print("\nChecked the written files: row counts match and no sentence is in two splits.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path,
                   help="one or more preprocessed TSV files (en | es | source). Put the source you "
                        "prefer for duplicate pairs first")
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "prepared",
                   help="where to write the splits (default: data/prepared). Can't be data/ itself")
    p.add_argument("--force", action="store_true",
                   help="replace the split files already in --out-dir")
    for split in SPLITS:
        p.add_argument(f"--pin-{split}", type=Path, default=None, metavar="TSV",
                       help=f"a 2-column en<TAB>es file whose sentences must stay in {split}")
    p.add_argument("--val-frac", type=float, default=0.002,
                   help="share of unpinned sentences sent to val (default: 0.002)")
    p.add_argument("--test-frac", type=float, default=0.002,
                   help="share of unpinned sentences sent to test (default: 0.002)")
    p.add_argument("--seed", type=int, default=0, help="seed of the hash split (default: 0)")
    p.add_argument("--max-chars", type=int, default=200,
                   help="drop pairs where either side is longer (default: 200)")
    p.add_argument("--max-ratio", type=float, default=3.0,
                   help="drop pairs where one side is this many times longer (default: 3.0)")
    p.add_argument("--keep-copies", action="store_true",
                   help="keep pairs where the Spanish is the English again (dropped by default)")
    p.add_argument("--max-per-sentence", type=int, default=5,
                   help="most train pairs kept per English sentence, 0 for no cap (default: 5)")
    p.add_argument("--limit", type=int, default=None,
                   help="only read the first N lines of each input, to try things out")
    args = p.parse_args()

    if not (0 <= args.val_frac and 0 <= args.test_frac and args.val_frac + args.test_frac < 1):
        p.error("--val-frac and --test-frac must be >= 0 and sum to less than 1")
    if args.max_per_sentence < 0:
        p.error("--max-per-sentence can't be negative")
    return args


def main() -> None:
    args = parse_args()

    if args.out_dir.resolve() == DATA_DIR.resolve():
        raise SystemExit("--out-dir can't be the data folder itself: it holds the existing train/val/test.tsv")

    try:
        check_inputs(args.inputs)
        for split in SPLITS:
            pin = getattr(args, f"pin_{split}")
            if pin is not None and not pin.is_file():
                raise FormatError(f"--pin-{split}: {pin}: no such file")
    except FormatError as e:
        raise SystemExit(f"error: {e}")

    # Refuse to mix new splits with the files of an earlier run
    args.out_dir.mkdir(parents=True, exist_ok=True)
    old = [f for f in args.out_dir.iterdir() if OUTPUT_FILE_RE.fullmatch(f.name)]
    if old and not args.force:
        raise SystemExit(f"{args.out_dir} already has split files, pass --force to replace them")
    for f in old:
        f.unlink()

    try:
        prepare(args)
    except FormatError as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
