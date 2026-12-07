"""
Python utility to preprocess english-spanish translation data files from different sources
into a common pre-processed format.

The resulting format is a TSV, where the columns are

    en | es | source
"""

import pandas as pd
import csv
import argparse
from pathlib import Path


def preprocess_tatoeba(path: Path) -> pd.DataFrame:
    """
    Drop the attribution column, and add tatoeba as the source
    """
    df = pd.read_csv(
        path,
        delimiter="\t",
        header=None,
        quoting=csv.QUOTE_NONE,
        names=["en", "es", "attr"],
        keep_default_na=False,
    )
    df = df[["en", "es"]]
    df["source"] = "tatoeba"

    return df


def preprocess_opensubtitle(path: Path) -> pd.DataFrame:
    """
    Preprocess the opensubtitle supplied data
    """
    df = pd.read_csv(
        path,
        delimiter="\t",
        header=None,
        quoting=csv.QUOTE_NONE,
        names=["en", "es"],
        keep_default_na=False,
    )

    # Strip any leading hyphen
    df = df.replace(r"^-+\s*(?=\D)", "", regex=True)

    df["source"] = "opensubtitle"

    return df


# One entry per supported source. Supporting a new source means writing a
# preprocess_* function and adding it here: the CLI picks it up from the keys
PREPROCESSORS = {
    "tatoeba": preprocess_tatoeba,
    "opensubtitle": preprocess_opensubtitle,
}

DATA_DIR = Path(__file__).parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "source",
        choices=sorted(PREPROCESSORS),
        help="which kind of raw file the input is",
    )
    parser.add_argument("input", type=Path, help="path to the raw input file")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write the processed TSV (default: data/processed/<source>.tsv)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite the output file if it already exists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out or DATA_DIR / "processed" / f"{args.source}.tsv"

    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists, pass --force to overwrite it")
    out.parent.mkdir(parents=True, exist_ok=True)

    df = PREPROCESSORS[args.source](args.input)

    # QUOTE_NONE: write the text as it is, with no CSV quoting around sentences
    # containing '"'. A tab inside a sentence makes this raise, rather than silently
    # corrupting the file
    df.to_csv(out, sep="\t", header=False, index=False, quoting=csv.QUOTE_NONE)
    print(f"Wrote {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
