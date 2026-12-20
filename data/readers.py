"""
Helpers for reading the splits written by data/prepare_data.py.
"""


def read_pairs(path) -> list[tuple[str, str]]:
    """
    Read a split file with one "en\\tes" pair per line.
    """
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 2:
                raise ValueError(f"{path}:{line_no}: expected 2 tab-separated fields, got {len(fields)}")
            pairs.append((fields[0], fields[1]))
    return pairs


def read_sentences(path) -> list[str]:
    """
    Read a split file and return the English and Spanish sentences as one flat list,
    without the tab separator.
    """
    return [s for pair in read_pairs(path) for s in pair]
