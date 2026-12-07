import pandas as pd, csv
from pathlib import Path
import random
import unicodedata

SEED = 0

DATA_DIR = Path(__file__).parent
path = DATA_DIR / "manythings_spa_raw.txt"

df = pd.read_csv(
    path,
    delimiter="\t",
    header=None,
    quoting=csv.QUOTE_NONE,
    names=["en", "es", "attr"],
    keep_default_na=False,
)
df = df[["en", "es"]]

# Normalize the strings in the columns so we handle accents correctly
df["en"] = df["en"].apply(lambda s: unicodedata.normalize("NFC", s).strip())
df["es"] = df["es"].apply(lambda s: unicodedata.normalize("NFC", s).strip())

# Drop lines where one or both of the strings has become empty during normalization
df = df[(df["en"] != "") & (df["es"] != "")]

# Drop exact duplicates
df = df.drop_duplicates(subset=["en", "es"])

df = df.reset_index(drop=True)

# Group the rows by unique english phrases, and split the data into train, val and test.
# Each unique English sentence is one group: all of its Spanish translations go to the
# same split, so the model can never see a val/test English sentence during training.
keys = sorted(df["en"].unique())   # sort first so the shuffle doesn't depend on file order
random.Random(SEED).shuffle(keys)  # own generator: doesn't touch the global random state

n = len(keys)
train_end, val_end = int(0.90 * n), int(0.95 * n)
train_keys = set(keys[:train_end])
val_keys = set(keys[train_end:val_end])
test_keys = set(keys[val_end:])

# Assign every pair to the split its English sentence went to
train = df[df["en"].isin(train_keys)]
val = df[df["en"].isin(val_keys)]
test = df[df["en"].isin(test_keys)]

splits = [("train", train, train_keys), ("val", val, val_keys), ("test", test, test_keys)]

for name, split, split_keys in splits:
    print(f"{name:5}: {len(split_keys):6} English sentences, {len(split):6} pairs")

# Write each split as one "en\tes" pair per line. Writing the lines ourselves avoids
# pandas adding CSV quotes around sentences that contain '"'.
for name, split, _ in splits:
    with open(DATA_DIR / f"{name}.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{row.en}\t{row.es}\n" for row in split.itertuples())

# Checks
# 1. No English sentence appears in more than one split
assert not (train_keys & val_keys), "train/val overlap"
assert not (train_keys & test_keys), "train/test overlap"
assert not (val_keys & test_keys), "val/test overlap"

# 2. Every pair went to exactly one split
assert len(train) + len(val) + len(test) == len(df), "pairs lost or duplicated in the split"

# 3. No tabs or newlines inside a sentence, or the .tsv lines would be ambiguous
for col in ("en", "es"):
    assert not df[col].str.contains("[\t\n]", regex=True).any(), f"tab or newline inside an '{col}' sentence"

# 4. Look at a few pairs from each split: check accents and quotes survived
for name, split, _ in splits:
    print(f"\n--- {name} sample ---")
    for row in split.sample(3, random_state=SEED).itertuples():
        print(f"{row.en}  |  {row.es}")
