import pandas as pd
from pathlib import Path

DATA_DR = Path(__file__).parent

df = pd.read_csv(DATA_DR / "manythings_spa_raw.txt", delimiter="\t", header=0, names=["en", "es", "attr"])
df = df[['en', 'es']]

processed = []
for row in df.itertuples():
    processed.append(f"{row.en}\t{row.es}\n")

with open(DATA_DR / "manythings_spa_processed.txt", "w", encoding="utf-8") as f:
    f.writelines(processed)


