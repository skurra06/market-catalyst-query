from pathlib import Path
import subprocess
import sys
import pandas as pd

data = Path("data")
data.mkdir(exist_ok=True)

articles = data / "articles.csv"

if articles.exists():
    df = pd.read_csv(articles)
    if len(df) > 20000 and "source" in df.columns:
        print("Merged dataset already exists.")
        print(f"Total articles: {len(df):,}")
        sys.exit(0)

subprocess.run(
    [sys.executable, "preprocess.py"],
    check=True
)

from expand_dataset import download_ai

download_ai()

old = pd.read_csv("data/articles.csv")
new = pd.read_csv("data/ai_news.csv")

old["source"] = "Bloomberg"
old["dataset"] = "Bloomberg"

new = new.dropna(subset=["title", "text", "date"])
new = new.drop_duplicates(subset=["title", "text"])
new = new[~new["title"].isin(old["title"])]

combined = pd.concat([old, new], ignore_index=True)
combined["id"] = combined.index

combined.to_csv(articles, index=False)

cache = data / "embeddings.npy"
if cache.exists():
    cache.unlink()

print(f"Total articles: {len(combined):,}")
print("Dataset setup complete.")
print("Embeddings will be generated on first launch.")
