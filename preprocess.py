from datasets import load_dataset
import pandas as pd

dataset = load_dataset(
    "XJCEO/Bloomberg_Financial_News",
    split="train",
    streaming=True
)

rows = list(dataset.shuffle(
    seed=42,
    buffer_size=10000
).take(20000))

df = pd.DataFrame(rows)

print("Available columns:", df.columns.tolist())

df = df[["Headline", "Article", "Date", "Link"]]
df.columns = ["title", "text", "date", "url"]

df = df.dropna(subset=["title", "text"])
df = df.drop_duplicates(subset=["title", "text"])
df = df.reset_index(drop=True)

df["id"] = df.index

df.to_csv("data/articles.csv", index=False)

print("Total articles:", len(df))
print(df.head())
