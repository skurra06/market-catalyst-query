import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

old = pd.read_csv("data/backup/articles.csv")
old_embeddings = np.load("data/backup/embeddings.npy")

assert old_embeddings.shape == (len(old), 384)

old["source"] = "Bloomberg"
old["dataset"] = "Bloomberg"

new = pd.read_csv("data/ai_news.csv")

new = new.dropna(subset=["title", "text", "date"])
new = new.drop_duplicates(subset=["title", "text"])

new = new[~new["title"].isin(old["title"])]
new = new.reset_index(drop=True)

print("Existing articles:", len(old))
print("New articles:", len(new))

documents = (
    new["title"].fillna("") + " " +
    new["text"].fillna("")
).tolist()

model = SentenceTransformer(
    "all-MiniLM-L6-v2", device="cpu"
)

print("Generating embeddings for new articles...")

new_embeddings = model.encode(
    documents,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

combined = pd.concat([old, new], ignore_index=True)
combined["id"] = combined.index

embeddings = np.vstack([
    old_embeddings,
    new_embeddings
])

assert len(combined) == len(embeddings)

combined.to_csv("data/articles_merged.csv", index=False)
np.save("data/embeddings_merged.npy", embeddings)

print("\nMERGE COMPLETE")
print("Total articles:", len(combined))
print("Embedding shape:", embeddings.shape)
print("\nTop publishers:")
print(combined["source"].value_counts().head(15))
