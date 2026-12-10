import pandas as pd
import numpy as np
import re
import os
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def tokenize(text):
    return re.findall(r"\b\w+\b", str(text).lower())


def normalize(scores):
    low = np.min(scores)
    high = np.max(scores)

    if high == low:
        return np.zeros_like(scores)

    return (scores - low) / (high - low)


class SearchEngine:

    def __init__(self, data_path="data/articles.csv"):
        self.df = pd.read_csv(data_path)

        self.documents = (
            self.df["title"].fillna("") + " " +
            self.df["text"].fillna("")
        ).tolist()

        print("Building BM25 index...")

        tokenized_docs = [
            tokenize(doc) for doc in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_docs)

        print("BM25 index ready.")
        print("Loading semantic model...")

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2", device="cpu"
        )

        cache_path = "data/embeddings.npy"

        if os.path.exists(cache_path):
            self.embeddings = np.load(cache_path)
        else:
            self.embeddings = None

        if (
            self.embeddings is None or
            len(self.embeddings) != len(self.documents)
        ):
            print("Generating document embeddings...")

            self.embeddings = self.model.encode(
                self.documents,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True
            )

            np.save(cache_path, self.embeddings)

        print("Semantic index ready.")

    def bm25_scores(self, query):
        return self.bm25.get_scores(tokenize(query))

    def semantic_scores(self, query):
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        return self.embeddings @ query_embedding

    def rank_results(self, scores, k):
        indices = np.argsort(scores)[::-1][:k]

        results = self.df.iloc[indices].copy()
        results["score"] = scores[indices]

        return results

    def search_bm25(self, query, k=5):
        scores = self.bm25_scores(query)
        return self.rank_results(scores, k)

    def search_semantic(self, query, k=5):
        scores = self.semantic_scores(query)
        return self.rank_results(scores, k)

    def search_hybrid(self, query, k=5, alpha=0.5):
        bm25 = normalize(self.bm25_scores(query))
        semantic = normalize(self.semantic_scores(query))

        scores = alpha * bm25 + (1 - alpha) * semantic

        return self.rank_results(scores, k)


if __name__ == "__main__":
    engine = SearchEngine()

    while True:
        query = input("\nEnter search query (or quit): ")

        if query.lower() == "quit":
            break

        if not query.strip():
            continue

        methods = {
            "BM25": engine.search_bm25,
            "Semantic": engine.search_semantic,
            "Hybrid": engine.search_hybrid
        }

        for name, search in methods.items():
            print(f"\n===== {name} =====")

            results = search(query)

            for rank, (_, row) in enumerate(
                results.iterrows(), start=1
            ):
                print(f"\n{rank}. {row['title']}")
                print(f"Date: {row['date']}")
                print(f"Score: {row['score']:.4f}")
