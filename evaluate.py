import pandas as pd
from pathlib import Path
from retrieval import SearchEngine

queries = [
    "European debt crisis",
    "Federal Reserve interest rates",
    "Why did oil prices rise?",
    "Monetary policy and inflation",
    "Gold prices and inflation",
    "Greek government debt",
    "Chinese economic growth",
    "Banking sector financial losses",
    "US unemployment and economic recovery",
    "Housing market recovery",
    "Japanese monetary policy",
    "Global commodity prices",
    "Corporate earnings and stock prices",
    "European banking crisis",
    "Crude oil supply disruptions",
    "AI stocks",
    "NVIDIA earnings",
    "Artificial intelligence investment",
    "Semiconductor chip demand",
    "Microsoft AI investment",
    "Technology company layoffs",
    "AI impact on employment",
    "Data center infrastructure spending",
    "Competition between AI companies",
    "Economic impact of artificial intelligence"
]

Path("results").mkdir(exist_ok=True)

engine = SearchEngine()

methods = {
    "BM25": engine.search_bm25,
    "Semantic": engine.search_semantic,
    "Hybrid": engine.search_hybrid
}

rows = []

for i, query in enumerate(queries, start=1):
    print(f"Evaluating query {i}/25: {query}")

    for method, search in methods.items():
        results = search(query, k=5)

        for rank, (_, article) in enumerate(
            results.iterrows(), start=1
        ):
            rows.append({
                "query_id": i,
                "query": query,
                "method": method,
                "rank": rank,
                "article_id": article["id"],
                "title": article["title"],
                "date": article["date"],
                "source": article.get("source", ""),
                "text": article["text"],
                "score": article["score"]
            })

results = pd.DataFrame(rows)

results.to_csv(
    "results/retrieval_results.csv", index=False
)

labels = results.drop_duplicates(
    subset=["query_id", "article_id"]
).copy()

labels = labels.drop(
    columns=["method", "rank", "score"]
)

labels["relevant"] = -1

labels = labels.sample(
    frac=1, random_state=42
).reset_index(drop=True)

labels.to_csv(
    "results/relevance_labels.csv", index=False
)

print("\nEvaluation generation complete.")
print("Total results:", len(results))
print("Unique judgments:", len(labels))
