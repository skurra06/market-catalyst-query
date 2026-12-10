import ast
import pandas as pd
from datasets import load_dataset
from urllib.parse import urlparse

TARGET = 20000


def save_articles(rows, filename):
    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("No usable articles downloaded.")

    df = df.dropna(subset=["title", "text", "date"])
    df = df.drop_duplicates(subset=["title", "text"])
    df = df.reset_index(drop=True)

    df.to_csv(filename, index=False)

    print(f"\nSaved {len(df):,} articles to {filename}")
    print(df["source"].value_counts().head(10))

    return df


def download_financial():
    print("\nDownloading FNSPID financial news...")

    dataset = load_dataset(
        "sabareesh88/FNSPID_external",
        split="train",
        streaming=True
    )

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=20000
    )

    rows = []
    seen = set()

    for item in dataset:
        date = str(item.get("Date") or "")
        title = str(item.get("Article_title") or "").strip()
        text = str(item.get("Article") or "").strip()
        url = str(item.get("Url") or "")
        source = str(item.get("Publisher") or "")

        if not date[:4].isdigit():
            continue

        if not 2015 <= int(date[:4]) <= 2023:
            continue

        if not title or len(text) < 200:
            continue

        key = url or title

        if key in seen:
            continue

        seen.add(key)

        rows.append({
            "title": title,
            "text": text,
            "date": date,
            "url": url,
            "source": source or urlparse(url).netloc,
            "dataset": "FNSPID"
        })

        if len(rows) % 1000 == 0:
            print(f"Financial articles: {len(rows):,}")

        if len(rows) >= TARGET:
            break

    return save_articles(
        rows, "data/financial_news.csv"
    )


def download_ai():
    print("\nDownloading MIT AI news...")

    dataset = load_dataset(
        "MIT-WAL/ai-jobs-news-articles-abstracts",
        split="train",
        streaming=True
    )

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=20000
    )

    rows = []
    seen = set()

    for item in dataset:
        if item.get("document_class") != "news":
            continue

        title = str(item.get("title") or "").strip()
        text = str(item.get("text") or "").strip()
        date = str(item.get("date") or "")

        if not title or len(text) < 200 or not date:
            continue

        metadata = item.get("metadata") or "{}"

        if isinstance(metadata, str):
            try:
                metadata = ast.literal_eval(metadata)
            except (ValueError, SyntaxError):
                metadata = {}

        if not isinstance(metadata, dict):
            metadata = {}

        url = metadata.get("DocumentIdentifier") or ""
        source = metadata.get("SourceCommonName") or ""

        key = url or title

        if key in seen:
            continue

        seen.add(key)

        rows.append({
            "title": title,
            "text": text,
            "date": date,
            "url": url,
            "source": source or urlparse(url).netloc,
            "dataset": "MIT-WAL"
        })

        if len(rows) % 1000 == 0:
            print(f"AI articles: {len(rows):,}")

        if len(rows) >= TARGET:
            break

    return save_articles(
        rows, "data/ai_news.csv"
    )


if __name__ == "__main__":
    financial = download_financial()
    ai = download_ai()

    print("\nDOWNLOAD COMPLETE")
    print(f"Financial news: {len(financial):,}")
    print(f"AI news: {len(ai):,}")
    print(f"Total new articles: {len(financial) + len(ai):,}")
