# Market Catalyst Query

CS 410: Text Information Systems
University of Illinois Urbana-Champaign
Fall 2026

## Overview

Market Catalyst Query is a financial news retrieval system
that helps users discover news related to market movements,
economic events, and technological developments.

## Features

- Natural language search
- BM25 keyword retrieval
- Semantic retrieval
- Hybrid retrieval
- Side-by-side retrieval comparison
- Publisher and publication year filtering
- Adjustable ranking weights
- Temporal ranking

## Installation

The application was developed and tested using Python 3.14.7.

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

Prepare the dataset:

    python setup_data.py

Launch the application:

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

The first launch may take 5-10 minutes or longer
because document embeddings must be generated.

## Usage

Enter a financial news query, select a retrieval method,
and click Search.

Example queries:

- Why did oil prices rise?
- European debt crisis
- NVIDIA earnings and artificial intelligence
- Semiconductor chip demand

Select Compare All to compare the three retrieval methods.
Use the publisher and year filters to narrow the results.
Advanced ranking settings allow additional ranking adjustments.

## Dataset

The evaluated collection contains 39,989 news articles
covering the years 2006 through 2026.

Sources:

- https://huggingface.co/datasets/XJCEO/Bloomberg_Financial_News
- https://huggingface.co/datasets/MIT-WAL/ai-jobs-news-articles-abstracts

Articles are downloaded, cleaned, deduplicated, and assigned
document identifiers.

The raw datasets and generated embeddings are excluded
from the repository. Dataset availability and contents
depend on the upstream providers.

## Implementation

BM25 uses tokenized article titles and text to calculate
keyword-based relevance scores.

Semantic retrieval uses the all-MiniLM-L6-v2 sentence
transformer to generate normalized document and query
embeddings. Documents are ranked using cosine similarity.

Hybrid retrieval combines min-max normalized BM25 and
semantic scores using an adjustable weighted sum.

The interface is implemented using Streamlit.
Pandas and NumPy support data processing and ranking.

## Project Structure

- app.py: Web interface and ranking controls
- retrieval.py: Retrieval algorithms
- preprocess.py: Bloomberg dataset preprocessing
- expand_dataset.py: Additional dataset acquisition
- merge_datasets.py: Dataset consolidation
- setup_data.py: Dataset preparation
- evaluate.py: Evaluation result generation
- results/: Experimental evaluation metrics

## Evaluation

The experiment used 25 queries, three retrieval methods,
and five results per method.

A total of 375 retrieved results produced 275 unique
query-document pairs.

Mean Precision@5:

| Method | Precision@5 |
|--------|-------------|
| BM25 | 0.952 |
| Semantic | 1.000 |
| Hybrid | 0.984 |

Semantic retrieval achieved the highest measured precision
on the selected evaluation queries.

## Evaluation Reproducibility

The results directory includes the final relevance judgments
and retrieval rankings used in the evaluation.

Precision@5 can be reproduced by joining relevance_judgments.csv
and retrieval_rankings.csv on query_id and article_id, calculating
the mean relevance of the five retrieved articles for each query
and method, and averaging across all 25 queries.

## Limitations

The evaluation uses a limited query set and subjective
relevance judgments. Results should not be interpreted as
guaranteed accuracy for arbitrary queries.

The collection contains historical news rather than a
real-time market news feed.

The system retrieves potentially relevant news but does
not establish causal relationships between news events
and market price movements.

## Application Screenshots

### Main Search Interface

![Search Interface](screenshots/search-interface.png)

### Entering a Search Query

![Search Query](screenshots/search-query.png)

### Comparing Retrieval Results

![Retrieval Comparison](screenshots/retrieval-comparison.png)

### Advanced Ranking Settings

![Advanced Ranking](screenshots/advanced-ranking.png)

## Author

Sashank Kurra

## AI Usage Disclosure

ChatGPT was used to assist with frontend design,
troubleshooting/debugging, implementation guidance, and
certain aspects of Python syntax. All final relevance judgments
were manually reviewed by the author.
