import streamlit as st
import pandas as pd
import numpy as np
from retrieval import SearchEngine, normalize

st.set_page_config(
    page_title="Market Catalyst Query",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    display: none;
}
[data-testid="stMetric"] {
    background: #151c27;
    border: 1px solid #293344;
    border-radius: 10px;
    padding: 16px 20px;
}
.hero {
    text-align: center;
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 42px;
    letter-spacing: -1.8px;
    margin-bottom: 4px;
}
.hero p {
    color: #94a3b8;
    font-size: 15px;
}
.section-label {
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: 1.5px;
    font-weight: 600;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    return SearchEngine()


st.markdown("""
<div class="hero">
    <div class="section-label">
        FINANCIAL INFORMATION RETRIEVAL
    </div>
    <h1>Market Catalyst Query</h1>
    <p>Discover the news behind market movements.</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading search indexes..."):
    engine = load_engine()

dates = pd.to_datetime(
    engine.df["date"],
    errors="coerce",
    format="mixed",
    utc=True
)

c1, c2, c3 = st.columns(3)

c1.metric("Indexed Articles", f"{len(engine.df):,}")
c2.metric("Retrieval Methods", "03")
c3.metric("Historical Coverage",
          f"{dates.min().year}–{dates.max().year}")

st.write("")

if "search_input" not in st.session_state:
    st.session_state.search_input = ""

if "query" not in st.session_state:
    st.session_state.query = ""

with st.form("search_form", border=False):
    c1, c2 = st.columns([6, 1], vertical_alignment="bottom")

    with c1:
        query = st.text_input(
            "Search financial news",
            placeholder="What caused oil prices to rise?",
            key="search_input"
        )

    with c2:
        submitted = st.form_submit_button(
            "Search",
            type="primary",
            use_container_width=True
        )

if submitted:
    st.session_state.query = query.strip()

c1, c2 = st.columns([3, 1])

with c1:
    method = st.radio(
        "Retrieval method",
        ["BM25", "Semantic", "Hybrid", "Compare All"],
        index=2,
        horizontal=True
    )

with c2:
    k = st.selectbox(
        "Results per method",
        [5, 10, 15, 20]
    )

f1, f2 = st.columns(2)

with f1:
    publishers = st.multiselect(
        "Filter by publisher",
        sorted(engine.df["source"].dropna().unique()),
        placeholder="All publishers"
    )

with f2:
    years = st.slider(
        "Publication year",
        int(dates.min().year),
        int(dates.max().year),
        (int(dates.min().year), int(dates.max().year))
    )

with st.expander("Advanced ranking settings"):
    c1, c2 = st.columns(2)

    with c1:
        alpha = st.slider(
            "BM25 weight",
            0.0, 1.0, 0.5, 0.1
        )
        st.caption(
            f"Semantic weight: {1-alpha:.1f}"
        )

    with c2:
        temporal = st.checkbox(
            "Enable temporal weighting"
        )

        time_weight = st.slider(
            "Recency weight",
            0.0, 0.5, 0.1, 0.05,
            disabled=not temporal
        )

        st.caption(
            "Favors newer articles in the dataset."
        )

st.divider()


def select_query(value):
    st.session_state.search_input = value
    st.session_state.query = value


def display_results(scores):
    if temporal:
        age = (dates.max() - dates).dt.total_seconds()

        recency = np.exp(
            -age.fillna(np.inf).to_numpy()
            / (365 * 24 * 60 * 60)
        )

        scores = (
            (1 - time_weight) * normalize(scores)
            + time_weight * recency
        )

    mask = dates.dt.year.between(years[0], years[1])

    if publishers:
        mask = mask & engine.df["source"].isin(publishers)

    indices = np.flatnonzero(mask.to_numpy())

    if len(indices) == 0:
        st.info("No articles match the selected filters.")
        return

    ranked = indices[np.argsort(scores[indices])[::-1][:k]]

    results = engine.df.iloc[ranked].copy()
    results["score"] = scores[ranked]

    for rank, (_, row) in enumerate(
        results.iterrows(), start=1
    ):
        with st.container(border=True):
            left, right = st.columns([5, 1])

            with left:
                st.markdown(
                    f"**{rank}. {row['title']}**"
                )
                st.caption(
                    f"{row['source']} | {str(row['date'])[:10]}"
                )

            with right:
                st.caption("Relevance score")
                st.markdown(f"**{row['score']:.4f}**")

            text = str(row["text"])

            st.write(
                text[:350] +
                ("..." if len(text) > 350 else "")
            )

            with st.expander("Read article"):
                st.write(text)

                if pd.notna(row["url"]):
                    st.markdown(
                        f"[Original article]({row['url']})"
                    )


query = st.session_state.query

if query:
    st.subheader("Search Results")
    st.caption(f'{k} results per method for "{query}"')

    with st.spinner("Retrieving articles..."):
        bm25 = engine.bm25_scores(query)
        semantic = engine.semantic_scores(query)

        hybrid = (
            alpha * normalize(bm25)
            + (1 - alpha) * normalize(semantic)
        )

    scores = {
        "BM25": bm25,
        "Semantic": semantic,
        "Hybrid": hybrid
    }

    if method == "Compare All":
        tabs = st.tabs(list(scores.keys()))

        for tab, name in zip(tabs, scores):
            with tab:
                display_results(scores[name])
    else:
        display_results(scores[method])

else:
    st.markdown("#### Explore historical market events")
    st.caption("Select an example to start searching.")

    examples = [
        "European debt crisis",
        "Why did oil prices rise?",
        "Federal Reserve interest rates",
        "Monetary policy and inflation",
        "AI stocks",
        "NVIDIA earnings"
    ]

    cols = st.columns(2)

    for i, example in enumerate(examples):
        with cols[i % 2]:
            st.button(
                example,
                use_container_width=True,
                on_click=select_query,
                args=(example,)
            )

    st.write("")

    st.markdown("#### Retrieval Methods")

    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.markdown("**BM25**")
            st.caption(
                "Traditional keyword-based ranking "
                "using term frequency and relevance."
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Semantic**")
            st.caption(
                "Meaning-based retrieval using "
                "sentence embeddings."
            )

    with c3:
        with st.container(border=True):
            st.markdown("**Hybrid**")
            st.caption(
                "Combines keyword relevance "
                "with semantic similarity."
            )

st.divider()

st.caption(
    "Market Catalyst Query · CS 410 · "
    "University of Illinois Urbana-Champaign"
)
