"""Job Search page: keyword + TF-IDF ranked job search."""
from __future__ import annotations

import streamlit as st

from components import page_header, render_job
from src.retrieval.search_engine import JobSearchEngine

st.set_page_config(page_title="CareerMatch · Job Search", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading job index…")
def get_engine() -> JobSearchEngine:
    return JobSearchEngine()


page_header(
    "Job Search",
    "Search job titles, descriptions and companies. Ranked by relevance.",
    icon="🔎",
)

try:
    engine = get_engine()
    engine_ready = True
except FileNotFoundError as exc:
    engine_ready = False
    st.error(str(exc))

query = st.text_input(
    "Search query",
    value=st.session_state.get("search_query", ""),
    placeholder="e.g. python backend, kubernetes devops, data scientist…",
    disabled=not engine_ready,
)

category_options = ["(all)"]
source_options = ["(all)"]
if engine_ready:
    category_options += engine.categories
    source_options += engine.sources

filter_col1, filter_col2, filter_col3 = st.columns([2, 2, 1])
with filter_col1:
    category = st.selectbox("Category", category_options)
with filter_col2:
    source = st.selectbox("Source", source_options)
with filter_col3:
    top_k = st.slider("Results", min_value=5, max_value=50, value=10, step=5)

if query.strip():
    st.session_state["search_query"] = query
    with st.spinner("Searching…"):
        results = engine.search(
            query,
            top_k=top_k,
            category=None if category == "(all)" else category,
            source=None if source == "(all)" else source,
        )
    st.caption(f"{len(results)} result(s) for **{query}**")
    if not results:
        st.info("No matching jobs. Try different keywords or clear filters.")
    for job in results:
        render_job(job, score_key="score")
