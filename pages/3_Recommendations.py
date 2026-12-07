"""Recommendations page: jobs matched to a resume."""
from __future__ import annotations

import streamlit as st

from components import page_header, render_job, resume_input, score_meter
from src.classification.cv_classifier import CVClassifier
from src.recommendation.recommender import JobRecommender

st.set_page_config(page_title="CareerMatch · Recommendations", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner="Loading job index…")
def get_recommender() -> JobRecommender:
    return JobRecommender()


@st.cache_resource(show_spinner="Loading resume classifier…")
def get_classifier() -> CVClassifier:
    return CVClassifier()


page_header(
    "Recommendations",
    "Jobs ranked by TF-IDF similarity to your resume.",
    icon="🎯",
)

try:
    recommender = get_recommender()
    rec_ready = True
except FileNotFoundError as exc:
    rec_ready = False
    st.error(str(exc))

# Default to the resume saved on the Profile page.
default_resume = st.session_state.get("resume_text", "")
resume_text = resume_input(
    "Resume text",
    key="rec_resume_input",
    value=default_resume,
    height=240,
).strip()

category_options = ["(all)"]
if rec_ready:
    category_options += recommender.categories

filter_col1, filter_col2 = st.columns([2, 1])
with filter_col1:
    category = st.selectbox("Filter by job category", category_options)
with filter_col2:
    top_k = st.slider("Number of recommendations", min_value=3, max_value=30, value=10, step=1)

if st.button("Recommend jobs", type="primary", disabled=not rec_ready):
    if not resume_text:
        st.warning("Please paste a resume, or analyze one on the Profile page first.")
    else:
        with st.spinner("Finding matching jobs…"):
            results = recommender.recommend(
                resume_text,
                top_k=top_k,
                category=None if category == "(all)" else category,
            )

        # Show the predicted resume category as extra context.
        try:
            predicted = get_classifier().predict(resume_text)
            st.info(
                f"Your resume looks like **{predicted['predicted_category']}** "
                f"({predicted['confidence'] * 100:.1f}% confidence)."
            )
        except (FileNotFoundError, ValueError):
            predicted = None

        st.session_state["recommendations"] = results

results = st.session_state.get("recommendations", [])
if results:
    st.caption(f"{len(results)} recommendation(s)")
    for job in results:
        render_job(job, score_key="match_score")
elif rec_ready:
    st.info("Enter your resume and click **Recommend jobs**.")
