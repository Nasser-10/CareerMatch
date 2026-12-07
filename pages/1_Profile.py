"""Profile page: classify a resume into a career category."""
from __future__ import annotations

import streamlit as st

from components import page_header, render_top_k, resume_input
from src.classification.cv_classifier import CVClassifier
from src.classification.text_extraction import extract_text

st.set_page_config(page_title="CareerMatch · Profile", page_icon="👤", layout="wide")


@st.cache_resource(show_spinner="Loading resume classifier…")
def get_classifier() -> CVClassifier:
    return CVClassifier()


def read_uploaded_text(uploaded) -> str:
    """Extract text from an uploaded PDF / DOCX / TXT resume."""
    if uploaded is None:
        return ""
    data = uploaded.read()
    return extract_text(data, uploaded.name)


page_header(
    "Your Profile",
    "Paste your resume or upload a PDF, DOCX, or TXT file. We'll predict your career category.",
    icon="👤",
)

try:
    classifier = get_classifier()
    model_ready = True
except FileNotFoundError as exc:
    model_ready = False
    st.error(str(exc))
    st.info("Run `python scripts/train_cv_classifier.py` to train the classifier.")

col_input, col_help = st.columns([2, 1])
with col_input:
    pasted = resume_input(
        "Resume text",
        key="resume_text_input",
        value=st.session_state.get("resume_text", ""),
    )
    uploaded = st.file_uploader(
        "…or upload a resume (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
    )
with col_help:
    st.markdown("**Tips**")
    st.markdown(
        "- Include skills, tools, and experience.\n"
        "- Plain text works best.\n"
        "- Longer resumes give more accurate results."
    )

uploaded_text = read_uploaded_text(uploaded).strip()
resume_text = pasted.strip() or uploaded_text

if st.button("Analyze resume", type="primary", disabled=not model_ready):
    if not resume_text:
        if uploaded is not None:
            st.warning(
                "Couldn't extract text from the uploaded file. "
                "Make sure it's a text-based PDF/DOCX, or paste the resume text instead."
            )
        else:
            st.warning("Please paste your resume text or upload a file first.")
    else:
        with st.spinner("Analyzing…"):
            try:
                prediction = classifier.predict(resume_text)
                top_k = classifier.predict_top_k(resume_text, top_k=5)
            except ValueError as exc:
                st.error(str(exc))
            else:
                # Persist for the Recommendations page.
                st.session_state["resume_text"] = resume_text
                st.session_state["predicted_category"] = prediction["predicted_category"]
                st.session_state["profile_prediction"] = prediction
                st.session_state["profile_top_k"] = top_k

if st.session_state.get("profile_prediction"):
    prediction = st.session_state["profile_prediction"]
    st.success(
        f"Predicted category: **{prediction['predicted_category']}** "
        f"(confidence {prediction['confidence'] * 100:.1f}%)"
    )
    render_top_k(st.session_state.get("profile_top_k", []), title="Top 5 categories")

    st.divider()
    st.page_link(
        "pages/3_Recommendations.py",
        label="Get job recommendations for this resume →",
        icon="🎯",
    )
