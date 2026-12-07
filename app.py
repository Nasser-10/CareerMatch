"""CareerMatch — AI-powered resume classification, job search & matching.

Streamlit entry point.  Run with::

    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from components import page_header

st.set_page_config(
    page_title="CareerMatch",
    layout="wide",
    initial_sidebar_state="expanded",
)

page_header(
    "CareerMatch",
    "Match resumes to jobs with NLP — classify your profile, search jobs, get recommendations.",
)

st.markdown(
    """
CareerMatch turns free-text resumes into structured insight and connects
candidates with relevant jobs.

**What you can do here**

-  **Profile** — paste or upload a resume (**PDF, DOCX, or TXT**) and see
  its predicted category plus confidence, powered by a TF-IDF +
  LogisticRegression classifier.
-  **Job Search** — keyword + TF-IDF search over 27k+ IT job postings,
  with category and source filters.
-  **Recommendations** — get the jobs most similar to your resume, ranked
  by TF-IDF cosine similarity.
"""
)

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Profile")
    st.caption("Classify your resume into a career category.")
    st.page_link("pages/1_Profile.py", label="Open Profile")
with col2:
    st.subheader("Job Search")
    st.caption("Search job titles and descriptions.")
    st.page_link("pages/2_Job_Search.py", label="Open Job Search")
with col3:
    st.subheader("Recommendations")
    st.caption("Jobs matched to your resume.")
    st.page_link("pages/3_Recommendations.py", label="Open Recommendations")

st.divider()

with st.sidebar:
    st.header("CareerMatch")
    st.markdown(
        "Use the pages above to build your profile, search jobs and get "
        "personalized recommendations."
    )
    st.markdown("---")
    st.caption("Data: Resume dataset + historical IT jobs + job-resume fit.")
