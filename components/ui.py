"""Reusable Streamlit widgets for CareerMatch pages."""
from __future__ import annotations

from collections.abc import Sequence

import streamlit as st


def page_header(title: str, subtitle: str | None = None, icon: str | None = None) -> None:
    """Render a consistent page title + optional subtitle."""
    heading = f"{icon}  {title}" if icon else title
    st.title(heading)
    if subtitle:
        st.caption(subtitle)


def category_badge(category: str | None) -> str:
    """Return a Markdown badge string for a category."""
    label = (category or "Uncategorized").strip() or "Uncategorized"
    return f"`{label}`"


def score_meter(score: float, label: str = "Match") -> None:
    """Render a clamped 0..1 progress bar with a percentage caption."""
    value = max(0.0, min(1.0, float(score)))
    st.progress(value, text=f"{label}: {value * 100:.1f}%")


def render_top_k(items: Sequence[dict], title: str = "Top categories") -> None:
    """Render a ranked list of ``{category, confidence}`` items."""
    if not items:
        st.info("No categories to show.")
        return
    st.markdown(f"**{title}**")
    for item in items:
        name = item.get("category") or item.get("predicted_category") or "—"
        confidence = float(item.get("confidence", 0.0))
        score_meter(confidence, label=str(name))


def render_job(job: dict, score_key: str | None = None, description_chars: int = 320) -> None:
    """Render a single job card inside a bordered container."""
    title = str(job.get("job_title") or "Untitled role")
    company = str(job.get("company_name") or "").strip()
    category = str(job.get("source_job_category") or "").strip()
    source = str(job.get("source_name") or "").strip()
    posted = str(job.get("posting_date") or "").strip()
    description = str(job.get("job_description") or "").strip()

    with st.container(border=True):
        header = title
        if company:
            header = f"{title} — {company}"
        st.markdown(f"**{header}**")

        meta_bits = []
        if category:
            meta_bits.append(category_badge(category))
        if source:
            meta_bits.append(f"source: {source}")
        if posted:
            meta_bits.append(f"posted: {posted}")
        if meta_bits:
            st.caption(" · ".join(meta_bits))

        score = job.get(score_key) if score_key else None
        if score is None:
            score = job.get("match_score", job.get("score"))
        if score is not None:
            score_meter(float(score))

        matched = job.get("matched_terms")
        if matched:
            st.caption("Matched: " + ", ".join(str(t) for t in matched[:8]))

        if description:
            snippet = description[:description_chars]
            if len(description) > description_chars:
                snippet += "…"
            st.markdown(snippet)


def resume_input(
    label: str = "Paste your resume",
    key: str = "resume_input",
    height: int = 280,
    value: str = "",
) -> str:
    """Render a resume text area and return its contents."""
    return st.text_area(label, value=value, height=height, key=key)
