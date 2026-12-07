"""Ranking utilities for CareerMatch job retrieval.

The default ranking is TF-IDF cosine similarity between the query and each
document, optionally boosted by exact keyword hits and title matches.  Scores
are normalized to ``[0, 1]`` where possible so callers can compare results.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..classification.preprocessing import clean_resume, technical_tokenizer
from ..recommendation.similarity import rank_by_similarity


@dataclass
class RankedDocument:
    """A single ranked result."""

    index: int
    score: float
    document: str = ""
    matched_terms: list[str] = field(default_factory=list)


def tokenize(text: str) -> list[str]:
    """Lowercase technical tokenization used across ranking."""
    return technical_tokenizer(clean_resume(text))


def keyword_overlap(query: str, document: str) -> float:
    """Fraction of distinct query terms that appear in ``document``."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    doc_terms = set(tokenize(document))
    return len(query_terms & doc_terms) / len(query_terms)


def matched_terms(query: str, document: str) -> list[str]:
    """Sorted list of query terms found in ``document``."""
    query_terms = set(tokenize(query))
    doc_terms = set(tokenize(document))
    return sorted(query_terms & doc_terms)


def title_boost(query: str, title: str, weight: float = 0.15) -> float:
    """Extra score when query terms appear in a title."""
    return weight * keyword_overlap(query, title)


def normalize_scores(scores: Sequence[float]) -> list[float]:
    """Min-max normalize scores into ``[0, 1]`` (constant input -> zeros)."""
    values = [float(s) for s in scores]
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-12:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def rank_documents(
    query: str,
    documents: Sequence[str],
    top_k: int | None = None,
    titles: Sequence[str] | None = None,
    title_boost_weight: float = 0.15,
    keyword_weight: float = 0.10,
    min_score: float = 0.0,
) -> list[RankedDocument]:
    """Rank ``documents`` against ``query``.

    Final score = TF-IDF cosine + ``keyword_weight`` * keyword overlap +
    title boost (when ``titles`` is provided).  Results are sorted by score
    descending and truncated to ``top_k``.
    """
    base = rank_by_similarity(query, documents, top_k=None, min_score=0.0)
    base_scores = {idx: score for idx, score in base}

    results: list[RankedDocument] = []
    for idx, doc in enumerate(documents):
        cosine = base_scores.get(idx, 0.0)
        overlap = keyword_overlap(query, doc)
        score = cosine + keyword_weight * overlap
        if titles is not None and idx < len(titles):
            score += title_boost(query, titles[idx], title_boost_weight)
        if score < min_score:
            continue
        results.append(
            RankedDocument(
                index=idx,
                score=float(score),
                document=doc,
                matched_terms=matched_terms(query, doc),
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        results = results[:top_k]
    return results


def rank_jobs(
    query: str,
    jobs: Sequence[dict],
    top_k: int | None = None,
    text_field: str = "job_text",
    title_field: str = "job_title",
) -> list[dict]:
    """Rank job dicts by relevance, attaching a ``score`` to each result."""
    documents = [str(job.get(text_field, "")) for job in jobs]
    titles = [str(job.get(title_field, "")) for job in jobs]
    ranked = rank_documents(query, documents, top_k=top_k, titles=titles)
    output: list[dict] = []
    for item in ranked:
        job = dict(jobs[item.index])
        job["score"] = item.score
        job["matched_terms"] = item.matched_terms
        output.append(job)
    return output
