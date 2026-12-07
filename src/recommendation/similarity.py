"""Text similarity helpers for CareerMatch recommendations and retrieval.

All helpers work on plain text and build TF-IDF representations on the fly.
They return plain Python floats / lists so callers never have to deal with
NumPy scalar types.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..classification.preprocessing import clean_resume, technical_tokenizer


def _vectorizer(**overrides: object) -> TfidfVectorizer:
    """Return a TF-IDF vectorizer configured like notebook 06."""
    params: dict[str, object] = {
        "tokenizer": technical_tokenizer,
        "token_pattern": None,
        "lowercase": False,
        "ngram_range": (1, 2),
        "min_df": 1,
        "sublinear_tf": True,
    }
    params.update(overrides)
    return TfidfVectorizer(**params)  # type: ignore[arg-type]


def cosine_similarity_vectors(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between two 1-D dense vectors."""
    a = np.asarray(vec_a, dtype=float).ravel()
    b = np.asarray(vec_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Vector shape mismatch: {a.shape} vs {b.shape}.")
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / norm)


def tfidf_similarity(text_a: str, text_b: str) -> float:
    """Cosine similarity between two texts using a shared TF-IDF fit."""
    a = clean_resume(text_a)
    b = clean_resume(text_b)
    if not a or not b:
        return 0.0
    if not technical_tokenizer(a) or not technical_tokenizer(b):
        return 0.0
    try:
        matrix = _vectorizer().fit_transform([a, b])
    except ValueError:
        # Empty vocabulary (no usable tokens) -> no similarity.
        return 0.0
    score = float(cosine_similarity(matrix[0], matrix[1])[0, 0])
    return max(0.0, min(1.0, score))


def similarity_score(text_a: str, text_b: str) -> float:
    """Convenience alias for :func:`tfidf_similarity`."""
    return tfidf_similarity(text_a, text_b)


def rank_by_similarity(
    query: str,
    documents: Sequence[str],
    top_k: int | None = None,
    min_score: float = 0.0,
) -> list[tuple[int, float]]:
    """Rank ``documents`` against ``query`` by TF-IDF cosine similarity.

    Returns a list of ``(index, score)`` tuples sorted by descending score,
    where ``index`` refers to the position in ``documents``.
    """
    cleaned_query = clean_resume(query)
    cleaned_docs = [clean_resume(doc) for doc in documents]
    if not cleaned_query or not cleaned_docs:
        return []

    # Drop empty documents but remember their original indices.
    kept = [(i, doc) for i, doc in enumerate(cleaned_docs) if doc]
    if not kept:
        return []

    corpus = [cleaned_query] + [doc for _, doc in kept]
    try:
        matrix = _vectorizer().fit_transform(corpus)
    except ValueError:
        # Empty vocabulary across query + documents.
        return []
    scores = cosine_similarity(matrix[0], matrix[1:]).ravel()

    ranked = [
        (kept[i][0], float(scores[i]))
        for i in range(len(kept))
        if float(scores[i]) >= min_score
    ]
    ranked.sort(key=lambda item: item[1], reverse=True)
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        ranked = ranked[:top_k]
    return ranked


def top_k_similar(
    query_embedding: np.ndarray,
    embeddings: np.ndarray,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """Return ``(index, score)`` for the top-k rows of ``embeddings``."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    matrix = np.asarray(embeddings, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    query = np.asarray(query_embedding, dtype=float).ravel()
    if matrix.size == 0:
        return []
    scores = cosine_similarity(query.reshape(1, -1), matrix).ravel()
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order]
