"""Job search engine for CareerMatch.

Keyword + TF-IDF ranked search over the historical IT job dataset.  The
TF-IDF matrix is built once at construction; queries are cheap transforms.
Supports optional filtering by job category and source.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..classification.preprocessing import clean_resume, technical_tokenizer
from ..recommendation.recommender import DEFAULT_JOBS_PATH, RESULT_FIELDS
from .ranking import tokenize

# Ranking weights (match ranking.rank_documents defaults).
KEYWORD_WEIGHT = 0.10
TITLE_BOOST_WEIGHT = 0.15


def _job_document(row: pd.Series) -> str:
    title = clean_resume(str(row.get("job_title") or ""))
    description = clean_resume(str(row.get("job_description") or ""))
    company = clean_resume(str(row.get("company_name") or ""))
    return f"{title} {description} {company}".strip()


class JobSearchEngine:
    """In-memory keyword + TF-IDF search over job postings."""

    def __init__(
        self,
        jobs_path: str | Path = DEFAULT_JOBS_PATH,
        jobs: pd.DataFrame | None = None,
        max_features: int = 50_000,
    ) -> None:
        self.jobs_path = Path(jobs_path)
        if jobs is not None:
            frame = jobs.copy()
        else:
            if not self.jobs_path.exists():
                raise FileNotFoundError(f"Job dataset not found: {self.jobs_path}")
            frame = pd.read_csv(self.jobs_path)

        frame = frame.fillna("")
        has_text = (
            frame["job_title"].astype(str).str.strip().ne("")
            | frame["job_description"].astype(str).str.strip().ne("")
        )
        self.jobs = frame[has_text].reset_index(drop=True)
        self.documents = [_job_document(row) for _, row in self.jobs.iterrows()]
        self.titles = [str(t) for t in self.jobs.get("job_title", pd.Series(dtype=str))]

        self.vectorizer = TfidfVectorizer(
            tokenizer=technical_tokenizer,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=max_features,
            sublinear_tf=True,
        )
        self.job_matrix = self.vectorizer.fit_transform(self.documents)
        # Precompute tokens once for cheap keyword / title scoring per query.
        self.doc_tokens = [set(tokenize(d)) for d in self.documents]
        self.title_tokens = [set(tokenize(t)) for t in self.titles]

    # ------------------------------------------------------------------ #
    @property
    def categories(self) -> list[str]:
        values = self.jobs.get("source_job_category", pd.Series(dtype=str))
        return sorted({str(v) for v in values if str(v).strip()})

    @property
    def sources(self) -> list[str]:
        values = self.jobs.get("source_name", pd.Series(dtype=str))
        return sorted({str(v) for v in values if str(v).strip()})

    def __len__(self) -> int:
        return len(self.jobs)

    # ------------------------------------------------------------------ #
    def search(
        self,
        query: str,
        top_k: int = 20,
        category: str | None = None,
        source: str | None = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """Search jobs, returning up to ``top_k`` results with a ``score``."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query = (query or "").strip()
        if not query:
            return []

        cleaned_query = clean_resume(query)
        if not cleaned_query or not technical_tokenizer(cleaned_query):
            return []

        candidate_idx = list(range(len(self.jobs)))
        if category:
            mask = (
                self.jobs["source_job_category"].astype(str).str.strip().str.casefold()
                == category.strip().casefold()
            )
            candidate_idx = [i for i in candidate_idx if bool(mask.iloc[i])]
        if source:
            mask = (
                self.jobs["source_name"].astype(str).str.strip().str.casefold()
                == source.strip().casefold()
            )
            candidate_idx = [i for i in candidate_idx if bool(mask.iloc[i])]

        if not candidate_idx:
            return []

        query_vector = self.vectorizer.transform([cleaned_query])
        cosine = cosine_similarity(query_vector, self.job_matrix[candidate_idx]).ravel()
        query_terms = set(tokenize(cleaned_query))
        n_query = len(query_terms) or 1

        scored: list[tuple[int, float, list[str]]] = []
        for pos, idx in enumerate(candidate_idx):
            base = float(cosine[pos])
            doc_hits = query_terms & self.doc_tokens[idx]
            overlap = len(doc_hits) / n_query
            title_hit = len(query_terms & self.title_tokens[idx]) / n_query
            score = base + KEYWORD_WEIGHT * overlap + TITLE_BOOST_WEIGHT * title_hit
            if score < min_score:
                continue
            scored.append((idx, score, sorted(doc_hits)))

        scored.sort(key=lambda item: item[1], reverse=True)
        scored = scored[:top_k]

        results: list[dict] = []
        for rank, (idx, score, terms) in enumerate(scored, start=1):
            row = self.jobs.iloc[idx]
            record = {field: row.get(field, "") for field in RESULT_FIELDS}
            record["job_description"] = str(record["job_description"])
            record["score"] = score
            record["matched_terms"] = terms
            record["rank"] = rank
            results.append(record)
        return results

    def suggest(self, prefix: str, limit: int = 10) -> list[str]:
        """Suggest job titles starting with / containing ``prefix``."""
        prefix = (prefix or "").strip().casefold()
        if not prefix:
            return []
        titles = sorted({t for t in self.titles if t})
        starts = [t for t in titles if t.casefold().startswith(prefix)]
        contains = [t for t in titles if prefix in t.casefold() and t not in starts]
        return (starts + contains)[:limit]


_default_engine: JobSearchEngine | None = None


def search_jobs(
    query: str,
    top_k: int = 20,
    jobs_path: str | Path = DEFAULT_JOBS_PATH,
    category: str | None = None,
    source: str | None = None,
) -> list[dict]:
    """Convenience function using a lazily-built shared search engine."""
    global _default_engine
    if _default_engine is None or Path(jobs_path) != _default_engine.jobs_path:
        _default_engine = JobSearchEngine(jobs_path=jobs_path)
    return _default_engine.search(query, top_k=top_k, category=category, source=source)
