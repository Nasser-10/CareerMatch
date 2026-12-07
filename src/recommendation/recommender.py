"""Job recommendations for CareerMatch.

Given a resume (free text), recommend the most relevant jobs from the
historical IT job dataset using TF-IDF cosine similarity over
``job_title + job_description``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..classification.preprocessing import clean_resume, technical_tokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_JOBS_PATH = (
    ROOT_DIR
    / "data"
    / "raw"
    / "historical_it_job_dataset_v2_privacy_safe_v6_ai_modified_candidate.csv"
)

# Columns exposed in recommendation results.
RESULT_FIELDS = (
    "record_id",
    "source_job_id",
    "source_name",
    "posting_date",
    "job_title",
    "company_name",
    "source_job_category",
    "job_description",
)


def _job_document(row: pd.Series) -> str:
    """Build the text we match a resume against."""
    title = clean_resume(str(row.get("job_title") or ""))
    description = clean_resume(str(row.get("job_description") or ""))
    return f"{title} {title} {description}".strip()  # title weighted 2x


class JobRecommender:
    """Recommend jobs for a resume using TF-IDF cosine similarity."""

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
        # Keep jobs that have at least a title or a description.
        has_text = (
            frame["job_title"].astype(str).str.strip().ne("")
            | frame["job_description"].astype(str).str.strip().ne("")
        )
        self.jobs = frame[has_text].reset_index(drop=True)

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
        self.job_documents = [_job_document(row) for _, row in self.jobs.iterrows()]
        self.job_matrix = self.vectorizer.fit_transform(self.job_documents)

    # ------------------------------------------------------------------ #
    @property
    def categories(self) -> list[str]:
        """Sorted list of known job categories (non-empty)."""
        values = self.jobs.get("source_job_category", pd.Series(dtype=str))
        return sorted({str(v) for v in values if str(v).strip()})

    @property
    def sources(self) -> list[str]:
        """Sorted list of known job sources."""
        values = self.jobs.get("source_name", pd.Series(dtype=str))
        return sorted({str(v) for v in values if str(v).strip()})

    # ------------------------------------------------------------------ #
    def recommend(
        self,
        resume_text: str,
        top_k: int = 10,
        category: str | None = None,
        source: str | None = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """Return the top-k jobs matching ``resume_text``.

        Each result is a dict with the job fields plus ``match_score``
        (cosine similarity in ``[0, 1]``) and ``rank``.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        cleaned = clean_resume(resume_text)
        if not cleaned:
            raise ValueError("Resume text is empty after preprocessing.")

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

        resume_vector = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(resume_vector, self.job_matrix[candidate_idx]).ravel()

        ranked = sorted(
            (
                (candidate_idx[pos], float(score))
                for pos, score in enumerate(scores)
                if float(score) >= min_score
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        results: list[dict] = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            row = self.jobs.iloc[idx]
            record = {field: row.get(field, "") for field in RESULT_FIELDS}
            record["job_description"] = str(record["job_description"])
            record["match_score"] = score
            record["rank"] = rank
            results.append(record)
        return results

    # Backwards-friendly alias.
    def recommend_jobs(self, resume_text: str, top_k: int = 10, **kwargs: object) -> list[dict]:
        return self.recommend(resume_text, top_k=top_k, **kwargs)  # type: ignore[arg-type]


_default_recommender: JobRecommender | None = None


def recommend_jobs(
    resume_text: str,
    top_k: int = 10,
    jobs_path: str | Path = DEFAULT_JOBS_PATH,
    category: str | None = None,
    source: str | None = None,
) -> list[dict]:
    """Convenience function using a lazily-built shared recommender."""
    global _default_recommender
    if _default_recommender is None or Path(jobs_path) != _default_recommender.jobs_path:
        _default_recommender = JobRecommender(jobs_path=jobs_path)
    return _default_recommender.recommend(
        resume_text, top_k=top_k, category=category, source=source
    )
