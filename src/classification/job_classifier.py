"""Job-category classifier for CareerMatch.

Classifies a job posting (title + description) into a job category such as
``Java``, ``DevOps`` or ``QA`` using a trained TF-IDF + LogisticRegression
pipeline.  Train the artifact with ``scripts/train_job_classifier.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .model_io import load_joblib
from .preprocessing import clean_resume

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "job_classifier_pipeline.pkl"

#: Step name used inside the sklearn pipeline.
CLASSIFIER_STEP = "classifier"


def job_text(job_title: str, job_description: str = "") -> str:
    """Combine title + description into the text used for classification."""
    title = clean_resume(job_title or "")
    description = clean_resume(job_description or "")
    return f"{title} {description}".strip()


class JobClassifier:
    """Load a trained pipeline and classify job postings."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Job classifier model not found: {self.model_path}. "
                "Run scripts/train_job_classifier.py first."
            )
        self.pipeline = load_joblib(self.model_path)

    def predict(self, job_title: str, job_description: str = "") -> dict[str, Any]:
        """Return predicted category and its model probability."""
        text = job_text(job_title, job_description)
        if not text:
            raise ValueError("Job text is empty after preprocessing.")

        prediction = str(self.pipeline.predict([text])[0])
        probabilities = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.named_steps[CLASSIFIER_STEP].classes_
        confidence = float(probabilities[list(classes).index(prediction)])

        return {
            "predicted_category": prediction,
            "confidence": confidence,
        }

    def predict_top_k(
        self, job_title: str, job_description: str = "", top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Return the top-k categories ranked by predicted probability."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        text = job_text(job_title, job_description)
        if not text:
            raise ValueError("Job text is empty after preprocessing.")

        probabilities = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.named_steps[CLASSIFIER_STEP].classes_
        ranked_indices = probabilities.argsort()[::-1][:top_k]
        return [
            {"category": str(classes[i]), "confidence": float(probabilities[i])}
            for i in ranked_indices
        ]


_default_classifier: JobClassifier | None = None


def classify_job(job_title: str, job_description: str = "") -> dict[str, Any]:
    """Convenience function for other project modules and the GUI."""
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = JobClassifier()
    return _default_classifier.predict(job_title, job_description)
