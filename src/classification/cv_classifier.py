"""Inference interface for the CareerMatch resume category classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .model_io import load_joblib
from .preprocessing import clean_resume

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "resume_classifier_pipeline.pkl"


class CVClassifier:
    """Load a trained pipeline and classify raw resume text."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Classifier model not found: {self.model_path}. "
                "Run scripts/train_cv_classifier.py first."
            )
        self.pipeline = load_joblib(self.model_path)

    def predict(self, resume_text: str) -> dict[str, Any]:
        """Return predicted category and its model probability."""
        cleaned_text = clean_resume(resume_text)
        if not cleaned_text:
            raise ValueError("Resume text is empty after preprocessing.")

        prediction = str(self.pipeline.predict([cleaned_text])[0])
        probabilities = self.pipeline.predict_proba([cleaned_text])[0]
        classes = self.pipeline.named_steps["classifier"].classes_
        confidence = float(probabilities[list(classes).index(prediction)])

        return {
            "predicted_category": prediction,
            "confidence": confidence,
        }

    def predict_top_k(self, resume_text: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the top-k categories ranked by predicted probability."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        cleaned_text = clean_resume(resume_text)
        if not cleaned_text:
            raise ValueError("Resume text is empty after preprocessing.")

        probabilities = self.pipeline.predict_proba([cleaned_text])[0]
        classes = self.pipeline.named_steps["classifier"].classes_
        ranked_indices = probabilities.argsort()[::-1][:top_k]
        return [
            {"category": str(classes[i]), "confidence": float(probabilities[i])}
            for i in ranked_indices
        ]


_default_classifier: CVClassifier | None = None


def predict_resume(resume_text: str) -> dict[str, Any]:
    """Convenience function for other project modules and the GUI."""
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = CVClassifier()
    return _default_classifier.predict(resume_text)
