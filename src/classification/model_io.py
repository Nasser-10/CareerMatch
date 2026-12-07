"""Robust loading of scikit-learn / joblib artifacts for CareerMatch.

Models trained in notebooks often pickle helper functions (e.g.
``technical_tokenizer``) under ``__main__``.  Loading them in a fresh process
then fails with ``AttributeError: Can't get attribute ... on __main__``.  This
module re-registers the project's helpers on ``__main__`` before loading.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib

from .preprocessing import clean_resume, technical_tokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"


def _register_main_helpers() -> None:
    """Make project helpers importable as ``__main__.<name>`` for unpickling."""
    main = sys.modules.get("__main__")
    if main is None:
        return
    for name, obj in (
        ("technical_tokenizer", technical_tokenizer),
        ("clean_resume", clean_resume),
    ):
        if not hasattr(main, name):
            try:
                setattr(main, name, obj)
            except (AttributeError, TypeError):
                pass


def load_joblib(path: str | Path):
    """``joblib.load`` with CareerMatch helpers registered on ``__main__``."""
    _register_main_helpers()
    return joblib.load(path)


# ---------------------------------------------------------------------- #
def load_resume_tfidf(models_dir: str | Path = MODELS_DIR):
    """Load notebook-06 ``resume_tfidf.pkl``."""
    return load_joblib(Path(models_dir) / "resume_tfidf.pkl")


def load_resume_classifier(
    models_dir: str | Path = MODELS_DIR,
    which: str = "logistic_regression",
):
    """Load a notebook-06 classifier artifact.

    ``which`` is ``"logistic_regression"`` or ``"naive_bayes"``.
    """
    name = {
        "logistic_regression": "resume_logistic_regression.pkl",
        "naive_bayes": "resume_naive_bayes.pkl",
    }.get(which)
    if name is None:
        raise ValueError(f"Unknown classifier: {which!r}")
    return load_joblib(Path(models_dir) / name)


def load_resume_classifier_parts(
    models_dir: str | Path = MODELS_DIR,
    which: str = "logistic_regression",
):
    """Return ``(tfidf_vectorizer, classifier)`` from notebook-06 artifacts."""
    tfidf = load_resume_tfidf(models_dir)
    classifier = load_resume_classifier(models_dir, which=which)
    return tfidf, classifier
