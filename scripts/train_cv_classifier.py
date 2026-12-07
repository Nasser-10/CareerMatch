"""Train the CareerMatch resume-category classifier.

Builds a single scikit-learn pipeline::

    clean_resume -> TfidfVectorizer -> LogisticRegression

and saves it to ``models/resume_classifier_pipeline.pkl`` (the artifact loaded
by :class:`src.classification.cv_classifier.CVClassifier`).

Usage::

    python scripts/train_cv_classifier.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.classification.preprocessing import clean_resume, technical_tokenizer  # noqa: E402

DATA_PATH = ROOT_DIR / "data" / "processed" / "cleaned_resumes.csv"
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "Resume.csv"
MODEL_PATH = ROOT_DIR / "models" / "resume_classifier_pipeline.pkl"


def load_training_data() -> pd.DataFrame:
    """Load processed resumes if available, else clean the raw dataset."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        text_col = "cleaned_resume" if "cleaned_resume" in df.columns else "Resume_str"
    else:
        df = pd.read_csv(RAW_DATA_PATH)
        text_col = "Resume_str"

    df = df.dropna(subset=[text_col, "Category"]).copy()
    df["_text"] = df[text_col].astype(str).map(clean_resume)
    df = df[df["_text"].str.strip().ne("")].copy()
    df["_label"] = df["Category"].astype(str)
    return df


def build_pipeline() -> Pipeline:
    """TF-IDF (notebook-06 settings) + balanced LogisticRegression."""
    tfidf = TfidfVectorizer(
        tokenizer=technical_tokenizer,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=50_000,
        sublinear_tf=True,
    )
    classifier = LogisticRegression(
        C=5,
        max_iter=3000,
        random_state=42,
        class_weight="balanced",
    )
    return Pipeline([("tfidf", tfidf), ("classifier", classifier)])


def main() -> None:
    df = load_training_data()
    X = df["_text"]
    y = df["_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

    print(f"Training samples: {len(X_train)}  Testing samples: {len(X_test)}")
    print(f"Categories: {y.nunique()}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"F1 (macro):   {macro_f1:.4f}")
    print(f"F1 (weighted):{weighted_f1:.4f}")
    print("\n" + classification_report(y_test, predictions, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved pipeline -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
