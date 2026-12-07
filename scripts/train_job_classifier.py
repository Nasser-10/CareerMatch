"""Train the CareerMatch job-category classifier.

Trains a TF-IDF + LogisticRegression pipeline on the labeled subset of the
historical IT job dataset (rows where ``source_job_category`` is present) and
saves it to ``models/job_classifier_pipeline.pkl`` (loaded by
:class:`src.classification.job_classifier.JobClassifier`).

Usage::

    python scripts/train_job_classifier.py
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

from src.classification.job_classifier import job_text  # noqa: E402
from src.classification.preprocessing import technical_tokenizer  # noqa: E402

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "raw"
    / "historical_it_job_dataset_v2_privacy_safe_v6_ai_modified_candidate.csv"
)
MODEL_PATH = ROOT_DIR / "models" / "job_classifier_pipeline.pkl"

# Ignore extremely rare categories so stratified splitting stays valid.
MIN_SAMPLES_PER_CLASS = 5


def load_training_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["source_job_category"]).copy()
    df["_text"] = [
        job_text(str(t), str(d))
        for t, d in zip(df["job_title"].fillna(""), df["job_description"].fillna(""))
    ]
    df = df[df["_text"].str.strip().ne("")].copy()
    df["_label"] = df["source_job_category"].astype(str).str.strip()

    counts = df["_label"].value_counts()
    keep = counts[counts >= MIN_SAMPLES_PER_CLASS].index
    df = df[df["_label"].isin(keep)].copy()
    return df


def build_pipeline() -> Pipeline:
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
    print(f"Categories: {y.nunique()}  -> {sorted(y.unique())}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"F1 (macro):   {macro_f1:.4f}")
    print(f"F1 (weighted):{weighted_f1:.4f}")
    print("\n" + classification_report(y_test, predictions, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved pipeline -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
