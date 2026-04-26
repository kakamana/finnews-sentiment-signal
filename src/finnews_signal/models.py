"""Training + persistence for the sentiment fallback classifier.

Run as:

    python -m finnews_signal.models
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import PROCESSED
from .features import build_text_pipeline

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_sentiment_classifier(texts: pd.Series, labels: pd.Series, C: float = 1.0) -> Pipeline:
    pipe = Pipeline(
        steps=[
            ("vec", build_text_pipeline().named_steps["tfidf"]),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    class_weight="balanced",
                    multi_class="multinomial",
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipe.fit(texts, labels)
    return pipe


def evaluate(model: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    return dict(macro_f1=float(f1_score(y_test, y_pred, average="macro")))


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def _main():
    parquet = PROCESSED / "headlines.parquet"
    if not parquet.exists():
        raise SystemExit(
            f"missing {parquet}. Run `python -m finnews_signal.data` first."
        )
    df = pd.read_parquet(parquet)
    X_train, X_test, y_train, y_test = train_test_split(
        df["headline"], df["sentiment_label"],
        test_size=0.20, random_state=0, stratify=df["sentiment_label"],
    )
    model = train_sentiment_classifier(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print(f"macro-F1 (held-out): {metrics['macro_f1']:.3f}")
    save_path = save(model, "sentiment_clf.joblib")
    print(f"saved -> {save_path}")


if __name__ == "__main__":
    _main()
