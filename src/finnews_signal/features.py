"""Feature engineering for the financial-news fallback classifier."""
from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

TFIDF_DEFAULT_KWARGS = dict(
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=3,
    max_df=0.95,
    stop_words="english",
)


def build_text_pipeline(**kwargs) -> Pipeline:
    params = {**TFIDF_DEFAULT_KWARGS, **kwargs}
    return Pipeline(steps=[("tfidf", TfidfVectorizer(**params))])


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["headline_len"] = out["headline"].str.len()
    out["word_count"] = out["headline"].str.split().str.len()
    out["mentions_beat"] = out["headline"].str.contains(r"beat", flags=re.IGNORECASE).astype(int)
    out["mentions_miss"] = out["headline"].str.contains(r"miss|disappoint|cut", flags=re.IGNORECASE).astype(int)
    out["mentions_record"] = out["headline"].str.contains(r"record", flags=re.IGNORECASE).astype(int)
    out["mentions_fine"] = out["headline"].str.contains(r"fine|recall|probe", flags=re.IGNORECASE).astype(int)
    return out
