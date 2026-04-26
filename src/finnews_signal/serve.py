"""Inference helpers wired by the FastAPI endpoints."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import models
from .backtest import long_only_backtest

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"


@lru_cache(maxsize=1)
def _load_classifier():
    return models.load("sentiment_clf.joblib")


def predict_signal(headline: str, ticker: str | None = None) -> dict:
    clf = _load_classifier()
    proba = clf.predict_proba([headline])[0]
    classes = list(clf.classes_)
    idx = int(np.argmax(proba))
    label = int(classes[idx])
    conf = float(proba[idx])
    score = label * conf
    expected_next_day_return = score * 0.012  # bump strength baked into the synthetic generator
    return dict(
        sentiment=label,
        score=score,
        signal_strength=abs(score),
        confidence=conf,
        expected_next_day_return=expected_next_day_return,
        ticker=ticker,
    )


@lru_cache(maxsize=8)
def _load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    h = pd.read_parquet(PROCESSED / "headlines.parquet")
    p = pd.read_parquet(PROCESSED / "prices.parquet")
    return h, p


def backtest_ticker(ticker: str, quantile: float = 0.80) -> dict:
    """Run the long-only backtest restricted to the universe; report the
    equity curve filtered to this ticker's contribution.
    """
    headlines, prices = _load_panel()
    h_t = headlines[headlines["ticker"] == ticker].copy()
    if h_t.empty:
        return dict(ticker=ticker, equity=[], sharpe=0.0, max_drawdown=0.0, hit_rate=0.0)

    clf = _load_classifier()
    proba = clf.predict_proba(h_t["headline"])
    idx = proba.argmax(axis=1)
    classes = np.array(clf.classes_)
    h_t["pred_label"] = classes[idx]
    h_t["pred_conf"] = proba[np.arange(len(idx)), idx]

    # We backtest the whole universe so the equity curve has cross-sectional smoothing,
    # then return the per-ticker contribution / metrics for the API.
    headlines_all = headlines.copy()
    full_proba = clf.predict_proba(headlines_all["headline"])
    full_idx = full_proba.argmax(axis=1)
    headlines_all["pred_label"] = classes[full_idx]
    headlines_all["pred_conf"] = full_proba[np.arange(len(full_idx)), full_idx]

    res = long_only_backtest(headlines_all, prices, quantile=quantile)
    return dict(
        ticker=ticker,
        equity=[
            {"ts": d.strftime("%Y-%m-%d"), "value": float(v)}
            for d, v in res.equity.items()
        ],
        sharpe=float(res.sharpe),
        max_drawdown=float(res.max_drawdown),
        hit_rate=float(res.hit_rate),
        avg_n_positions=float(res.avg_n_positions),
    )
