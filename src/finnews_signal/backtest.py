"""Event-study + long-only backtest helpers.

Pure pandas + numpy so it runs cleanly inside Dataiku.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ANN = 252


@dataclass
class BacktestResult:
    equity: pd.Series          # index = dates, value = equity curve (start = 1.0)
    daily_returns: pd.Series   # daily portfolio returns
    sharpe: float
    max_drawdown: float
    hit_rate: float
    avg_n_positions: float


def aggregate_signal(headlines_pred: pd.DataFrame) -> pd.DataFrame:
    """Per (ticker, day) confidence-weighted mean predicted sentiment.

    Expects columns: `ts`, `ticker`, `pred_label` (in {-1, 0, +1}), `pred_conf`.
    Returns columns: `ts`, `ticker`, `signal`.
    """
    df = headlines_pred.copy()
    df["weighted"] = df["pred_label"] * df["pred_conf"]
    sig = (
        df.groupby(["ts", "ticker"])
          .agg(signal=("weighted", "mean"), n_headlines=("pred_label", "size"))
          .reset_index()
    )
    return sig


def event_study(headlines_pred: pd.DataFrame) -> pd.DataFrame:
    """Top-quintile vs bottom-quintile next-day return."""
    sig = aggregate_signal(headlines_pred)
    merged = sig.merge(
        headlines_pred[["ts", "ticker", "next_day_return"]].drop_duplicates(["ts", "ticker"]),
        on=["ts", "ticker"], how="left",
    )
    q80 = merged["signal"].quantile(0.80)
    q20 = merged["signal"].quantile(0.20)
    rows = []
    for label, mask in [("top_quintile", merged["signal"] >= q80), ("bottom_quintile", merged["signal"] <= q20), ("middle", (merged["signal"] > q20) & (merged["signal"] < q80))]:
        sub = merged[mask]
        rows.append({
            "bucket": label,
            "n": int(mask.sum()),
            "mean_next_day_return": float(sub["next_day_return"].mean()),
            "std_next_day_return": float(sub["next_day_return"].std()),
        })
    return pd.DataFrame(rows)


def long_only_backtest(
    headlines_pred: pd.DataFrame,
    prices: pd.DataFrame,
    quantile: float = 0.80,
) -> BacktestResult:
    """Equal-weighted long-only on top-quintile signal tickers each day."""
    sig = aggregate_signal(headlines_pred)
    sig["ts"] = pd.to_datetime(sig["ts"])
    prices = prices.copy()
    prices["ts"] = pd.to_datetime(prices["ts"])
    # Need next-day return per (ticker, day): align ticker, lookup ret on day d+1
    prices = prices.sort_values(["ticker", "ts"])
    prices["next_ret"] = prices.groupby("ticker")["ret"].shift(-1).fillna(0.0)
    sig = sig.merge(prices[["ts", "ticker", "next_ret"]], on=["ts", "ticker"], how="left")

    # Compute daily threshold over the rolling cross-sectional distribution.
    # For simplicity we use a global quantile (fast + reproducible).
    threshold = sig["signal"].quantile(quantile)
    chosen = sig[sig["signal"] >= threshold].copy()

    # Equal-weight portfolio per day
    daily_port = chosen.groupby("ts").agg(
        port_ret=("next_ret", "mean"),
        n_positions=("ticker", "nunique"),
    ).sort_index()

    # Carry forward: zero return on no-position days
    all_days = pd.to_datetime(prices["ts"].unique())
    daily_port = daily_port.reindex(sorted(all_days)).fillna({"port_ret": 0.0, "n_positions": 0})

    equity = (1 + daily_port["port_ret"]).cumprod()
    sharpe = (
        daily_port["port_ret"].mean() / max(daily_port["port_ret"].std(), 1e-9) * np.sqrt(ANN)
    )
    drawdown = (equity / equity.cummax() - 1).min()
    hit = float((daily_port["port_ret"] > 0).mean())
    avg_n = float(daily_port["n_positions"].mean())
    return BacktestResult(
        equity=equity,
        daily_returns=daily_port["port_ret"],
        sharpe=float(sharpe),
        max_drawdown=float(drawdown),
        hit_rate=hit,
        avg_n_positions=avg_n,
    )


def annualised_information_ratio(spread_returns: pd.Series) -> float:
    """IR for a daily long-short spread series."""
    if spread_returns.std(ddof=0) == 0:
        return 0.0
    return float(spread_returns.mean() / spread_returns.std(ddof=0) * np.sqrt(ANN))
