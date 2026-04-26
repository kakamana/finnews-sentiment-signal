# 03 — Methodology

## Overview

```
headline + ticker
        |
        v
 sentiment classifier   (FinBERT in production / TF-IDF + LR in notebook)
        |
        v
 per-(ticker, day) signal aggregation     mean(predicted score)
        |
        v
 event-study analysis             top vs bottom quintile next-day return
        |
        v
 long-only backtest               equity curve, Sharpe, max drawdown
        |
        v
 /analyze (single headline)  ·  /backtest/{ticker} (equity curve)
```

## Production model
- **FinBERT**: `yiyanghkust/finbert-tone` or `ProsusAI/finbert`, fine-tuned on the union of Financial PhraseBank + FiQA + an in-house labeled set.
- 3-class softmax: `bearish (-1), neutral (0), bullish (+1)`.
- Cross-entropy, AdamW, lr 2e-5, batch 16, 3 epochs.

## Notebook fallback (Dataiku-compatible)
- `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, stop_words='english')`.
- `LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced', multi_class='multinomial')`.
- Same `serve.predict_signal` contract — just a different artifact loaded.

## Signal aggregation
- Each headline `i` for ticker `t` on day `d` gets a predicted label in `{-1, 0, +1}` and a confidence `c_i in [0, 1]`.
- The day-level signal: `s_{t,d} = mean_i(label_i * c_i)` — a confidence-weighted sentiment in `[-1, +1]`.
- Strength tier: `signal_strength = |s_{t,d}|`.

## Event study
- For each (ticker, day, label_class), compute the *next-day return* (`close_{d+1} / close_d - 1`).
- Compare top-quintile (`s_{t,d} >= q80`) vs bottom-quintile (`s_{t,d} <= q20`) returns. Report mean and t-stat.

## Long-only backtest
- Universe: ~50 synthetic tickers.
- Daily signal `s_{t,d}` from headlines published on day `d`.
- Position: `w_{t,d+1} = 1` if `s_{t,d} >= q80`, else 0. Equal-weighted across all positive-signal tickers.
- Fees / slippage assumed 0 in the notebook (caveat in the model card).
- Performance metrics:
  - **Annualised Sharpe**: `mean(daily_ret) / std(daily_ret) * sqrt(252)`.
  - **Max drawdown**: `min(equity / cummax(equity) - 1)`.
  - **Information Ratio (IR)** on the long-short version: top-quintile minus bottom-quintile.

## Math

For the IR on quantile-bucketed predictions:

```
ret_top  = mean(next_day_return | s_{t,d} in top_quintile)
ret_bot  = mean(next_day_return | s_{t,d} in bottom_quintile)
spread   = ret_top - ret_bot
IR_ann   = (mean(spread_d) / std(spread_d)) * sqrt(252)
```

## Note on the Dataiku stand-in
Notebooks use the TF-IDF + LR fallback only. Production swaps in FinBERT — same `predict_signal` contract.
