# 04 — Evaluation Plan

## Held-out split
- Time-based: train on the first 70% of trading days, dev on the next 15%, test on the last 15%.
- Stored as `data/processed/{train,dev,test}.parquet`.

## Headline metrics

| Metric | Definition | Target |
|--------|------------|-------:|
| Sentiment macro-F1 | unweighted mean F1 over `{bearish, neutral, bullish}` | ≥ 0.85 (prod), ≥ 0.65 (fallback) |
| Top-quintile IR (annualised) | (mean spread / std spread) × sqrt(252) | ≥ 0.9 |
| Strategy Sharpe | long-only top-quintile, daily | ≥ 1.1 |
| Max drawdown | of the long-only equity curve | better than -12% |
| Hit rate | % of top-quintile signals where next-day return > 0 | ≥ 0.55 |

## Subgroup audit
- Per-source macro-F1 to ensure no single news source is systematically mis-scored.
- Per-event-type IR to ensure the signal isn't driven entirely by one event family (e.g., only earnings).

## Robustness
- Walk-forward validation: roll the train/test boundary forward in 1-month steps; report median Sharpe across windows.
- Turnover audit: average daily turnover should remain below 50% to keep transaction costs realistic in the production overlay.

## Caveats
- Synthetic prices in the notebook backtest. Production must rerun against real prices and include slippage + commission.
- Long-only — short signals are produced but not back-tested in the demo.

## Final takeaway
The eval notebook (`notebooks/04_eval.ipynb`) reports each of the metrics above and overlays the equity curve against an equal-weight benchmark over the same universe.
