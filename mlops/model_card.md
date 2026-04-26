# Model Card — Financial News Sentiment Signal

## Intended use
Research signal for buy-side analysts. Maps a financial headline to a sentiment score grounded in next-day return. Surfaces the strongest signals first; never auto-trades, never auto-allocates.

## Production stack
- **Classifier**: FinBERT (`yiyanghkust/finbert-tone` or `ProsusAI/finbert`) fine-tuned on Financial PhraseBank + FiQA + an in-house labeled set.
- **Output**: 3-class softmax → `{bearish, neutral, bullish}`.

## Notebook stand-in (Dataiku-friendly, CPU)
- TF-IDF (1-2 grams, sublinear TF, English stopwords) + multinomial `LogisticRegression`.
- Same `serve.predict_signal` contract.

## Training data
- Synthetic templated corpus (≥ 50,000 headlines, ~50 tickers, ~1,000 trading days) for the public repo.
- Production stack additionally consumes Financial PhraseBank, FiQA, and a private historical news archive (licensed).

## Backtest assumptions (notebook + UI)
- **Synthetic prices**, generated with a controlled link to the synthetic gold sentiment.
- No fees / slippage / borrow costs.
- Long-only, equal-weighted on the top-quintile signal each day.
- Performance metrics (Sharpe, max drawdown, IR) are *proof of pipeline*, not a forecast of real-market alpha. Production must rerun on real prices and include execution costs.

## Metrics (held-out test, to be filled)
| Metric | Target |
|--------|--------|
| Sentiment macro-F1 | ≥ 0.85 (prod) / ≥ 0.65 (fallback) |
| Top-quintile IR | ≥ 0.9 |
| Strategy Sharpe (long-only) | ≥ 1.1 |
| Max drawdown | better than -12% |
| Hit rate | ≥ 55% |

## Limitations
- English headlines only.
- No macro / sector classification — every headline is treated as ticker-specific.
- Synthetic backtest cannot replace real-market validation.

## Ethical considerations
- Decision-aid disclaimer in every API response.
- Output is research, not investment advice.

## Retraining
- Quarterly retrain. Trigger early on a >5-pt drop in macro-F1 or a >2-month drop in rolling Sharpe.

## Ownership
- On-call DS: Asad
- Runbook: `mlops/runbook.md` (TBD)
