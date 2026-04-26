# 02 — Feasibility Study

## Data feasibility
- **Public corpora**: Financial PhraseBank (Malo et al., 2014, ~5k labeled sentences), FiQA-2018 sentiment, and FinancialPhraseBank-extension cover the labeled-sentiment shape; FinBERT was trained on a similar mix.
- **Synthetic backstop**: this repo ships a templated generator (`src/finnews_signal/data.py`) that produces ≥ 50,000 headlines across ~50 tickers and ~1,000 trading days, with controlled sentiment cues and a paired synthetic price panel.
- **Real-data plug-in**: production stack pulls from a Refinitiv / Bloomberg news feed (loader stub `load_real_headlines`) and a price panel (loader stub `load_real_prices`).

## Modeling feasibility
- **Production**: FinBERT (Yang et al., 2020) fine-tuned on the public sentiment corpora plus an in-house labeled subset. 3-class macro-F1 ≥ 0.85 is achievable per published results.
- **Notebook fallback**: TF-IDF (1-2 grams, sublinear TF, English stopwords) + multinomial `LogisticRegression`. 0.65-0.75 macro-F1 on the synthetic corpus.
- **Signal**: per-(ticker, day) sentiment aggregation = mean(predicted scores), rescaled to [-1, +1].

## Operational feasibility
- Inference path: classify headline → score in {-1, 0, +1} with confidence → daily aggregate per ticker → expose as `/analyze` (single headline) and `/backtest/{ticker}` (equity curve).
- API: FastAPI.
- UI: Next.js + Tailwind, single-page demo with a ticker input + recent headlines panel + portfolio backtest chart.

## Compliance & ethics
- **No client data, no PM positions**.
- **Decision-aid disclaimer** in every API response.
- **Backtest caveats** — synthetic prices, no slippage / commission, no borrow costs (long-only). Production must rerun on real numbers.
- **Model risk** — sentiment ≠ direction; noise headlines may contain spurious cues. The eval notebook reports both classification F1 and a turnover-aware IR to give the analyst both views.

## Decision
GO. Synthetic-first, fallback-first design. Production swap to FinBERT touches only `src/finnews_signal/serve.py`.
