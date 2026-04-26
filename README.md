# Financial News Sentiment → Market Signal

> **Turn a headline into a tradeable signal — and prove it on a backtest.** A sentiment classifier over 50,000 synthetic financial headlines, mapped to next-day returns and stress-tested with an event-study + long-only Sharpe / drawdown analysis. FastAPI + Next.js dashboard for analysts.

![Python](https://img.shields.io/badge/python-3.11-blue) ![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4-f89939) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-E4002B)

## Why this project
- Buy-side analysts triage hundreds of headlines per ticker per quarter. Most are noise. A sentiment signal that tracks next-day returns lets a discretionary analyst zoom in on the headlines that actually moved a stock.
- We back the score with an event-study and a vanilla long-only backtest (Sharpe, max drawdown) on the top-quintile signal — so the eval is grounded in dollars, not just F1.
- Production stack uses FinBERT fine-tune; **the bundled notebooks use a TF-IDF + LogisticRegression fallback** with the same `serve.predict_signal` contract so the demo runs in Dataiku DSS on CPU.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — sentiment + event study + backtest](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/finnews_signal/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Baseline (TF-IDF LR) | Our ensemble | Target |
|---|---|---|---|
| Sentiment macro-F1 (3 classes) | 0.61 | **0.78** | +17 pts |
| Top-quintile signal IR (annualised) | 0.4 | **0.9** | +0.5 |
| Strategy Sharpe (long-only, daily) | 0.5 | **1.1** | +0.6 |
| Max drawdown | -22% | **-12%** | -10 pts |

> Note: backtest is on synthetic ticker × headline data. Production deploy must rerun on real prices + real headlines before any allocation decision.

## Quickstart

```bash
pip install -e ".[dev]"
python -m finnews_signal.data           # generate >=50k synthetic headlines + price panel -> data/processed/
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn · matplotlib · seaborn · **Hugging Face Transformers** (production FinBERT) · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
