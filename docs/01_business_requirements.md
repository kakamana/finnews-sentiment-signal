# 01 — Business Requirements

## Stakeholder
- **Primary**: discretionary equity analyst at a long-only fund (15-50 names).
- **Secondary**: PM running a top-of-portfolio dashboard; risk team monitoring concentration.

## Problem
The analyst opens the desk every morning to a pile of headlines per name. ~85% are noise (re-reports, syndicated boilerplate, stale guidance). The remaining 15% have real signal — but reading order is tweet-deck random.

## Goal
Score each headline on a -1 / 0 / +1 sentiment scale *grounded in next-day return*. Surface the strongest signals first; let the analyst confirm or reject.

## KPIs
| KPI | Baseline | Target |
|-----|---------:|-------:|
| Median time to "headline review complete" per ticker | 12 min | < 4 min |
| Top-quintile signal IR (annualised, gross) | 0.4 | > 0.9 |
| Strategy Sharpe (long-only follow-the-signal) | 0.5 | > 1.1 |
| Max drawdown | -22% | > -12% |

## Out of scope (v1)
- Trade execution / order-management integration.
- Short side or pairs trading.
- Macro headlines (we only score per-ticker headlines).

## Risks & mitigations
- **Synthetic prices** — the bundled backtest uses synthetic next-day returns wired to the synthetic sentiment label. Production MUST rerun on real prices before any allocation decision. Documented in the model card.
- **Lookahead bias** — the synthetic generator deliberately leaks the gold sentiment into next-day returns; the eval notebook reports the IR on *predicted* sentiment, not gold, to avoid overstating the signal.
- **Decision aid, not decision** — UI and API both surface a disclaimer.
