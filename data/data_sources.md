# Data Sources

## Repo-included (synthetic)
- `src/finnews_signal/data.py` — runnable as `python -m finnews_signal.data`. Writes:
  - `data/processed/headlines.parquet` (≥ 50,000 rows)
  - `data/processed/prices.parquet`    (~50 tickers × ~1,000 days)

## Production / real data (not in repo)
- **Financial PhraseBank** — Malo et al., 2014 — CC-BY-NC-SA-3.0 — labeled sentence sentiment.
- **FiQA-2018** — sentiment + microblog data.
- **Refinitiv Eikon / Bloomberg news feed** — production headline source (licensed).
- **Real prices** — Refinitiv tick / Bloomberg / Quandl (licensed).

## Privacy / compliance
- No client data, no real positions.
- Real-data swap requires a market-data licence and an internal model-risk sign-off.
