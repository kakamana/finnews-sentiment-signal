"""Synthetic financial news + price-panel generator.

Run as:

    python -m finnews_signal.data

Writes:
    data/processed/headlines.parquet  (>=50,000 rows)
    data/processed/prices.parquet     (~50 tickers x ~1,000 trading days)
    data/processed/headlines.csv      (sample of 3000 rows)
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

TICKERS = [
    "ACME", "BLDR", "CYNX", "DRNK", "EVRG", "FLUX", "GLBL", "HRTH", "IRON",
    "JOLT", "KNDR", "LUMA", "MNTL", "NVST", "OPTC", "PRSM", "QNTR", "RVIA",
    "SHRP", "TRIG", "UPLN", "VOLT", "WAVE", "XBLT", "YONI", "ZEPH",
    "AURA", "BORE", "CRTL", "DUNE", "ECHO", "FERN", "GLEN", "HALC",
    "INKT", "JMBL", "KORA", "LITE", "MOSS", "NUKE", "OAKY", "PIXL",
    "QUAR", "RIDE", "SPYR", "TIDE", "ULMR", "VANE", "WICK", "XYLO",
]

EVENT_TYPES = ["earnings", "guidance", "mna", "regulation", "product", "analyst", "macro"]
SOURCES = ["Reuters", "Bloomberg", "WSJ", "MarketWatch", "CNBC", "FT"]
SOURCE_P = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10]

# Templates per (event_type, sentiment).  Sentiment in {-1, 0, +1}.
TEMPLATES: dict[tuple[str, int], list[str]] = {
    ("earnings", +1): [
        "{ticker} beats earnings estimates by {pct}% on stronger {segment} demand.",
        "{ticker} posts record quarterly revenue, raises full-year guidance.",
        "{ticker} earnings top consensus; margins expand to {pct}%.",
    ],
    ("earnings", 0): [
        "{ticker} reports in-line earnings; revenue meets consensus.",
        "{ticker} quarterly results match expectations across segments.",
        "{ticker} reaffirms full-year guidance after Q3 print.",
    ],
    ("earnings", -1): [
        "{ticker} misses earnings; cuts full-year outlook on weakening {segment} demand.",
        "{ticker} posts disappointing quarter, margins compress to {pct}%.",
        "{ticker} earnings come in below consensus; CFO warns of headwinds.",
    ],
    ("guidance", +1): [
        "{ticker} raises FY guidance citing strong order book.",
        "{ticker} pre-announces above-consensus revenue for the quarter.",
        "{ticker} lifts EPS guidance on {segment} momentum.",
    ],
    ("guidance", 0): [
        "{ticker} reiterates prior FY guidance; no change to outlook.",
        "{ticker} maintains long-term targets at investor day.",
        "{ticker} narrows guidance range, mid-point unchanged.",
    ],
    ("guidance", -1): [
        "{ticker} cuts FY guidance after weaker {segment} order trends.",
        "{ticker} pre-announces revenue shortfall, withdraws guidance.",
        "{ticker} lowers EPS outlook, citing FX and input-cost pressure.",
    ],
    ("mna", +1): [
        "{ticker} agrees to acquire {target} for ${amount}B in accretive deal.",
        "{ticker} completes spin-off of {segment}, unlocking value.",
        "{ticker} divests non-core {segment} for ${amount}B premium.",
    ],
    ("mna", 0): [
        "{ticker} reportedly evaluating strategic options for {segment}.",
        "{ticker} extends bid timeline for {target} acquisition.",
    ],
    ("mna", -1): [
        "{ticker} terminates {target} acquisition; antitrust hurdles cited.",
        "{ticker} writes down {segment} unit by ${amount}B.",
        "{ticker} pulls bid for {target} after due-diligence concerns.",
    ],
    ("regulation", +1): [
        "{ticker} wins regulatory approval for {product} in key market.",
        "{ticker} cleared by regulators; investigation closed without action.",
    ],
    ("regulation", 0): [
        "{ticker} responds to routine regulator inquiry on {segment}.",
        "{ticker} publishes annual ESG disclosure under new framework.",
    ],
    ("regulation", -1): [
        "{ticker} hit with ${amount}B fine over {segment} compliance failures.",
        "{ticker} faces antitrust probe in {region} over {segment} practices.",
        "{ticker} regulator orders product recall in {region}.",
    ],
    ("product", +1): [
        "{ticker} unveils next-gen {product}; analysts call it category-defining.",
        "{ticker} launches {product} ahead of schedule; pre-orders strong.",
    ],
    ("product", 0): [
        "{ticker} updates {product} roadmap at user conference.",
        "{ticker} previews {product} pricing for next launch window.",
    ],
    ("product", -1): [
        "{ticker} delays {product} launch by two quarters on supply issues.",
        "{ticker} recalls flagship {product} after defect reports.",
    ],
    ("analyst", +1): [
        "{ticker} upgraded to Buy at major sell-side; PT raised to ${price}.",
        "{ticker} added to Conviction List, target ${price}.",
    ],
    ("analyst", 0): [
        "{ticker} reiterated Hold; PT held at ${price}.",
        "{ticker} initiated at Neutral by {source} desk.",
    ],
    ("analyst", -1): [
        "{ticker} downgraded to Sell; PT cut to ${price}.",
        "{ticker} removed from Top Picks list amid margin concerns.",
    ],
    ("macro", +1): [
        "{ticker} likely to benefit from latest Fed pause, analysts say.",
        "{ticker} sector tailwind from new infrastructure bill.",
    ],
    ("macro", 0): [
        "{ticker} sector reaction muted to today's macro print.",
        "{ticker} performance in-line with sector after CPI release.",
    ],
    ("macro", -1): [
        "{ticker} sees revenue headwind from FX after dollar surge.",
        "{ticker} sector under pressure on rate-hike fears.",
    ],
}

SLOTS = {
    "pct": [str(x) for x in range(2, 30)],
    "segment": ["cloud", "core hardware", "consumer", "retail", "industrial", "EMEA", "APAC", "subscriptions", "logistics"],
    "target": ["NimbusCo", "Helios Industries", "Greenline Group", "BlueOcean Labs", "Vector Systems"],
    "amount": ["1.2", "2.5", "4.8", "7.0", "12.0", "0.6", "0.9"],
    "region": ["the EU", "the UK", "Japan", "Brazil", "the GCC region"],
    "product": ["the X-700", "the AltaPro line", "FluxOS 4", "the Polar series", "VistaCloud"],
    "price": [str(x) for x in range(20, 600, 13)],
    "source": ["MS", "GS", "JPM", "Barclays", "Citi"],
}


def _fill(template: str, ticker: str, source_name: str, rng: random.Random) -> str:
    out = template.replace("{ticker}", ticker)
    while "{" in out:
        start = out.index("{")
        end = out.index("}", start)
        slot = out[start + 1 : end]
        if slot == "source":
            choice = source_name
        else:
            choice = rng.choice(SLOTS.get(slot, [slot]))
        out = out[:start] + choice + out[end + 1 :]
    return out


def _random_trading_days(n_days: int, start: date) -> pd.DatetimeIndex:
    """Build a calendar of N business days starting at `start` (Mon-Fri)."""
    d = pd.bdate_range(start=start, periods=n_days)
    return d


def make_corpus(n_headlines: int = 60_000, seed: int = 17) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic news corpus + a paired price panel.

    Returns:
        (headlines_df, prices_df)
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    n_days = 1_000
    start = date(2018, 1, 2)
    days = _random_trading_days(n_days, start)

    # ----- prices: random walk per ticker, drift correlated with mean ticker sentiment -----
    n_tickers = len(TICKERS)
    daily_drift = np_rng.normal(0.0003, 0.0002, size=n_tickers)  # per-ticker base drift
    daily_vol = np_rng.uniform(0.012, 0.025, size=n_tickers)
    rets = np_rng.normal(loc=daily_drift[None, :], scale=daily_vol[None, :], size=(n_days, n_tickers))
    log_close = np.cumsum(rets, axis=0)
    close = 100.0 * np.exp(log_close)

    # ----- headlines: stratified by ticker x event x sentiment, distributed across days -----
    rows = []
    sentiment_weights = [0.30, 0.40, 0.30]  # bear / neutral / bull
    sentiment_choices = [-1, 0, 1]
    bumps_per_day_ticker: dict[tuple[int, int], list[int]] = {}

    for i in range(n_headlines):
        ticker_idx = rng.randrange(n_tickers)
        ticker = TICKERS[ticker_idx]
        day_idx = rng.randrange(n_days - 1)  # leave room for next-day return
        ts = days[day_idx]
        event = rng.choice(EVENT_TYPES)
        sentiment = rng.choices(sentiment_choices, weights=sentiment_weights, k=1)[0]
        templates = TEMPLATES.get((event, sentiment))
        if not templates:
            templates = TEMPLATES[("macro", sentiment)]
        source = rng.choices(SOURCES, weights=SOURCE_P, k=1)[0]
        text = _fill(rng.choice(templates), ticker, source, rng)
        rows.append(dict(
            news_id=f"N-{i:06d}",
            ts=ts,
            ticker=ticker,
            headline=text,
            source=source,
            event_type=event,
            sentiment_label=sentiment,
            ticker_idx=ticker_idx,
            day_idx=day_idx,
        ))
        bumps_per_day_ticker.setdefault((day_idx, ticker_idx), []).append(sentiment)

    # Inject sentiment-driven bump into next-day return so the backtest has signal
    bump_strength = 0.012  # 1.2% next-day move per net unit of mean sentiment
    noise_strength = 0.005
    for (d_idx, t_idx), sents in bumps_per_day_ticker.items():
        net = float(np.mean(sents))
        bump = net * bump_strength + np_rng.normal(0, noise_strength)
        if d_idx + 1 < n_days:
            rets[d_idx + 1, t_idx] += bump

    log_close = np.cumsum(rets, axis=0)
    close = 100.0 * np.exp(log_close)

    headlines = pd.DataFrame(rows)
    headlines["next_day_return"] = [
        rets[d_idx + 1, t_idx] for d_idx, t_idx in zip(headlines["day_idx"], headlines["ticker_idx"])
    ]
    headlines = headlines.drop(columns=["ticker_idx", "day_idx"])

    # Long-format prices
    prices = pd.DataFrame({
        "ts": np.repeat(days, n_tickers),
        "ticker": np.tile(TICKERS, n_days),
        "close": close.reshape(-1),
    })
    prices = prices.sort_values(["ticker", "ts"]).reset_index(drop=True)
    prices["ret"] = prices.groupby("ticker")["close"].pct_change().fillna(0.0)

    return headlines, prices


def write_corpus(headlines: pd.DataFrame, prices: pd.DataFrame, out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = out_dir or PROCESSED
    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / "headlines.parquet"
    p_path = out_dir / "prices.parquet"
    csv_path = out_dir / "headlines.csv"
    headlines.to_parquet(h_path, index=False)
    prices.to_parquet(p_path, index=False)
    headlines.sample(min(3000, len(headlines)), random_state=0).to_csv(csv_path, index=False)
    return h_path, p_path


def load_real_headlines(path: Path) -> pd.DataFrame:  # pragma: no cover - production stub
    return pd.read_parquet(path)


def load_real_prices(path: Path) -> pd.DataFrame:  # pragma: no cover - production stub
    return pd.read_parquet(path)


if __name__ == "__main__":
    headlines, prices = make_corpus(n_headlines=60_000, seed=17)
    h_path, p_path = write_corpus(headlines, prices)
    print(f"wrote {len(headlines):,} headlines -> {h_path}")
    print(f"wrote {len(prices):,} ticker-days -> {p_path}")
    print(headlines["sentiment_label"].value_counts().to_string())
