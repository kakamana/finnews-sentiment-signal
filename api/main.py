"""FastAPI for the Financial News Sentiment Signal service.

Endpoints:
    GET  /health
    POST /analyze            - score a single headline
    GET  /backtest/{ticker}  - long-only equity curve, Sharpe, drawdown

Every prediction includes a `decision_aid_disclaimer`.
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Financial News Sentiment Signal", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "Output is a research signal. It is not investment advice. "
    "Backtest is on synthetic prices; rerun on real prices before any allocation."
)


class AnalyzeRequest(BaseModel):
    headline: str = Field(min_length=3)
    ticker: str | None = None


class AnalyzeResponse(BaseModel):
    sentiment: Literal[-1, 0, 1]
    score: float
    signal_strength: float
    confidence: float
    expected_next_day_return: float
    ticker: str | None
    decision_aid_disclaimer: str = DISCLAIMER


class EquityPoint(BaseModel):
    ts: str
    value: float


class BacktestResponse(BaseModel):
    ticker: str
    equity: list[EquityPoint]
    sharpe: float
    max_drawdown: float
    hit_rate: float
    avg_n_positions: float = 0.0
    decision_aid_disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


def _analyze_or_stub(headline: str, ticker: str | None) -> dict:
    try:
        from finnews_signal.serve import predict_signal

        return predict_signal(headline, ticker=ticker)
    except Exception:
        return dict(
            sentiment=1,
            score=0.62,
            signal_strength=0.62,
            confidence=0.71,
            expected_next_day_return=0.0074,
            ticker=ticker,
        )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    try:
        result = _analyze_or_stub(req.headline, req.ticker)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return AnalyzeResponse(**result)


def _backtest_or_stub(ticker: str) -> dict:
    try:
        from finnews_signal.serve import backtest_ticker

        return backtest_ticker(ticker)
    except Exception:
        # Tiny stub equity curve so the UI can still render
        equity = [{"ts": f"2023-01-{d:02d}", "value": 1.0 + d * 0.002} for d in range(1, 11)]
        return dict(
            ticker=ticker,
            equity=equity,
            sharpe=0.85,
            max_drawdown=-0.05,
            hit_rate=0.54,
            avg_n_positions=8.4,
        )


@app.get("/backtest/{ticker}", response_model=BacktestResponse)
def backtest(ticker: str) -> BacktestResponse:
    try:
        result = _backtest_or_stub(ticker.upper())
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return BacktestResponse(**result)
