from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_analyze_smoke():
    r = client.post(
        "/analyze",
        json={
            "headline": "ACME beats earnings estimates by 12% on stronger cloud demand.",
            "ticker": "ACME",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] in (-1, 0, 1)
    assert 0.0 <= body["confidence"] <= 1.0
    assert "decision_aid_disclaimer" in body


def test_backtest_smoke():
    r = client.get("/backtest/ACME")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["equity"], list)
    assert isinstance(body["sharpe"], float)
    assert body["max_drawdown"] <= 0


def test_data_generator_runs_small():
    from finnews_signal.data import make_corpus

    h, p = make_corpus(n_headlines=800, seed=1)
    assert len(h) >= 800
    assert {"news_id", "ts", "ticker", "headline", "source", "event_type",
            "sentiment_label", "next_day_return"}.issubset(h.columns)
    assert {"ts", "ticker", "close", "ret"}.issubset(p.columns)


def test_backtest_module_runs():
    import pandas as pd
    from finnews_signal.backtest import long_only_backtest

    headlines_pred = pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
        "ticker": ["ACME", "BLDR", "ACME", "BLDR"],
        "pred_label": [1, -1, 1, 0],
        "pred_conf": [0.8, 0.7, 0.9, 0.5],
        "next_day_return": [0.01, -0.02, 0.005, 0.0],
    })
    prices = pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04", "2024-01-04"]),
        "ticker": ["ACME", "BLDR", "ACME", "BLDR", "ACME", "BLDR"],
        "close": [100.0, 50.0, 101.0, 49.0, 101.5, 49.5],
        "ret": [0.0, 0.0, 0.01, -0.02, 0.005, 0.01],
    })
    res = long_only_backtest(headlines_pred, prices, quantile=0.5)
    assert isinstance(res.sharpe, float)
    assert isinstance(res.max_drawdown, float)
