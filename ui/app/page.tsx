"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type AnalyzeResponse = {
  sentiment: -1 | 0 | 1;
  score: number;
  signal_strength: number;
  confidence: number;
  expected_next_day_return: number;
  ticker: string | null;
  decision_aid_disclaimer: string;
};

type BacktestResponse = {
  ticker: string;
  equity: { ts: string; value: number }[];
  sharpe: number;
  max_drawdown: number;
  hit_rate: number;
  avg_n_positions: number;
  decision_aid_disclaimer: string;
};

const SAMPLE_HEADLINES = [
  { ticker: "ACME", headline: "ACME beats earnings estimates by 12% on stronger cloud demand." },
  { ticker: "BLDR", headline: "BLDR cuts FY guidance after weaker industrial order trends." },
  { ticker: "CYNX", headline: "CYNX hit with $2.5B fine over EMEA compliance failures." },
  { ticker: "DRNK", headline: "DRNK upgraded to Buy at major sell-side; PT raised to $87." },
];

function sentimentLabel(s: number) {
  if (s > 0) return { text: "bullish", colour: "bg-emerald-100 text-emerald-800 border-emerald-300" };
  if (s < 0) return { text: "bearish", colour: "bg-red-100 text-red-800 border-red-300" };
  return { text: "neutral", colour: "bg-slate-100 text-slate-800 border-slate-300" };
}

export default function Home() {
  const [ticker, setTicker] = useState("ACME");
  const [headline, setHeadline] = useState(SAMPLE_HEADLINES[0].headline);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [bt, setBt] = useState<BacktestResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function analyze() {
    setLoading(true);
    try {
      const a = await fetch(`${API}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ headline, ticker }),
      });
      setAnalysis(await a.json());
    } finally {
      setLoading(false);
    }
  }

  async function runBacktest() {
    setLoading(true);
    try {
      const b = await fetch(`${API}/backtest/${ticker}`);
      setBt(await b.json());
    } finally {
      setLoading(false);
    }
  }

  const senti = analysis ? sentimentLabel(analysis.sentiment) : null;

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Financial News Sentiment to Signal</h1>
      <p className="opacity-70 mb-6">
        Score a headline. Run a long-only backtest of the signal across the universe.
      </p>

      <div className="flex flex-wrap gap-2 mb-3">
        {SAMPLE_HEADLINES.map((s, i) => (
          <button
            key={i}
            onClick={() => {
              setHeadline(s.headline);
              setTicker(s.ticker);
            }}
            className="text-xs px-3 py-1 rounded-full border bg-white hover:bg-slate-100"
          >
            {s.ticker}
          </button>
        ))}
      </div>

      <div className="flex gap-2 mb-3">
        <input
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
          className="w-24 p-2 rounded-lg border font-mono"
        />
        <input
          value={headline}
          onChange={(e) => setHeadline(e.target.value)}
          className="flex-1 p-2 rounded-lg border"
        />
      </div>

      <div className="flex gap-3">
        <button
          onClick={analyze}
          disabled={loading}
          className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
        >
          {loading ? "Scoring..." : "Score headline"}
        </button>
        <button
          onClick={runBacktest}
          disabled={loading}
          className="rounded-xl px-4 py-2 bg-emerald-700 text-white disabled:opacity-50"
        >
          {loading ? "Running..." : "Backtest"}
        </button>
      </div>

      {analysis && senti && (
        <section className="mt-8 rounded-2xl border p-5 bg-white">
          <div className={`inline-block px-3 py-1 rounded-full text-sm border ${senti.colour}`}>
            sentiment: <b>{senti.text}</b>
          </div>
          <div className="mt-4 grid grid-cols-3 gap-3">
            <Stat label="signal" value={analysis.score.toFixed(2)} />
            <Stat label="strength" value={(analysis.signal_strength * 100).toFixed(0) + "%"} />
            <Stat label="exp. next-day" value={(analysis.expected_next_day_return * 100).toFixed(2) + "%"} />
          </div>
          <p className="mt-5 text-xs opacity-60 italic">{analysis.decision_aid_disclaimer}</p>
        </section>
      )}

      {bt && (
        <section className="mt-8 rounded-2xl border p-5 bg-white">
          <h2 className="text-xl font-semibold mb-2">Backtest — {bt.ticker} (universe long-only)</h2>
          <div className="grid grid-cols-3 gap-3">
            <Stat label="Sharpe" value={bt.sharpe.toFixed(2)} />
            <Stat label="Max DD" value={(bt.max_drawdown * 100).toFixed(1) + "%"} />
            <Stat label="Hit rate" value={(bt.hit_rate * 100).toFixed(0) + "%"} />
          </div>
          <EquitySpark equity={bt.equity} />
          <p className="mt-3 text-xs opacity-60 italic">{bt.decision_aid_disclaimer}</p>
        </section>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border p-3">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-lg font-semibold">{value}</div>
    </div>
  );
}

function EquitySpark({ equity }: { equity: { ts: string; value: number }[] }) {
  if (!equity.length) return null;
  const w = 600;
  const h = 120;
  const xs = equity.map((_, i) => (i / Math.max(equity.length - 1, 1)) * w);
  const minV = Math.min(...equity.map((p) => p.value));
  const maxV = Math.max(...equity.map((p) => p.value));
  const ys = equity.map((p) => h - ((p.value - minV) / Math.max(maxV - minV, 1e-9)) * h);
  const d = xs.map((x, i) => `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${ys[i].toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full mt-4 h-32">
      <path d={d} fill="none" stroke="rgb(16,185,129)" strokeWidth={2} />
    </svg>
  );
}
