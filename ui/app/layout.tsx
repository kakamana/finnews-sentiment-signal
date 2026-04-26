import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Financial News Signal",
  description: "Sentiment-driven market signal with event-study backtest.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="antialiased text-slate-900">{children}</body>
    </html>
  );
}
