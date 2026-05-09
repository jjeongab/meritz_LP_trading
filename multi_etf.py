"""
Multi-ETF Comparison Dashboard
Compares NAV premium, liquidity, and arb characteristics across Korean ETFs.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import yfinance as yf
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"]
ARB_THRESHOLD = 0.3


@dataclass
class ETFConfig:
    name:         str
    ticker:       str
    index_ticker: str
    leverage:     float = 1.0


DEFAULT_UNIVERSE = [
    ETFConfig("KODEX 200",      "069500.KS", "^KS200",  1.0),
    ETFConfig("KODEX 레버리지",  "122630.KS", "^KS200",  2.0),
    ETFConfig("KODEX 인버스",    "114800.KS", "^KS200", -1.0),
]


class MultiETFDashboard:
    def __init__(self, universe: list[ETFConfig] | None = None, period: str = "6mo"):
        self.universe = universe or DEFAULT_UNIVERSE
        self.period   = period
        self.data:    dict[str, pd.DataFrame] = {}
        self.summary: pd.DataFrame | None = None

    # ── DATA ──────────────────────────────────────────────────────────────────

    def _fetch_one(self, cfg: ETFConfig) -> pd.DataFrame | None:
        try:
            etf   = yf.download(cfg.ticker,       period=self.period, auto_adjust=True, progress=False)
            index = yf.download(cfg.index_ticker,  period=self.period, auto_adjust=True, progress=False)
            if etf.empty or index.empty:
                return None

            df = pd.DataFrame({
                "price":  etf["Close"].squeeze(),
                "volume": etf["Volume"].squeeze(),
                "index":  index["Close"].squeeze(),
            }).dropna()

            # Leveraged/inverse ETFs rebalance daily → compound daily returns
            index_returns = df["index"].pct_change().fillna(0)
            nav_returns   = cfg.leverage * index_returns
            df["nav"]     = df["price"].iloc[0] * (1 + nav_returns).cumprod()

            df["premium_pct"] = (df["price"] - df["nav"]) / df["nav"] * 100
            df["arb_signal"]  = df["premium_pct"].abs() > ARB_THRESHOLD
            return df
        except (KeyError, ValueError, TypeError) as exc:
            print(f"  Warning: could not fetch {cfg.name} — {exc}")
            return None

    def fetch_all(self) -> "MultiETFDashboard":
        print("Fetching ETF universe...")
        for cfg in self.universe:
            df = self._fetch_one(cfg)
            if df is not None:
                self.data[cfg.name] = df
                print(f"  ✓ {cfg.name}")
        return self

    # ── METRICS ───────────────────────────────────────────────────────────────

    def build_summary(self) -> "MultiETFDashboard":
        rows = [
            {
                "ETF":              name,
                "Avg Premium (%)":  round(df["premium_pct"].mean(), 3),
                "Std Premium (%)":  round(df["premium_pct"].std(), 3),
                "Max Premium (%)":  round(df["premium_pct"].max(), 3),
                "Max Discount (%)": round(df["premium_pct"].min(), 3),
                "Arb Days (%)":     round(df["arb_signal"].mean() * 100, 1),
                "Avg Volume":       int(df["volume"].mean()),
            }
            for name, df in self.data.items()
        ]
        self.summary = pd.DataFrame(rows).set_index("ETF")
        return self

    def print_summary(self) -> None:
        print(f"\n{'='*75}")
        print("  MULTI-ETF COMPARISON SUMMARY")
        print(f"{'='*75}")
        print(self.summary.to_string())
        print(f"{'='*75}\n")

    # ── CHART ─────────────────────────────────────────────────────────────────

    def _build_figure(self) -> go.Figure:
        n       = len(self.data)
        summary = self.summary

        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                "NAV Premium/Discount Over Time (%)",
                "Arb Signal Frequency by ETF (%)",
                "Premium Distribution (Box Plot)",
                "Average Daily Volume",
                "Rolling 20d Premium Std Dev (%)",
                "Cumulative Premium Drift (%)",
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.1,
        )

        for i, (name, df) in enumerate(self.data.items()):
            color = COLORS[i % len(COLORS)]

            fig.add_trace(go.Scatter(
                x=df.index, y=df["premium_pct"], name=name,
                line={"color": color, "width": 1.5}
            ), row=1, col=1)

            fig.add_trace(go.Box(
                y=df["premium_pct"], name=name,
                marker_color=color, showlegend=False
            ), row=2, col=1)

            fig.add_trace(go.Scatter(
                x=df.index, y=df["premium_pct"].rolling(20).std(),
                name=name, line={"color": color, "width": 1.5, "dash": "dot"},
                showlegend=False
            ), row=3, col=1)

            fig.add_trace(go.Scatter(
                x=df.index, y=df["premium_pct"].cumsum(),
                name=name, line={"color": color, "width": 1.5},
                showlegend=False
            ), row=3, col=2)

        fig.add_trace(go.Bar(
            x=list(summary.index), y=summary["Arb Days (%)"].values,
            marker_color=COLORS[:n], showlegend=False
        ), row=1, col=2)

        fig.add_trace(go.Bar(
            x=list(summary.index), y=summary["Avg Volume"].values,
            marker_color=COLORS[:n], showlegend=False
        ), row=2, col=2)

        for threshold in [ARB_THRESHOLD, -ARB_THRESHOLD]:
            fig.add_hline(y=threshold, line_dash="dash",
                          line_color="gray", line_width=1, row=1, col=1)

        fig.update_layout(
            title="Korean ETF Universe — Arbitrage Comparison Dashboard",
            height=950,
            template="plotly_dark",
            legend={"orientation": "h", "y": -0.05},
        )
        fig.update_yaxes(title_text="Premium (%)",     row=1, col=1)
        fig.update_yaxes(title_text="Arb Days (%)",    row=1, col=2)
        fig.update_yaxes(title_text="Premium (%)",     row=2, col=1)
        fig.update_yaxes(title_text="Volume (shares)", row=2, col=2)
        fig.update_yaxes(title_text="Std Dev (%)",     row=3, col=1)
        fig.update_yaxes(title_text="Cum Premium (%)", row=3, col=2)
        return fig

    def export_chart(self) -> None:
        fig        = self._build_figure()
        chart_json = json.loads(pio.to_json(fig))
        Path("charts/data").mkdir(parents=True, exist_ok=True)
        Path("charts/data/multi_etf_data.js").write_text(
            f"const CHART_DATA = {json.dumps(chart_json)};\n", encoding="utf-8"
        )
        print("  charts/data/multi_etf_data.js")
        fig.show()

    def save_csv(self) -> None:
        path = Path("data/multi_etf_summary.csv")
        path.parent.mkdir(exist_ok=True)
        self.summary.to_csv(path)
        print(f"  CSV  → {path}")


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dashboard = MultiETFDashboard()
    dashboard.fetch_all().build_summary()
    dashboard.print_summary()
    dashboard.export_chart()
    dashboard.save_csv()
