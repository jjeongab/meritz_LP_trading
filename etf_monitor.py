"""
ETF Arbitrage Monitor
Tracks NAV vs market price spread for Korean ETFs and simulates LP quoting.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import yfinance as yf
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")


class ETFMonitor:
    def __init__(
        self,
        etf_ticker:      str   = "069500.KS",
        index_ticker:    str   = "^KS200",
        etf_name:        str   = "KODEX 200",
        management_fee:  float = 0.0015,
        lp_spread_bps:   float = 5.0,
        arb_threshold:   float = 0.3,
    ):
        self.etf_ticker     = etf_ticker
        self.index_ticker   = index_ticker
        self.etf_name       = etf_name
        self.management_fee = management_fee
        self.lp_spread_bps  = lp_spread_bps
        self.arb_threshold  = arb_threshold
        self.df: pd.DataFrame | None = None

    # ── DATA ──────────────────────────────────────────────────────────────────

    def fetch(self, period: str = "6mo") -> "ETFMonitor":
        print(f"Fetching {self.etf_name} data...")
        etf   = yf.download(self.etf_ticker,   period=period, auto_adjust=True, progress=False)
        index = yf.download(self.index_ticker,  period=period, auto_adjust=True, progress=False)

        if etf.empty or index.empty:
            raise RuntimeError("Data fetch failed — check tickers or internet connection")

        df = pd.DataFrame({
            "etf_price": etf["Close"].squeeze(),
            "etf_volume": etf["Volume"].squeeze(),
            "index": index["Close"].squeeze(),
        }).dropna()

        inception_ratio = df["etf_price"].iloc[0] / df["index"].iloc[0]
        daily_fee       = self.management_fee / 252
        days_elapsed    = np.arange(len(df))
        df["nav"]       = df["index"] * inception_ratio * (1 - daily_fee * days_elapsed)

        self.df = df
        return self

    # ── METRICS ───────────────────────────────────────────────────────────────

    def compute_metrics(self) -> "ETFMonitor":
        df = self.df.copy()

        df["nav_premium_pct"]  = (df["etf_price"] - df["nav"]) / df["nav"] * 100
        df["premium_mean_20d"] = df["nav_premium_pct"].rolling(20).mean()
        df["premium_std_20d"]  = df["nav_premium_pct"].rolling(20).std()
        df["premium_zscore"]   = (
            (df["nav_premium_pct"] - df["premium_mean_20d"]) / df["premium_std_20d"]
        )

        df["arb_signal"]  = df["nav_premium_pct"].abs() > self.arb_threshold
        df["signal_type"] = "none"
        df.loc[df["nav_premium_pct"] >  self.arb_threshold, "signal_type"] = "SELL ETF / BUY basket"
        df.loc[df["nav_premium_pct"] < -self.arb_threshold, "signal_type"] = "BUY ETF / SELL basket"

        self.df = df
        return self

    # ── LP SIMULATION ─────────────────────────────────────────────────────────

    def simulate_lp(self) -> "ETFMonitor":
        df = self.df.copy()
        spread = self.lp_spread_bps / 10000

        df["lp_bid"] = df["nav"] * (1 - spread)
        df["lp_ask"] = df["nav"] * (1 + spread)

        sell = df["etf_price"] > df["lp_ask"]
        buy  = df["etf_price"] < df["lp_bid"]

        df["lp_pnl_bps"] = 0.0
        df.loc[sell, "lp_pnl_bps"] = (
            (df.loc[sell, "etf_price"] - df.loc[sell, "lp_ask"]) / df.loc[sell, "nav"] * 10000
        )
        df.loc[buy, "lp_pnl_bps"] = (
            (df.loc[buy, "lp_bid"] - df.loc[buy, "etf_price"]) / df.loc[buy, "nav"] * 10000
        )
        df["lp_cumulative_pnl_bps"] = df["lp_pnl_bps"].cumsum()

        self.df = df
        return self

    # ── REPORTING ─────────────────────────────────────────────────────────────

    def print_summary(self) -> None:
        df = self.df
        print(f"\n{'='*60}")
        print(f"  ETF ARBITRAGE MONITOR — {self.etf_name}")
        print(f"{'='*60}")
        print(f"  Period:              {df.index[0].date()} → {df.index[-1].date()}")
        print(f"  Latest ETF Price:    {df['etf_price'].iloc[-1]:,.0f} KRW")
        print(f"  Latest Est. NAV:     {df['nav'].iloc[-1]:,.0f} KRW")
        print(f"  Current NAV Premium: {df['nav_premium_pct'].iloc[-1]:+.3f}%")
        print(f"  Avg NAV Premium:     {df['nav_premium_pct'].mean():+.3f}%")
        print(f"  Max Premium:         {df['nav_premium_pct'].max():+.3f}%")
        print(f"  Max Discount:        {df['nav_premium_pct'].min():+.3f}%")
        print(f"  Arb Signals:         {df['arb_signal'].sum()} days ({df['arb_signal'].mean()*100:.1f}%)")
        print(f"  LP Cumulative P&L:   {df['lp_cumulative_pnl_bps'].iloc[-1]:+.1f} bps")
        print(f"{'='*60}")

        recent_arb = df[df["arb_signal"]].tail(5)
        if not recent_arb.empty:
            print("\n  Recent Arbitrage Signals:")
            for date, row in recent_arb.iterrows():
                print(f"  {date.date()}  {row['nav_premium_pct']:+.3f}%  → {row['signal_type']}")
        print()

    # ── CHART ─────────────────────────────────────────────────────────────────

    def _build_figure(self) -> go.Figure:
        df = self.df

        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            subplot_titles=[
                "ETF Price vs Estimated NAV with LP Quotes",
                "NAV Premium/Discount (%) with Arbitrage Signals",
                "Premium Z-Score (std deviations from 20d mean)",
                "LP Cumulative P&L (bps)",
            ],
            vertical_spacing=0.07,
            row_heights=[0.35, 0.25, 0.2, 0.2],
        )

        fig.add_trace(go.Scatter(x=df.index, y=df["etf_price"],
            name="ETF Market Price", line={"color": "#2196F3", "width": 2}), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["nav"],
            name="Est. NAV", line={"color": "#FF9800", "width": 2, "dash": "dash"}), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["lp_bid"],
            name="LP Bid", line={"color": "#4CAF50", "width": 1, "dash": "dot"}), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["lp_ask"],
            name="LP Ask", line={"color": "#F44336", "width": 1, "dash": "dot"},
            fill="tonexty", fillcolor="rgba(200,200,200,0.1)"), row=1, col=1)

        bar_colors = ["#F44336" if x > 0 else "#4CAF50" for x in df["nav_premium_pct"]]
        fig.add_trace(go.Bar(x=df.index, y=df["nav_premium_pct"],
            name="NAV Premium %", marker_color=bar_colors, opacity=0.7), row=2, col=1)

        for threshold in [self.arb_threshold, -self.arb_threshold]:
            fig.add_hline(y=threshold, line_dash="dash",
                          line_color="red" if threshold > 0 else "green",
                          line_width=1, row=2, col=1)

        arb_df = df[df["arb_signal"]]
        fig.add_trace(go.Scatter(x=arb_df.index, y=arb_df["nav_premium_pct"],
            mode="markers", name="Arb Signal",
            marker={"color": "yellow", "size": 8, "symbol": "star",
                    "line": {"color": "black", "width": 1}}), row=2, col=1)

        fig.add_trace(go.Scatter(x=df.index, y=df["premium_zscore"],
            name="Z-Score", line={"color": "#9C27B0", "width": 1.5}), row=3, col=1)
        for z in [2, -2]:
            fig.add_hline(y=z, line_dash="dash", line_color="gray",
                          line_width=1, row=3, col=1)

        fig.add_trace(go.Scatter(x=df.index, y=df["lp_cumulative_pnl_bps"],
            name="LP Cumulative P&L", line={"color": "#00BCD4", "width": 2},
            fill="tozeroy", fillcolor="rgba(0,188,212,0.15)"), row=4, col=1)

        fig.update_layout(
            title=f"{self.etf_name} — ETF Arbitrage Monitor (LP Simulation)",
            height=900,
            template="plotly_dark",
            showlegend=True,
            legend={"orientation": "h", "y": -0.05},
        )
        fig.update_yaxes(title_text="Price (KRW)", row=1, col=1)
        fig.update_yaxes(title_text="Premium (%)", row=2, col=1)
        fig.update_yaxes(title_text="Z-Score",     row=3, col=1)
        fig.update_yaxes(title_text="P&L (bps)",   row=4, col=1)
        return fig

    def export_chart(self) -> None:
        fig        = self._build_figure()
        chart_json = json.loads(pio.to_json(fig))
        Path("charts/data").mkdir(parents=True, exist_ok=True)
        Path("charts/data/etf_arb_data.js").write_text(
            f"const CHART_DATA = {json.dumps(chart_json)};\n", encoding="utf-8"
        )
        print("  charts/data/etf_arb_data.js")
        fig.show()

    def save_csv(self) -> None:
        path = Path("data/etf_arb_data.csv")
        path.parent.mkdir(exist_ok=True)
        self.df.to_csv(path)
        print(f"  CSV  → {path}")


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    monitor = ETFMonitor()
    monitor.fetch("6mo").compute_metrics().simulate_lp()
    monitor.print_summary()
    monitor.export_chart()
    monitor.save_csv()
