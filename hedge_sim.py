"""
LP Hedging Simulator
Simulates Meritz LP desk flow: quote ETF → get filled → hedge in futures → track P&L.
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


class LPHedgeSimulator:
    def __init__(
        self,
        etf_ticker:          str   = "069500.KS",
        index_ticker:        str   = "^KS200",
        lp_spread_bps:       float = 5.0,
        position_size:       int   = 1_000,
        hedge_ratio:         float = 0.98,
        transaction_cost_bps: float = 1.5,
    ):
        self.etf_ticker           = etf_ticker
        self.index_ticker         = index_ticker
        self.lp_spread_bps        = lp_spread_bps
        self.position_size        = position_size
        self.hedge_ratio          = hedge_ratio
        self.transaction_cost_bps = transaction_cost_bps
        self.df: pd.DataFrame | None = None

    # ── DATA ──────────────────────────────────────────────────────────────────

    def fetch(self, period: str = "6mo") -> "LPHedgeSimulator":
        print("Fetching data...")
        etf   = yf.download(self.etf_ticker,   period=period, auto_adjust=True, progress=False)
        index = yf.download(self.index_ticker,  period=period, auto_adjust=True, progress=False)

        df = pd.DataFrame({
            "etf_price":    etf["Close"].squeeze(),
            "etf_return":   etf["Close"].squeeze().pct_change(),
            "index":        index["Close"].squeeze(),
            "index_return": index["Close"].squeeze().pct_change(),
            "etf_volume":   etf["Volume"].squeeze(),
        }).dropna()

        ratio      = df["etf_price"].iloc[0] / df["index"].iloc[0]
        daily_fee  = 0.0015 / 252
        df["nav"]  = df["index"] * ratio * (1 - daily_fee * np.arange(len(df)))
        df["nav_premium_pct"] = (df["etf_price"] - df["nav"]) / df["nav"] * 100

        self.df = df
        return self

    # ── SIMULATION ────────────────────────────────────────────────────────────

    def simulate(self) -> "LPHedgeSimulator":
        df     = self.df.copy()
        spread = self.lp_spread_bps / 10000
        tc     = self.transaction_cost_bps / 10000

        df["lp_bid"] = df["nav"] * (1 - spread)
        df["lp_ask"] = df["nav"] * (1 + spread)

        sell_mask = df["etf_price"] > df["lp_ask"]
        buy_mask  = df["etf_price"] < df["lp_bid"]

        df["fill_side"]  = "none"
        df["fill_price"] = np.nan
        df.loc[sell_mask, "fill_side"]  = "sell_etf"
        df.loc[sell_mask, "fill_price"] = df.loc[sell_mask, "etf_price"]
        df.loc[buy_mask,  "fill_side"]  = "buy_etf"
        df.loc[buy_mask,  "fill_price"] = df.loc[buy_mask,  "etf_price"]
        df["lp_filled"] = df["fill_side"] != "none"

        df["etf_direction"] = 0
        df.loc[sell_mask, "etf_direction"] = -1
        df.loc[buy_mask,  "etf_direction"] = +1

        filled_price = df["fill_price"].ffill()

        df["etf_pnl"] = (
            df["etf_direction"] * self.position_size
            * filled_price * df["etf_return"].shift(-1)
        ).fillna(0)

        df["futures_pnl"] = (
            -df["etf_direction"] * self.hedge_ratio * self.position_size
            * filled_price * df["index_return"].shift(-1)
        ).fillna(0)

        df.loc[df["lp_filled"], "futures_pnl"] -= (
            df.loc[df["lp_filled"], "fill_price"] * self.position_size * tc
        )

        df["spread_income"] = 0.0
        df.loc[df["lp_filled"], "spread_income"] = (
            spread * df.loc[df["lp_filled"], "fill_price"] * self.position_size
        )

        df["net_pnl"]  = df["etf_pnl"] + df["futures_pnl"] + df["spread_income"]
        df["basis"]    = (df["etf_return"] - df["index_return"]) * 100

        df["cum_etf_pnl"]     = df["etf_pnl"].cumsum()
        df["cum_futures_pnl"] = df["futures_pnl"].cumsum()
        df["cum_net_pnl"]     = df["net_pnl"].cumsum()
        df["cum_spread"]      = df["spread_income"].cumsum()

        self.df = df
        return self

    # ── REPORTING ─────────────────────────────────────────────────────────────

    def print_summary(self) -> None:
        df = self.df
        hedge_eff = 1 - df["net_pnl"].std() / df["etf_pnl"].replace(0, np.nan).std()

        print(f"\n{'='*60}")
        print("  LP HEDGING SIMULATOR — KODEX 200")
        print(f"{'='*60}")
        print(f"  Period:              {df.index[0].date()} → {df.index[-1].date()}")
        print(f"  Trading Days:        {len(df)}")
        print(f"  Days Filled:         {df['lp_filled'].sum()} ({df['lp_filled'].mean()*100:.1f}%)")
        print(f"  Total Spread Income: {df['cum_spread'].iloc[-1]:+,.0f} KRW")
        print(f"  Unhedged ETF P&L:    {df['cum_etf_pnl'].iloc[-1]:+,.0f} KRW")
        print(f"  Futures Hedge P&L:   {df['cum_futures_pnl'].iloc[-1]:+,.0f} KRW")
        print(f"  Net P&L (Hedged):    {df['cum_net_pnl'].iloc[-1]:+,.0f} KRW")
        print(f"  Avg Daily Basis:     {df['basis'].mean():+.4f}%")
        print(f"  Basis Std Dev:       {df['basis'].std():.4f}%")
        print(f"  Hedge Effectiveness: {hedge_eff*100:.1f}%")
        print(f"{'='*60}\n")

    # ── CHART ─────────────────────────────────────────────────────────────────

    def _build_figure(self) -> go.Figure:
        df = self.df

        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=[
                "Cumulative P&L Breakdown (KRW)", "Daily Net P&L (KRW)",
                "ETF vs Index Daily Returns (%)",  "Basis Risk (%)",
                "NAV Premium with Fill Events",    "Spread Income (KRW)",
                "Unhedged vs Hedged P&L Volatility", "Rolling Hedge Effectiveness (%)",
            ],
            vertical_spacing=0.10,
            horizontal_spacing=0.10,
            row_heights=[0.3, 0.2, 0.25, 0.25],
        )

        for col, label, color in [
            ("cum_etf_pnl",     "Unhedged ETF",  "#F44336"),
            ("cum_futures_pnl", "Futures Hedge", "#4CAF50"),
            ("cum_net_pnl",     "Net (Hedged)",  "#2196F3"),
            ("cum_spread",      "Spread Income", "#FF9800"),
        ]:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=label, line={"width": 2}
            ), row=1, col=1)

        daily_colors = ["#4CAF50" if v >= 0 else "#F44336" for v in df["net_pnl"]]
        fig.add_trace(go.Bar(
            x=df.index, y=df["net_pnl"],
            marker_color=daily_colors, name="Daily Net P&L", showlegend=False
        ), row=1, col=2)

        r_min = df["index_return"].min() * 100
        r_max = df["index_return"].max() * 100
        fig.add_trace(go.Scatter(
            x=df["index_return"] * 100, y=df["etf_return"] * 100,
            mode="markers", name="Return scatter",
            marker={"color": "#9C27B0", "size": 5, "opacity": 0.6}, showlegend=False
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=[r_min, r_max], y=[r_min, r_max], mode="lines",
            line={"color": "gray", "dash": "dash", "width": 1},
            name="Perfect hedge", showlegend=False
        ), row=2, col=1)

        basis_colors = ["#FF9800" if v >= 0 else "#2196F3" for v in df["basis"]]
        fig.add_trace(go.Bar(
            x=df.index, y=df["basis"],
            marker_color=basis_colors, showlegend=False
        ), row=2, col=2)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["nav_premium_pct"],
            line={"color": "#607D8B", "width": 1.5}, showlegend=False
        ), row=3, col=1)

        for side, color, symbol in [
            ("sell_etf", "#F44336", "triangle-down"),
            ("buy_etf",  "#4CAF50", "triangle-up"),
        ]:
            fills = df[df["fill_side"] == side]
            fig.add_trace(go.Scatter(
                x=fills.index, y=fills["nav_premium_pct"],
                mode="markers", name=f"{side.replace('_', ' ').title()} fill",
                marker={"color": color, "size": 9, "symbol": symbol}
            ), row=3, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["cum_spread"],
            fill="tozeroy", fillcolor="rgba(255,152,0,0.2)",
            line={"color": "#FF9800", "width": 2}, showlegend=False
        ), row=3, col=2)

        fig.add_trace(go.Scatter(
            x=df.index, y=df["etf_pnl"].rolling(20).std(),
            line={"color": "#F44336", "width": 1.5}, name="Unhedged Vol", showlegend=False
        ), row=4, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["net_pnl"].rolling(20).std(),
            line={"color": "#4CAF50", "width": 1.5}, name="Hedged Vol", showlegend=False
        ), row=4, col=1)

        roll_eff = (
            1 - df["net_pnl"].rolling(20).std()
            / df["etf_pnl"].replace(0, np.nan).rolling(20).std()
        ) * 100
        fig.add_trace(go.Scatter(
            x=df.index, y=roll_eff,
            fill="tozeroy", fillcolor="rgba(33,150,243,0.15)",
            line={"color": "#2196F3", "width": 2}, showlegend=False
        ), row=4, col=2)

        fig.update_layout(
            title="KODEX 200 LP — Futures Hedging Simulation Dashboard",
            height=1100,
            template="plotly_dark",
            legend={"orientation": "h", "y": -0.04},
        )
        fig.update_yaxes(title_text="KRW",        row=1, col=1)
        fig.update_yaxes(title_text="KRW",        row=1, col=2)
        fig.update_xaxes(title_text="Index Ret %", row=2, col=1)
        fig.update_yaxes(title_text="ETF Ret %",  row=2, col=1)
        fig.update_yaxes(title_text="Basis %",    row=2, col=2)
        fig.update_yaxes(title_text="Premium %",  row=3, col=1)
        fig.update_yaxes(title_text="KRW",        row=3, col=2)
        fig.update_yaxes(title_text="P&L Std",    row=4, col=1)
        fig.update_yaxes(title_text="Eff %",      row=4, col=2)
        return fig

    def export_chart(self) -> None:
        fig        = self._build_figure()
        chart_json = json.loads(pio.to_json(fig))
        Path("charts/data").mkdir(parents=True, exist_ok=True)
        Path("charts/data/hedge_sim_data.js").write_text(
            f"const CHART_DATA = {json.dumps(chart_json)};\n", encoding="utf-8"
        )
        print("  charts/data/hedge_sim_data.js")
        fig.show()

    def save_csv(self) -> None:
        path = Path("data/hedge_sim_data.csv")
        path.parent.mkdir(exist_ok=True)
        self.df.to_csv(path)
        print(f"  CSV  → {path}")


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sim = LPHedgeSimulator()
    sim.fetch("6mo").simulate()
    sim.print_summary()
    sim.export_chart()
    sim.save_csv()
