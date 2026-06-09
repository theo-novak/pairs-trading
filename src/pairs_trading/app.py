import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(layout="wide", page_title="Pairs Trading Dashboard")
st.title("Statistical Arbitrage — Pairs Trading Dashboard")

DB_PATH = os.getenv("DB_PATH", "data/pairs.duckdb")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    entry_threshold = st.slider("Entry z-score", 1.0, 3.0, 2.0, 0.1)
    exit_threshold = st.slider("Exit z-score", 0.0, 1.5, 0.5, 0.1)
    stop_threshold = st.slider("Stop-loss z-score", 2.5, 5.0, 3.5, 0.1)
    cost_bps = st.slider("Transaction cost (bps)", 0.0, 20.0, 5.0, 1.0)
    use_kalman = st.toggle("Kalman filter hedge ratio", value=True)
    kalman_delta = st.select_slider(
        "Kalman δ (state noise)", options=[1e-5, 1e-4, 1e-3, 1e-2], value=1e-4,
        format_func=lambda x: f"{x:.0e}",
    )

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def _load_prices() -> pd.DataFrame:
    from .data.store import init_db, read_prices
    if not Path(DB_PATH).exists():
        st.error(f"Database not found at {DB_PATH}. Run `pairs fetch` first.")
        st.stop()
    con = init_db(DB_PATH)
    df = read_prices(con)
    con.close()
    return df

prices = _load_prices()
tickers = list(prices.columns)

with st.sidebar:
    ticker_a = st.selectbox("Ticker A", tickers, index=0)
    ticker_b = st.selectbox("Ticker B", tickers, index=min(1, len(tickers) - 1))

# ── Analysis ──────────────────────────────────────────────────────────────────
from .backtest.engine import BacktestConfig, run_backtest
from .cointegration.engle_granger import engle_granger_test
from .cointegration.screening import rolling_eg_pvalue, rolling_half_life
from .kalman.hedge_ratio import kalman_spread
from .ou_process.ou_fit import fit_ou
from .report.plots import (plot_equity_curve, plot_kalman_hedge,
                            plot_rolling_stability, plot_spread_zscore)
from .signals.generator import compute_spread, compute_zscore

pa = prices[ticker_a].dropna()
pb = prices[ticker_b].dropna()

eg = engle_granger_test(pa, pb)

if use_kalman:
    spread, kalman_params = kalman_spread(pa, pb, delta=kalman_delta)
    ols_beta = eg.hedge_ratio
else:
    spread = compute_spread(pa, pb, eg.hedge_ratio, eg.intercept)
    kalman_params = None
    ols_beta = eg.hedge_ratio

zscore = compute_zscore(spread, lookback=60)
ou = fit_ou(spread.dropna())

cfg = BacktestConfig(
    entry_threshold=entry_threshold,
    exit_threshold=exit_threshold,
    stop_threshold=stop_threshold,
    transaction_cost_bps=cost_bps,
)
result = run_backtest(spread, zscore, cfg)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["Spread & Z-Score", "OU Process", "Kalman Hedge Ratio", "Equity Curve"]
)

with tab1:
    fig = plot_spread_zscore(spread, zscore, entry_threshold, exit_threshold,
                              title=f"{ticker_a} / {ticker_b} — Spread & Z-Score")
    st.plotly_chart(fig, width="stretch")

    col1, col2, col3 = st.columns(3)
    col1.metric("EG p-value", f"{eg.pvalue:.4f}", help="Engle-Granger ADF test on residuals")
    col2.metric("OU half-life", f"{ou.half_life:.1f} days")
    col3.metric("OLS β", f"{eg.hedge_ratio:.4f}")

with tab2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("κ (mean-reversion speed)", f"{ou.kappa:.4f}")
    c2.metric("μ (long-run mean)", f"{ou.mu:.4f}")
    c3.metric("σ (spread volatility)", f"{ou.sigma:.4f}")
    c4.metric("Half-life", f"{ou.half_life:.1f} days")

    st.markdown("""
    **OU process**: the spread \(S_t\) follows \(dS_t = \\kappa(\\mu - S_t)dt + \\sigma\\,dW_t\).
    Half-life \(= \\ln(2)/\\kappa\) measures how quickly the spread reverts to its mean.
    """)

    from .ou_process.ou_fit import simulate_ou
    sim = simulate_ou(ou, n=len(spread), seed=42)
    import plotly.graph_objects as go
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=list(range(len(spread))), y=spread.values, name="Actual spread",
                               line=dict(color="#636EFA")))
    fig2.add_trace(go.Scatter(x=list(range(len(sim))), y=sim.values, name="OU simulation",
                               line=dict(color="#EF553B", dash="dash")))
    fig2.update_layout(title="Spread vs OU Simulation", height=350, template="plotly_dark")
    st.plotly_chart(fig2, width="stretch")

with tab3:
    if kalman_params is not None:
        fig3 = plot_kalman_hedge(kalman_params.index, ols_beta, kalman_params["beta"],
                                  title=f"Kalman β — {ticker_a}/{ticker_b}")
        st.plotly_chart(fig3, width="stretch")
        st.caption(
            f"Kalman δ={kalman_delta:.0e}. "
            "Higher δ → faster adaptation; lower δ → smoother, more stable estimates."
        )
    else:
        st.info("Enable Kalman filter in the sidebar to see dynamic hedge ratio.")

with tab4:
    fig4 = plot_equity_curve(result, title=f"Equity Curve — {ticker_a}/{ticker_b}")
    st.plotly_chart(fig4, width="stretch")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Return", f"{result.total_return:.2%}")
    c2.metric("Sharpe", f"{result.sharpe:.2f}")
    c3.metric("Max Drawdown", f"{result.max_drawdown:.2%}")
    c4.metric("# Trades", str(result.num_trades))
    c5.metric("Win Rate", f"{result.win_rate:.1%}" if result.num_trades else "—")
