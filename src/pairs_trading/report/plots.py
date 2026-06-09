import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..backtest.engine import BacktestResult


def plot_spread_zscore(
    spread: pd.Series,
    zscore: pd.Series,
    entry: float = 2.0,
    exit_: float = 0.5,
    title: str = "Spread & Z-Score",
) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.5, 0.5], vertical_spacing=0.06,
        subplot_titles=["Spread (log-price)", "Z-Score"],
    )
    fig.add_trace(go.Scatter(x=spread.index, y=spread.values, mode="lines",
                              name="Spread", line=dict(color="#636EFA")), row=1, col=1)
    fig.add_hline(y=spread.mean(), line_dash="dot", line_color="grey", row=1, col=1)

    fig.add_trace(go.Scatter(x=zscore.index, y=zscore.values, mode="lines",
                              name="Z-Score", line=dict(color="#EF553B")), row=2, col=1)
    for lvl, color, dash in [
        (entry, "#00CC96", "dash"), (-entry, "#00CC96", "dash"),
        (exit_, "#FFA15A", "dot"), (-exit_, "#FFA15A", "dot"),
    ]:
        fig.add_hline(y=lvl, line_dash=dash, line_color=color, row=2, col=1)

    fig.update_layout(title=title, height=500, template="plotly_dark",
                      legend=dict(orientation="h"), showlegend=True)
    return fig


def plot_kalman_hedge(
    dates: pd.Index,
    ols_hedge: float,
    kalman_beta: pd.Series,
    title: str = "Hedge Ratio: OLS vs Kalman Filter",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=kalman_beta.values, mode="lines",
                              name="Kalman β", line=dict(color="#636EFA")))
    fig.add_hline(y=ols_hedge, line_dash="dash", line_color="#EF553B",
                  annotation_text=f"OLS β = {ols_hedge:.3f}")
    fig.update_layout(title=title, height=350, template="plotly_dark",
                      xaxis_title="Date", yaxis_title="β")
    return fig


def plot_equity_curve(result: BacktestResult, title: str = "Equity Curve") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result.equity_curve.index,
        y=result.equity_curve.values,
        mode="lines", name="Net Equity", line=dict(color="#00CC96"),
    ))
    for t in result.trades:
        if t.exit_date is None:
            continue
        color = "#636EFA" if t.direction > 0 else "#EF553B"
        fig.add_vrect(
            x0=t.entry_date, x1=t.exit_date,
            fillcolor=color, opacity=0.12, line_width=0,
        )
    fig.update_layout(
        title=title, height=350, template="plotly_dark",
        xaxis_title="Date", yaxis_title="NAV",
    )
    return fig


def plot_rolling_stability(
    eg_pvalue: pd.Series,
    half_life: pd.Series,
    title: str = "Cointegration Stability",
) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["Rolling EG p-value", "Rolling Half-Life (days)"],
                        vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=eg_pvalue.index, y=eg_pvalue.values, mode="lines",
                              name="EG p-value", line=dict(color="#636EFA")), row=1, col=1)
    fig.add_hline(y=0.05, line_dash="dash", line_color="#EF553B", row=1, col=1,
                  annotation_text="5% threshold")
    fig.add_trace(go.Scatter(x=half_life.index, y=half_life.values, mode="lines",
                              name="Half-Life", line=dict(color="#FFA15A")), row=2, col=1)
    fig.update_layout(title=title, height=500, template="plotly_dark",
                      legend=dict(orientation="h"))
    return fig
