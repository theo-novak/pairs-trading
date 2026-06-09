# Statistical Arbitrage — Pairs Trading via Cointegration

A Python module for systematic pairs trading based on statistical cointegration. Pairs whose log-prices are cointegrated share a long-run equilibrium relationship even if each price individually is a random walk; the spread (the deviation from equilibrium) is stationary and mean-reverting. This module screens a universe of assets for cointegrated pairs, models the spread as an Ornstein-Uhlenbeck process, estimates the hedge ratio dynamically via a Kalman filter, generates z-score-based entry and exit signals, and backtests the strategy with realistic transaction costs and position sizing.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Installation](#installation)
3. [Quickstart](#quickstart)
4. [CLI Reference](#cli-reference)
5. [Module Overview](#module-overview)
6. [Theory](#theory)
7. [Running the Dashboard](#running-the-dashboard)
8. [Running Tests](#running-tests)

---

## Project Structure

```
pairs-trading/
├── pyproject.toml                              # Build config, deps, ruff + pytest settings
├── .env.example                                # DB_PATH
├── data/                                       # Populated by scripts/download_data.py (git-ignored)
│   └── pairs.duckdb                            # DuckDB: prices + pairs + trades tables
├── scripts/
│   └── download_data.py                        # yfinance → DuckDB
├── src/pairs_trading/
│   ├── data/
│   │   ├── schemas.py                          # Pydantic v2: PriceRecord, PairRecord, TradeRecord
│   │   ├── fetchers.py                         # yfinance daily close download
│   │   └── store.py                            # DuckDB init, upsert, read for prices/pairs/trades
│   ├── cointegration/
│   │   ├── engle_granger.py                    # Two-step EG test, ADF on residuals, half-life
│   │   ├── johansen.py                         # Johansen trace + max-eigenvalue test
│   │   └── screening.py                        # Universe screening, rolling p-value + half-life
│   ├── ou_process/
│   │   └── ou_fit.py                           # OUProcess, fit_ou, simulate_ou, equilibrium bands
│   ├── kalman/
│   │   └── hedge_ratio.py                      # KalmanHedgeRatio, kalman_spread
│   ├── signals/
│   │   └── generator.py                        # compute_spread, compute_zscore, generate_signals
│   ├── backtest/
│   │   └── engine.py                           # BacktestConfig, BacktestResult, run_backtest
│   ├── report/
│   │   └── plots.py                            # Plotly: spread/z-score, Kalman hedge, equity curve, stability
│   ├── cli.py                                  # Typer CLI: fetch | screen | analyse | backtest | dashboard
│   └── app.py                                  # Streamlit: 4 tabs (Spread, OU, Kalman, Equity)
└── tests/
    ├── conftest.py                             # Seed-42 cointegrated price pair + spread fixtures
    ├── test_cointegration.py                   # EG p-value, hedge ratio, half-life, Johansen invariants
    ├── test_ou_process.py                      # OU fit + simulation invariants
    ├── test_kalman.py                          # Kalman output length, finite values, β convergence
    └── test_backtest.py                        # Equity curve, trade count, drawdown, win rate invariants
```

---

## Installation

```bash
# Clone or navigate to this directory
cd pairs-trading

# Create a virtual environment and install
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env
# Edit .env if you want a custom DB_PATH
```

---

## Quickstart

```bash
# 1. Download daily prices for the energy sector universe (~seconds)
pairs fetch --tickers "XOM,CVX,OXY,COP,EOG,MPC,PSX,VLO,XLE,XOP" --start 2015-01-01

# 2. Screen all pairs for cointegration (Engle-Granger p < 0.05, half-life 5–252 days)
pairs screen

# 3. Analyse a specific pair — OU parameters + Kalman filter
pairs analyse XOM CVX

# 4. Run backtest with default settings (Kalman hedge, z=±2 entry, z=±0.5 exit, 5 bps cost)
pairs backtest XOM CVX

# 5. Launch the Streamlit dashboard
pairs dashboard
```

---

## CLI Reference

### `pairs fetch`
Download daily adjusted closes from Yahoo Finance and store in DuckDB.

| Option | Default | Description |
|--------|---------|-------------|
| `--tickers` | Energy 10 | Comma-separated list of tickers |
| `--start` | `2015-01-01` | Start date (YYYY-MM-DD) |
| `--db` | `data/pairs.duckdb` | Path to DuckDB database |

### `pairs screen`
Screen all pairs in the price database for cointegration.

| Option | Default | Description |
|--------|---------|-------------|
| `--eg-threshold` | `0.05` | Engle-Granger p-value cutoff |
| `--n-top` | `10` | Number of top pairs to display |
| `--db` | `data/pairs.duckdb` | Path to DuckDB database |

### `pairs analyse <TICKER_A> <TICKER_B>`
Fit OU parameters and compare static OLS vs dynamic Kalman hedge ratio for a single pair.

| Option | Default | Description |
|--------|---------|-------------|
| `--kalman-delta` | `1e-4` | State-noise variance δ for Kalman filter |
| `--db` | `data/pairs.duckdb` | Path to DuckDB database |

### `pairs backtest <TICKER_A> <TICKER_B>`
Run a full backtest with configurable signal thresholds and transaction costs.

| Option | Default | Description |
|--------|---------|-------------|
| `--entry` | `2.0` | Z-score entry threshold |
| `--exit-` | `0.5` | Z-score exit threshold |
| `--stop` | `3.5` | Z-score stop-loss threshold |
| `--cost-bps` | `5.0` | One-way transaction cost in basis points |
| `--use-kalman/--no-kalman` | `True` | Use Kalman filter hedge ratio |
| `--db` | `data/pairs.duckdb` | Path to DuckDB database |

### `pairs dashboard`
Launch the Streamlit server-side dashboard (`streamlit run src/pairs_trading/app.py`).

---

## Module Overview

### `cointegration/engle_granger.py`
Implements the Engle-Granger two-step test:
1. OLS regression of `log(A)` on `log(B)` to estimate the static hedge ratio β.
2. ADF test on the OLS residuals (the spread) under H₀ of a unit root.

Returns `EGResult` with `hedge_ratio`, `intercept`, `residuals`, `adf_stat`, `pvalue`, and `half_life`.

### `cointegration/johansen.py`
Wraps `statsmodels.tsa.vector_ar.vecm.coint_johansen` to run the trace and max-eigenvalue tests for a bivariate system. Returns trace statistics, critical values at 90% and 95%, and the cointegrating eigenvectors.

### `cointegration/screening.py`
Screens all pairs in a price universe using `itertools.combinations`. Filters by EG p-value and half-life bounds; returns ranked `PairCandidate` objects. Also provides `rolling_eg_pvalue` and `rolling_half_life` for stability analysis.

### `ou_process/ou_fit.py`
Fits OU parameters by OLS on the discretised SDE:
```
ΔS_t = a + b·S_{t−1} + ε_t  →  κ = −b,  μ = −a/b,  σ = std(residuals)
```
Half-life = ln(2)/κ. Provides `simulate_ou` for synthetic trajectory generation.

### `kalman/hedge_ratio.py`
State-space model:
- **State**: θ_t = [β_t, α_t] (hedge ratio and intercept), evolving as a random walk.
- **Observation**: y_t = [log(x_t), 1] · θ_t + v_t.
- **State noise** W = δ/(1−δ) · I controls how quickly β is allowed to drift.

Higher δ → faster adaptation to structural change. Lower δ → smoother, more conservative estimates. The Kalman spread `log(A) − β_t·log(B) − α_t` is stationary by construction even when the static hedge ratio is no longer optimal.

### `signals/generator.py`
Generates the spread and rolling z-score, then applies threshold rules:
- **Enter long spread** when z < −entry_threshold (spread below equilibrium).
- **Enter short spread** when z > +entry_threshold (spread above equilibrium).
- **Exit** when |z| < exit_threshold (mean reversion complete) or |z| > stop_threshold (stop-loss).

### `backtest/engine.py`
Vectorised backtest: daily PnL = position × Δspread × position_size, less transaction costs on each entry (expressed as fraction of spread level). Returns `BacktestResult` with equity curve, trade log, Sharpe, max drawdown, and win rate.

---

## Theory

### Cointegration vs Correlation

Two prices A and B may be highly correlated on short horizons while having no long-run equilibrium relationship. Correlation is a statement about co-movement of *returns*; it says nothing about the joint level of prices. Cointegration is a statement about the *level* of prices: the spread log(A) − β·log(B) is stationary even though log(A) and log(B) individually are I(1) (random walks). This distinction is what makes cointegration the correct foundation for mean-reversion strategies: correlation-based pairs will eventually diverge, while a cointegrated pair has a self-correcting error mechanism that pulls the spread back to equilibrium.

### Why OLS Hedge Ratios Fail Dynamically

The static OLS hedge ratio β = Cov(log A, log B) / Var(log B) is estimated from the full formation window and assumed fixed over the trading window. In practice, the cointegrating relationship drifts: sector composition changes, M&A activity, regulatory shifts, and commodity price cycles all alter the relative valuation of the two companies over multi-year horizons. A static β that was accurate in the formation period generates systematic spread bias in the trading period, inflating false signals. The Kalman filter replaces β with a time-varying estimate that tracks the cointegrating relationship as it evolves, producing a spread that remains genuinely stationary.

### Ornstein-Uhlenbeck Process

The continuous-time OU process is:
```
dS_t = κ(μ − S_t)dt + σ dW_t
```
with parameters estimated by OLS on the discretisation ΔS_t = a + bS_{t−1} + ε_t. The half-life = ln(2)/κ measures the expected time for the spread to revert halfway to its mean — the key parameter for setting holding period and signal decay assumptions.

---

## Running the Dashboard

The server-side Streamlit dashboard connects to the local DuckDB database:

```bash
pairs fetch --tickers "XOM,CVX,OXY,COP,EOG,MPC,PSX,VLO,XLE,XOP"
streamlit run src/pairs_trading/app.py
# or: pairs dashboard
```

The browser dashboard at `assets/projects/pairs_trading/dashboard.html` runs entirely in WebAssembly via stlite — no server or API key required.

---

## Running Tests

```bash
pytest
# With coverage
pytest --cov=src/pairs_trading --cov-report=term-missing
```

All tests are fully offline. The `conftest.py` fixture generates a seed-42 cointegrated pair from a known OU process. Tests verify mathematical invariants: EG p-value below threshold for a known cointegrated pair, Kalman β converging within 20% of OLS β, equity curve starting at 1.0, max drawdown non-positive, and win rate in [0, 1].
