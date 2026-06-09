import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich import print as rprint
from rich.table import Table

load_dotenv()
app = typer.Typer(help="Pairs trading: cointegration screening and Kalman filter backtesting.")


def _db_path(db: str) -> Path:
    return Path(db)


@app.command()
def fetch(
    tickers: str = typer.Option("XOM,CVX,XOP,XLE,OXY,MPC,PSX,VLO,COP,EOG",
                                 help="Comma-separated tickers"),
    start: str = typer.Option("2015-01-01", help="Start date (YYYY-MM-DD)"),
    db: str = typer.Option(os.getenv("DB_PATH", "data/pairs.duckdb"), help="DuckDB path"),
) -> None:
    """Download daily adjusted closes from Yahoo Finance and store in DuckDB."""
    from .data.fetchers import fetch_prices
    from .data.store import init_db, upsert_prices

    tickers_list = [t.strip() for t in tickers.split(",")]
    rprint(f"[cyan]Fetching {tickers_list} from {start}…[/cyan]")
    prices = fetch_prices(tickers_list, start=start)
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    con = init_db(db)
    n = upsert_prices(con, prices)
    con.close()
    rprint(f"[green]Stored {n} price rows to {db}[/green]")


@app.command()
def screen(
    db: str = typer.Option(os.getenv("DB_PATH", "data/pairs.duckdb"), help="DuckDB path"),
    eg_threshold: float = typer.Option(0.05, help="Engle-Granger p-value threshold"),
    n_top: int = typer.Option(10, help="Top N pairs to display"),
) -> None:
    """Screen all pairs in the universe for cointegration."""
    from .cointegration.screening import screen_pairs
    from .data.store import init_db, read_prices

    con = init_db(db)
    prices = read_prices(con)
    con.close()

    rprint("[cyan]Screening pairs…[/cyan]")
    candidates = screen_pairs(prices, eg_threshold=eg_threshold)[:n_top]

    table = Table(title=f"Top {n_top} Cointegrated Pairs")
    table.add_column("Pair", style="cyan")
    table.add_column("EG p-value", justify="right")
    table.add_column("Johansen (approx)", justify="right")
    table.add_column("Half-Life (days)", justify="right")
    table.add_column("OLS β", justify="right")

    for c in candidates:
        table.add_row(
            f"{c.ticker_a}/{c.ticker_b}",
            f"{c.eg.pvalue:.4f}",
            f"{c.johansen.pvalue_r0_approx:.4f}",
            f"{c.eg.half_life:.1f}",
            f"{c.eg.hedge_ratio:.4f}",
        )
    rprint(table)


@app.command()
def analyse(
    ticker_a: str = typer.Argument(help="First leg ticker"),
    ticker_b: str = typer.Argument(help="Second leg ticker"),
    db: str = typer.Option(os.getenv("DB_PATH", "data/pairs.duckdb"), help="DuckDB path"),
    kalman_delta: float = typer.Option(1e-4, help="Kalman state-noise variance delta"),
) -> None:
    """Fit OU process and Kalman filter for a specific pair."""
    import numpy as np

    from .cointegration.engle_granger import engle_granger_test
    from .data.store import init_db, read_prices
    from .kalman.hedge_ratio import kalman_spread
    from .ou_process.ou_fit import fit_ou

    con = init_db(db)
    prices = read_prices(con, [ticker_a, ticker_b])
    con.close()

    eg = engle_granger_test(prices[ticker_a], prices[ticker_b])
    ou = fit_ou(eg.residuals)
    spread_kf, params = kalman_spread(prices[ticker_a], prices[ticker_b], delta=kalman_delta)
    ou_kf = fit_ou(spread_kf.dropna())

    table = Table(title=f"Analysis: {ticker_a} / {ticker_b}")
    table.add_column("Metric", style="cyan")
    table.add_column("OLS/Static", justify="right")
    table.add_column("Kalman/Dynamic", justify="right")

    table.add_row("Hedge ratio β", f"{eg.hedge_ratio:.4f}", f"{params['beta'].mean():.4f} (mean)")
    table.add_row("EG p-value", f"{eg.pvalue:.4f}", "—")
    table.add_row("OU κ", f"{ou.kappa:.4f}", f"{ou_kf.kappa:.4f}")
    table.add_row("OU μ", f"{ou.mu:.4f}", f"{ou_kf.mu:.4f}")
    table.add_row("OU σ", f"{ou.sigma:.4f}", f"{ou_kf.sigma:.4f}")
    table.add_row("Half-life (days)", f"{ou.half_life:.1f}", f"{ou_kf.half_life:.1f}")
    rprint(table)


@app.command()
def backtest(
    ticker_a: str = typer.Argument(help="First leg ticker"),
    ticker_b: str = typer.Argument(help="Second leg ticker"),
    db: str = typer.Option(os.getenv("DB_PATH", "data/pairs.duckdb"), help="DuckDB path"),
    entry: float = typer.Option(2.0, help="Z-score entry threshold"),
    exit_: float = typer.Option(0.5, help="Z-score exit threshold"),
    stop: float = typer.Option(3.5, help="Z-score stop-loss threshold"),
    cost_bps: float = typer.Option(5.0, help="One-way transaction cost in bps"),
    use_kalman: bool = typer.Option(True, help="Use Kalman filter hedge ratio"),
) -> None:
    """Run backtest for a pair with configurable signal thresholds."""
    from .backtest.engine import BacktestConfig, run_backtest
    from .cointegration.engle_granger import engle_granger_test
    from .data.store import init_db, read_prices
    from .kalman.hedge_ratio import kalman_spread
    from .signals.generator import compute_spread, compute_zscore

    con = init_db(db)
    prices = read_prices(con, [ticker_a, ticker_b])
    con.close()

    if use_kalman:
        spread, params = kalman_spread(prices[ticker_a], prices[ticker_b])
    else:
        eg = engle_granger_test(prices[ticker_a], prices[ticker_b])
        spread = compute_spread(prices[ticker_a], prices[ticker_b], eg.hedge_ratio, eg.intercept)

    zscore = compute_zscore(spread, lookback=60)
    cfg = BacktestConfig(
        entry_threshold=entry, exit_threshold=exit_, stop_threshold=stop,
        transaction_cost_bps=cost_bps,
    )
    result = run_backtest(spread, zscore, cfg)

    table = Table(title=f"Backtest: {ticker_a}/{ticker_b} ({'Kalman' if use_kalman else 'OLS'})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Total return", f"{result.total_return:.2%}")
    table.add_row("Sharpe ratio", f"{result.sharpe:.2f}")
    table.add_row("Max drawdown", f"{result.max_drawdown:.2%}")
    table.add_row("Number of trades", str(result.num_trades))
    table.add_row("Win rate", f"{result.win_rate:.1%}")
    rprint(table)


@app.command()
def dashboard() -> None:
    """Launch the Streamlit server-side dashboard."""
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "streamlit", "run",
                    str(Path(__file__).parent / "app.py")])


if __name__ == "__main__":
    app()
