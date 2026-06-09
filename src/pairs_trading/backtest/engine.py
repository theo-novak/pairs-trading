from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    entry_threshold: float = 2.0
    exit_threshold: float = 0.5
    stop_threshold: float = 3.5
    transaction_cost_bps: float = 5.0
    position_size: float = 1.0
    lookback_zscore: int = 60


@dataclass
class TradeLog:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None
    direction: int
    entry_zscore: float
    exit_zscore: float | None
    gross_pnl: float
    costs: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.costs


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: list[TradeLog]
    spread: pd.Series
    zscore: pd.Series

    @property
    def total_return(self) -> float:
        return float(self.equity_curve.iloc[-1] - 1.0)

    @property
    def sharpe(self) -> float:
        daily_ret = self.equity_curve.pct_change().dropna()
        if daily_ret.std() == 0:
            return 0.0
        return float(daily_ret.mean() / daily_ret.std() * np.sqrt(252))

    @property
    def max_drawdown(self) -> float:
        cum = self.equity_curve
        peak = cum.cummax()
        dd = (cum - peak) / peak
        return float(dd.min())

    @property
    def num_trades(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return float("nan")
        wins = sum(1 for t in self.trades if t.net_pnl > 0)
        return wins / len(self.trades)


def run_backtest(
    spread: pd.Series,
    zscore: pd.Series,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Vectorised backtest on pre-computed spread and z-score.

    PnL is computed as the change in spread (long or short) less transaction costs
    expressed as a fraction of the initial spread level.
    """
    cfg = config or BacktestConfig()
    z = zscore.dropna()
    s = spread.reindex(z.index)

    position = np.zeros(len(z), dtype=int)
    pos = 0
    for i, z_val in enumerate(z.values):
        if pos == 0:
            if z_val < -cfg.entry_threshold:
                pos = 1
            elif z_val > cfg.entry_threshold:
                pos = -1
        else:
            if abs(z_val) < cfg.exit_threshold or abs(z_val) > cfg.stop_threshold:
                pos = 0
        position[i] = pos

    pos_series = pd.Series(position, index=z.index, name="position")
    spread_ret = s.diff().fillna(0.0)
    gross_pnl_daily = pos_series.shift(1).fillna(0) * spread_ret * cfg.position_size

    tc_bps = cfg.transaction_cost_bps / 10_000
    trades_entered = (pos_series.diff().fillna(0) != 0) & (pos_series != 0)
    cost_series = trades_entered.astype(float) * abs(s) * tc_bps * 2

    net_pnl_daily = gross_pnl_daily - cost_series
    equity = (1 + net_pnl_daily.cumsum() / max(abs(s.mean()), 1e-8)).clip(lower=0)

    trades = _extract_trades(z, s, pos_series, tc_bps)
    return BacktestResult(
        equity_curve=equity,
        trades=trades,
        spread=s,
        zscore=z,
    )


def _extract_trades(
    z: pd.Series,
    s: pd.Series,
    pos: pd.Series,
    tc_bps: float,
) -> list[TradeLog]:
    trades: list[TradeLog] = []
    in_trade = False
    entry_date = None
    entry_pos = 0
    entry_z = 0.0
    entry_spread = 0.0

    for dt in pos.index:
        p = pos[dt]
        if not in_trade and p != 0:
            in_trade = True
            entry_date = dt
            entry_pos = p
            entry_z = float(z[dt])
            entry_spread = float(s[dt])
        elif in_trade and p == 0:
            exit_spread = float(s[dt])
            gross = entry_pos * (exit_spread - entry_spread)
            cost = abs(entry_spread) * tc_bps * 2
            trades.append(
                TradeLog(
                    entry_date=entry_date,
                    exit_date=dt,
                    direction=entry_pos,
                    entry_zscore=entry_z,
                    exit_zscore=float(z[dt]),
                    gross_pnl=gross,
                    costs=cost,
                )
            )
            in_trade = False

    return trades
