import numpy as np
import pandas as pd
import pytest

from pairs_trading.backtest.engine import BacktestConfig, run_backtest
from pairs_trading.signals.generator import compute_zscore


class TestBacktest:
    @pytest.fixture
    def spread_and_zscore(self, synthetic_spread):
        zscore = compute_zscore(synthetic_spread, lookback=60)
        return synthetic_spread, zscore

    def test_equity_curve_starts_at_one(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        result = run_backtest(spread, zscore)
        assert abs(result.equity_curve.iloc[0] - 1.0) < 1e-6

    def test_equity_curve_non_negative(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        result = run_backtest(spread, zscore)
        assert (result.equity_curve >= 0).all()

    def test_num_trades_positive(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        result = run_backtest(spread, zscore)
        assert result.num_trades > 0

    def test_max_drawdown_non_positive(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        result = run_backtest(spread, zscore)
        assert result.max_drawdown <= 0.0

    def test_win_rate_in_unit_interval(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        result = run_backtest(spread, zscore)
        if result.num_trades > 0:
            assert 0.0 <= result.win_rate <= 1.0

    def test_higher_entry_threshold_fewer_trades(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        r1 = run_backtest(spread, zscore, BacktestConfig(entry_threshold=1.5))
        r2 = run_backtest(spread, zscore, BacktestConfig(entry_threshold=2.5))
        assert r1.num_trades >= r2.num_trades

    def test_trade_directions_valid(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        result = run_backtest(spread, zscore)
        for t in result.trades:
            assert t.direction in (-1, 1)

    def test_zero_cost_sharpe_at_least_as_good(self, spread_and_zscore):
        spread, zscore = spread_and_zscore
        r_cost = run_backtest(spread, zscore, BacktestConfig(transaction_cost_bps=10.0))
        r_free = run_backtest(spread, zscore, BacktestConfig(transaction_cost_bps=0.0))
        assert r_free.total_return >= r_cost.total_return
