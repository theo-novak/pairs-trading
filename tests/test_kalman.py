import numpy as np
import pandas as pd
import pytest

from pairs_trading.kalman.hedge_ratio import KalmanHedgeRatio, kalman_spread


class TestKalmanHedgeRatio:
    def test_output_length_matches_input(self, synthetic_prices):
        kf = KalmanHedgeRatio()
        params = kf.run(synthetic_prices["A"], synthetic_prices["B"])
        assert len(params) == len(synthetic_prices)

    def test_beta_series_is_finite(self, synthetic_prices):
        kf = KalmanHedgeRatio()
        params = kf.run(synthetic_prices["A"], synthetic_prices["B"])
        assert params["beta"].isna().sum() == 0
        assert np.isfinite(params["beta"]).all()

    def test_beta_converges_close_to_ols(self, synthetic_prices):
        """Kalman mean β should be within 20% of OLS β."""
        from pairs_trading.cointegration.engle_granger import engle_granger_test

        eg = engle_granger_test(synthetic_prices["A"], synthetic_prices["B"])
        kf = KalmanHedgeRatio()
        params = kf.run(synthetic_prices["A"], synthetic_prices["B"])
        kalman_mean = params["beta"].iloc[100:].mean()
        assert abs(kalman_mean - eg.hedge_ratio) / abs(eg.hedge_ratio) < 0.20

    def test_kalman_spread_length(self, synthetic_prices):
        spread, params = kalman_spread(synthetic_prices["A"], synthetic_prices["B"])
        assert len(spread) == len(synthetic_prices)
        assert spread.isna().sum() == 0
