import numpy as np
import pytest

from pairs_trading.cointegration.engle_granger import engle_granger_test
from pairs_trading.cointegration.johansen import johansen_test


class TestEngleGranger:
    def test_pvalue_below_threshold(self, synthetic_prices):
        eg = engle_granger_test(synthetic_prices["A"], synthetic_prices["B"])
        assert eg.pvalue < 0.10, "Expected cointegrated pair to have EG p-value < 0.10"

    def test_hedge_ratio_positive(self, synthetic_prices):
        eg = engle_granger_test(synthetic_prices["A"], synthetic_prices["B"])
        assert eg.hedge_ratio > 0

    def test_half_life_finite_and_positive(self, synthetic_prices):
        eg = engle_granger_test(synthetic_prices["A"], synthetic_prices["B"])
        assert np.isfinite(eg.half_life)
        assert eg.half_life > 0

    def test_residuals_length_matches_input(self, synthetic_prices):
        eg = engle_granger_test(synthetic_prices["A"], synthetic_prices["B"])
        assert len(eg.residuals) == len(synthetic_prices)


class TestJohansen:
    def test_returns_result_object(self, synthetic_prices):
        jo = johansen_test(synthetic_prices)
        assert hasattr(jo, "trace_stats")
        assert hasattr(jo, "pvalue_r0_approx")

    def test_trace_stat_positive(self, synthetic_prices):
        jo = johansen_test(synthetic_prices)
        assert jo.trace_stats[0] > 0

    def test_eigenvectors_shape(self, synthetic_prices):
        jo = johansen_test(synthetic_prices)
        assert jo.eigenvectors.shape[1] == 2
