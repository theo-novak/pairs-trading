import numpy as np
import pytest

from pairs_trading.ou_process.ou_fit import OUProcess, fit_ou, simulate_ou


class TestOUFit:
    def test_kappa_positive(self, synthetic_spread):
        ou = fit_ou(synthetic_spread)
        assert ou.kappa > 0

    def test_half_life_matches_kappa(self, synthetic_spread):
        ou = fit_ou(synthetic_spread)
        expected = np.log(2) / ou.kappa
        assert abs(ou.half_life - expected) < 1e-9

    def test_sigma_positive(self, synthetic_spread):
        ou = fit_ou(synthetic_spread)
        assert ou.sigma > 0

    def test_r_squared_in_unit_interval(self, synthetic_spread):
        ou = fit_ou(synthetic_spread)
        assert 0.0 <= ou.r_squared <= 1.0


class TestOUSimulate:
    def test_output_length(self):
        ou = OUProcess(kappa=0.05, mu=0.0, sigma=0.015, half_life=13.9, r_squared=0.05)
        sim = simulate_ou(ou, n=200, seed=42)
        assert len(sim) == 200

    def test_simulation_is_stationary(self):
        ou = OUProcess(kappa=0.3, mu=0.0, sigma=0.01, half_life=2.3, r_squared=0.3)
        sim = simulate_ou(ou, n=5000, seed=42)
        assert abs(sim.mean()) < 0.1
        assert sim.std() < 0.1
