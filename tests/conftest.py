import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def synthetic_prices() -> pd.DataFrame:
    """Two cointegrated price series generated from a known OU spread (seed 42)."""
    rng = np.random.default_rng(42)
    n = 504
    dates = pd.date_range("2020-01-02", periods=n, freq="B")

    # Price B: geometric random walk
    log_b = np.cumsum(rng.normal(0.0, 0.01, n))
    price_b = 50.0 * np.exp(log_b)

    # Spread: OU process with known params kappa=0.05, mu=0, sigma=0.015
    kappa, mu, sigma = 0.05, 0.0, 0.015
    spread = np.empty(n)
    spread[0] = 0.0
    for t in range(1, n):
        spread[t] = spread[t - 1] + kappa * (mu - spread[t - 1]) + sigma * rng.standard_normal()

    # Price A: cointegrated with B via log relationship
    price_a = np.exp(np.log(price_b) * 1.2 + spread + 0.5)

    return pd.DataFrame({"A": price_a, "B": price_b}, index=dates)


@pytest.fixture(scope="session")
def synthetic_spread(synthetic_prices) -> pd.Series:
    """Static OLS spread from the synthetic price pair."""
    import numpy as np
    from statsmodels.regression.linear_model import OLS

    log_a = np.log(synthetic_prices["A"])
    log_b = np.log(synthetic_prices["B"])
    X = pd.concat([log_b, pd.Series(np.ones(len(log_b)), index=log_b.index, name="c")], axis=1)
    res = OLS(log_a, X).fit()
    return pd.Series(res.resid, index=synthetic_prices.index, name="spread")
