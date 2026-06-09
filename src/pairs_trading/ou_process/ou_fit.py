from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS


@dataclass
class OUProcess:
    kappa: float
    mu: float
    sigma: float
    half_life: float
    r_squared: float


def fit_ou(spread: pd.Series) -> OUProcess:
    """Fit OU parameters from a spread series using OLS on the discretised SDE.

    The discrete-time OU process is:
        ΔS_t = κ(μ − S_{t−1})Δt + σ ε_t
    Rewritten as OLS regression:
        ΔS_t = a + b·S_{t−1} + ε_t
    where κ = −b, μ = −a/b, σ_ε = std(residuals).
    """
    s = spread.dropna()
    ds = s.diff().dropna()
    s_lag = s.shift(1).loc[ds.index]
    X = pd.concat(
        [s_lag, pd.Series(np.ones(len(s_lag)), index=s_lag.index, name="const")],
        axis=1,
    )
    res = OLS(ds, X).fit()
    b = float(res.params.iloc[0])
    a = float(res.params.iloc[1])

    kappa = max(-b, 1e-8)
    mu = -a / b if abs(b) > 1e-10 else float(s.mean())
    sigma = float(res.resid.std())
    half_life = float(np.log(2) / kappa)
    return OUProcess(kappa=kappa, mu=mu, sigma=sigma, half_life=half_life, r_squared=float(res.rsquared))


def ou_equilibrium_band(ou: OUProcess, n_sigma: float = 1.0) -> tuple[float, float]:
    """Return (lower, upper) band around OU long-run mean."""
    sigma_eq = ou.sigma / np.sqrt(2 * ou.kappa)
    return ou.mu - n_sigma * sigma_eq, ou.mu + n_sigma * sigma_eq


def simulate_ou(ou: OUProcess, n: int, dt: float = 1.0, seed: int = 42) -> pd.Series:
    """Euler-Maruyama simulation of the OU process for illustration."""
    rng = np.random.default_rng(seed)
    s = np.empty(n)
    s[0] = ou.mu
    for t in range(1, n):
        s[t] = (
            s[t - 1]
            + ou.kappa * (ou.mu - s[t - 1]) * dt
            + ou.sigma * np.sqrt(dt) * rng.standard_normal()
        )
    return pd.Series(s, name="spread_sim")
