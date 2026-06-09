"""Kalman filter for dynamic hedge ratio estimation.

State model (random-walk on parameters):
    θ_t = θ_{t-1} + w_t,    w_t ~ N(0, W)
Observation model:
    y_t = H_t · θ_t + v_t,  v_t ~ N(0, V)

where θ_t = [β_t, α_t]^T (hedge ratio + intercept),
      H_t = [log(x_t), 1].

The Kalman gain adapts each timestep so β drifts to track the slowly-varying
cointegrating relationship without discarding all prior information.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class KalmanHedgeRatio:
    delta: float = 1e-4
    vt: float = 1e-3

    # State: [beta, alpha]
    theta: np.ndarray = field(default_factory=lambda: np.zeros(2))
    P: np.ndarray = field(default_factory=lambda: np.eye(2))
    _betas: list[float] = field(default_factory=list)
    _alphas: list[float] = field(default_factory=list)
    _gains: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._W = self.delta / (1 - self.delta) * np.eye(2)

    def update(self, log_x: float, log_y: float) -> tuple[float, float]:
        """Update filter with one observation; return (beta, alpha)."""
        H = np.array([[log_x, 1.0]])
        # Predict
        P_pred = self.P + self._W
        # Innovation
        y_hat = float(H @ self.theta)
        innov = log_y - y_hat
        S = float(H @ P_pred @ H.T) + self.vt
        # Kalman gain
        K = (P_pred @ H.T) / S
        # Update
        self.theta = self.theta + K.flatten() * innov
        self.P = (np.eye(2) - K @ H) @ P_pred

        beta = float(self.theta[0])
        alpha = float(self.theta[1])
        self._betas.append(beta)
        self._alphas.append(alpha)
        self._gains.append(float(K[0]))
        return beta, alpha

    def run(self, prices_a: pd.Series, prices_b: pd.Series) -> pd.DataFrame:
        """Run filter over full history; return DataFrame with beta, alpha, gain."""
        log_a = np.log(prices_a)
        log_b = np.log(prices_b)
        self._betas.clear()
        self._alphas.clear()
        self._gains.clear()

        idx = log_a.index.intersection(log_b.index)
        for t in idx:
            self.update(float(log_b[t]), float(log_a[t]))

        return pd.DataFrame(
            {"beta": self._betas, "alpha": self._alphas, "gain": self._gains},
            index=idx,
        )


def kalman_spread(
    prices_a: pd.Series,
    prices_b: pd.Series,
    delta: float = 1e-4,
    vt: float = 1e-3,
) -> tuple[pd.Series, pd.DataFrame]:
    """Compute dynamic spread = log(A) - beta_t*log(B) - alpha_t.

    Returns (spread, kalman_params_df).
    """
    kf = KalmanHedgeRatio(delta=delta, vt=vt)
    params = kf.run(prices_a, prices_b)
    log_a = np.log(prices_a).reindex(params.index)
    log_b = np.log(prices_b).reindex(params.index)
    spread = log_a - params["beta"] * log_b - params["alpha"]
    spread.name = "kalman_spread"
    return spread, params
