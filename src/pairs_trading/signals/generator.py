import numpy as np
import pandas as pd


def compute_spread(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratios: pd.Series | float,
    intercepts: pd.Series | float = 0.0,
) -> pd.Series:
    """Compute log-price spread: log(A) - beta*log(B) - alpha."""
    log_a = np.log(prices_a)
    log_b = np.log(prices_b)
    spread = log_a - hedge_ratios * log_b - intercepts
    spread.name = "spread"
    return spread


def compute_zscore(spread: pd.Series, lookback: int = 60) -> pd.Series:
    """Rolling z-score of the spread.

    When lookback is None, use the full-history mean/std (static normalisation).
    """
    mu = spread.rolling(lookback, min_periods=lookback).mean()
    sigma = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - mu) / sigma
    z.name = "zscore"
    return z


def generate_signals(
    zscore: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 3.5,
) -> pd.DataFrame:
    """Generate entry/exit signals from z-score extremes.

    Position conventions:
        +1 = long spread (spread below −entry_threshold, expect mean reversion upward)
        −1 = short spread (spread above +entry_threshold, expect mean reversion downward)
         0 = flat

    Entry:  |z| > entry_threshold
    Exit:   |z| < exit_threshold  OR  |z| > stop_threshold (stop-loss)
    """
    z = zscore.dropna()
    position = np.zeros(len(z), dtype=int)
    signals = []

    pos = 0
    for i, (dt, z_val) in enumerate(z.items()):
        if pos == 0:
            if z_val < -entry_threshold:
                pos = 1
            elif z_val > entry_threshold:
                pos = -1
        else:
            if abs(z_val) < exit_threshold or abs(z_val) > stop_threshold:
                pos = 0
        position[i] = pos

    df = pd.DataFrame(
        {"zscore": z.values, "position": position},
        index=z.index,
    )
    df["signal"] = df["position"].diff().fillna(0).astype(int)
    return df
