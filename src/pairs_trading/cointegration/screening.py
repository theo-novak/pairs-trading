from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .engle_granger import EGResult, engle_granger_test
from .johansen import JohansenResult, johansen_test


@dataclass
class PairCandidate:
    ticker_a: str
    ticker_b: str
    eg: EGResult
    johansen: JohansenResult


def screen_pairs(
    prices: pd.DataFrame,
    eg_threshold: float = 0.05,
    min_half_life: float = 5.0,
    max_half_life: float = 252.0,
) -> list[PairCandidate]:
    """Screen all pairs in the universe; return those passing EG test, sorted by p-value."""
    candidates: list[PairCandidate] = []
    tickers = list(prices.columns)

    for a, b in combinations(tickers, 2):
        sub = prices[[a, b]].dropna()
        if len(sub) < 252:
            continue
        try:
            eg = engle_granger_test(sub[a], sub[b])
            jo = johansen_test(sub)
        except Exception:
            continue

        if eg.pvalue > eg_threshold:
            continue
        if not (min_half_life <= eg.half_life <= max_half_life):
            continue

        candidates.append(PairCandidate(ticker_a=a, ticker_b=b, eg=eg, johansen=jo))

    candidates.sort(key=lambda c: c.eg.pvalue)
    return candidates


def rolling_eg_pvalue(
    y: pd.Series,
    x: pd.Series,
    window: int = 252,
) -> pd.Series:
    """Rolling Engle-Granger p-value over a sliding window."""
    pvalues: dict = {}
    idx = y.dropna().index.intersection(x.dropna().index)
    for i in range(window, len(idx) + 1):
        sub_idx = idx[i - window : i]
        try:
            eg = engle_granger_test(y.loc[sub_idx], x.loc[sub_idx])
            pvalues[idx[i - 1]] = eg.pvalue
        except Exception:
            pvalues[idx[i - 1]] = np.nan
    return pd.Series(pvalues, name="eg_pvalue")


def rolling_half_life(
    y: pd.Series,
    x: pd.Series,
    window: int = 252,
) -> pd.Series:
    """Rolling half-life estimate over a sliding window."""
    half_lives: dict = {}
    idx = y.dropna().index.intersection(x.dropna().index)
    for i in range(window, len(idx) + 1):
        sub_idx = idx[i - window : i]
        try:
            eg = engle_granger_test(y.loc[sub_idx], x.loc[sub_idx])
            half_lives[idx[i - 1]] = eg.half_life
        except Exception:
            half_lives[idx[i - 1]] = np.nan
    return pd.Series(half_lives, name="half_life")
