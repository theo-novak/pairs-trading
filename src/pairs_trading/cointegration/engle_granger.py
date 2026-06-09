from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import adfuller


@dataclass
class EGResult:
    hedge_ratio: float
    intercept: float
    residuals: pd.Series
    adf_stat: float
    pvalue: float
    half_life: float


def engle_granger_test(
    y: pd.Series,
    x: pd.Series,
    trend: str = "c",
) -> EGResult:
    """Engle-Granger two-step cointegration test.

    Step 1: OLS regression of log(y) on log(x) to estimate the static hedge ratio.
    Step 2: ADF test on the OLS residuals (spread) under the null of a unit root.
    """
    logy = np.log(y)
    logx = np.log(x)
    X = pd.concat([logx, pd.Series(np.ones(len(logx)), index=logx.index, name="const")], axis=1)
    res = OLS(logy, X).fit()
    hedge_ratio = float(res.params.iloc[0])
    intercept = float(res.params.iloc[1])
    residuals = pd.Series(res.resid, index=y.index, name="spread")

    adf = adfuller(residuals.dropna(), regression=trend, autolag="AIC")
    half_life = _half_life(residuals)
    return EGResult(
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        residuals=residuals,
        adf_stat=float(adf[0]),
        pvalue=float(adf[1]),
        half_life=half_life,
    )


def _half_life(spread: pd.Series) -> float:
    """Estimate OU half-life by OLS regression of Δs_t on s_{t-1}."""
    s = spread.dropna()
    ds = s.diff().dropna()
    s_lag = s.shift(1).dropna()
    common = ds.index.intersection(s_lag.index)
    X = pd.concat(
        [s_lag.loc[common], pd.Series(np.ones(len(common)), index=common, name="const")],
        axis=1,
    )
    res = OLS(ds.loc[common], X).fit()
    kappa = -float(res.params.iloc[0])
    if kappa <= 0:
        return np.inf
    return float(np.log(2) / kappa)
