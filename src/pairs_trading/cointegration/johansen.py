from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen


@dataclass
class JohansenResult:
    trace_stats: np.ndarray
    trace_cvals_90: np.ndarray
    trace_cvals_95: np.ndarray
    max_eig_stats: np.ndarray
    max_eig_cvals_90: np.ndarray
    max_eig_cvals_95: np.ndarray
    eigenvectors: np.ndarray
    pvalue_r0_approx: float


def johansen_test(
    data: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> JohansenResult:
    """Johansen trace and max-eigenvalue test for a pair of log-price series.

    det_order: -1 = no deterministic term, 0 = constant, 1 = linear trend.
    k_ar_diff: number of AR lags in the VECM.
    """
    log_data = np.log(data.dropna())
    jres = coint_johansen(log_data, det_order=det_order, k_ar_diff=k_ar_diff)

    trace_stats = jres.lr1
    trace_cvals = jres.cvt
    max_eig_stats = jres.lr2
    max_eig_cvals = jres.cvm

    pvalue_r0 = _approx_pvalue(trace_stats[0], trace_cvals[0])

    return JohansenResult(
        trace_stats=trace_stats,
        trace_cvals_90=trace_cvals[:, 0],
        trace_cvals_95=trace_cvals[:, 1],
        max_eig_stats=max_eig_stats,
        max_eig_cvals_90=max_eig_cvals[:, 0],
        max_eig_cvals_95=max_eig_cvals[:, 1],
        eigenvectors=jres.evec,
        pvalue_r0_approx=pvalue_r0,
    )


def _approx_pvalue(stat: float, cvals: np.ndarray) -> float:
    """Rough p-value approximation from critical value table (90%, 95%, 99%)."""
    c90, c95 = float(cvals[0]), float(cvals[1])
    if stat < c90:
        return 0.15
    elif stat < c95:
        return 0.09
    else:
        return 0.03
