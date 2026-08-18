from dataclasses import dataclass
import pandas as pd
import numpy as np
from scipy import stats, optimize
from typing import Optional, Dict, Tuple


@dataclass
class TobitFit:
    alpha: float
    beta: np.ndarray
    sigma: float
    log_likelihood: float
    converged: bool


def decensor_addback(df: pd.DataFrame, df_reject: Optional[pd.DataFrame] = None, dedup_window_min: int = 5) -> pd.DataFrame:
    """
    Step A2 Branch 1: Addback decensoring with 5-minute sliding window deduplication per (account, symbol).
    demand_addback[g,t] = peak_usage[g,t] + rejected_value[g,t]
    """
    res = df.copy()

    if df_reject is not None and not df_reject.empty:
        df_reject_copy = df_reject.copy()
        if "ts" in df_reject_copy.columns:
            df_reject_copy["window_bin"] = (df_reject_copy["ts"] // (dedup_window_min * 60)).astype(int)
            grouped = df_reject_copy.groupby(["day", "group_id", "account", "symbol", "window_bin"])["loan_value"].max().reset_index()
            daily_rejected = grouped.groupby(["day", "group_id"])["loan_value"].sum().reset_index()
            daily_rejected.rename(columns={"loan_value": "dedup_rejected_value"}, inplace=True)
            
            res = res.merge(daily_rejected, on=["day", "group_id"], how="left")
            res["dedup_rejected_value"] = res["dedup_rejected_value"].fillna(0.0)
            res["demand_addback"] = res["peak_usage"] + res["dedup_rejected_value"]
        else:
            res["demand_addback"] = res["peak_usage"] + res["rejected_value"]
    else:
        res["demand_addback"] = res["peak_usage"] + res["rejected_value"].fillna(0.0)

    res["demand_addback_log"] = np.log(np.clip(res["demand_addback"].values, 1e-4, None))
    return res


def fit_tobit(y: np.ndarray, x: np.ndarray, censored: np.ndarray, cap: np.ndarray, max_iter: int = 500) -> TobitFit:
    """
    Step A2 Branch 2: Maximum Likelihood Estimation of Right-Censored Tobit Model.
    """
    n, k = x.shape
    uncensored_count = np.sum(~censored)
    censored_count = np.sum(censored)

    if uncensored_count < 30 or censored_count < 5:
        if uncensored_count > 0:
            X_uncen = np.column_stack([np.ones(uncensored_count), x[~censored]])
            y_uncen = y[~censored]
            coeffs, _, _, _ = np.linalg.lstsq(X_uncen, y_uncen, rcond=None)
            residuals = y_uncen - X_uncen @ coeffs
            sigma = max(float(np.std(residuals)), 1e-3)
            return TobitFit(alpha=float(coeffs[0]), beta=coeffs[1:], sigma=sigma, log_likelihood=0.0, converged=False)
        else:
            return TobitFit(alpha=0.0, beta=np.zeros(k), sigma=1.0, log_likelihood=0.0, converged=False)

    X_uncen = np.column_stack([np.ones(uncensored_count), x[~censored]])
    y_uncen = y[~censored]
    try:
        init_coeffs, _, _, _ = np.linalg.lstsq(X_uncen, y_uncen, rcond=None)
        init_alpha = float(init_coeffs[0])
        init_beta = init_coeffs[1:]
        init_sigma = max(float(np.std(y_uncen - X_uncen @ init_coeffs)), 1e-2)
    except Exception:
        init_alpha = float(np.mean(y))
        init_beta = np.zeros(k)
        init_sigma = 1.0

    init_theta = np.concatenate([[init_alpha], init_beta, [np.log(init_sigma)]])

    def nll(theta: np.ndarray) -> float:
        a = theta[0]
        b = theta[1:-1]
        log_s = theta[-1]
        s = np.exp(np.clip(log_s, -4.0, 2.0))

        mu = a + x @ b
        s = max(float(s), 1e-4)
        z = np.asarray((y - mu) / s, dtype=float)

        ll_obs = np.where(~censored, -0.5 * z**2 - np.log(s) - 0.5 * np.log(2.0 * np.pi), 0.0)

        z_cap = np.asarray((cap - mu) / s, dtype=float)
        ll_cen = np.where(censored, stats.norm.logsf(z_cap), 0.0)

        return -float(np.sum(ll_obs + ll_cen))

    bounds = [(None, None)] + [(None, None)] * k + [(-4.0, 2.0)]
    res = optimize.minimize(nll, init_theta, method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})

    final_alpha = float(res.x[0])
    final_beta = res.x[1:-1]
    final_sigma = float(np.exp(np.clip(res.x[-1], -4.0, 2.0)))

    return TobitFit(
        alpha=final_alpha,
        beta=final_beta,
        sigma=final_sigma,
        log_likelihood=-float(res.fun),
        converged=res.success
    )
