import numpy as np
import pandas as pd
from scipy import stats, optimize
from typing import Dict, Tuple, List
from .a6_risk_measures import compute_uar, compute_es


def nearest_psd(A: np.ndarray, clip_val: float = 1e-6) -> np.ndarray:
    """
    Step A7: Nearest Positive Semi-Definite Matrix Correction via Eigendecomposition.
    """
    B = (A + A.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(B)
    eigvals = np.clip(eigvals, clip_val, None)
    
    A_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(A_psd))
    d[d == 0] = 1.0
    R_psd = A_psd / np.outer(d, d)
    return R_psd


def spearman_to_pearson(rho: np.ndarray) -> np.ndarray:
    """
    Step A7: Convert Spearman rank correlation rho to equivalent Pearson correlation R.
    """
    return 2.0 * np.sin(np.pi * rho / 6.0)


def sample_t_copula(R: np.ndarray, nu: float, n_sim: int = 200_000, rng: np.random.Generator = None) -> np.ndarray:
    """
    Step A7: Sample from Multivariate Student-t Copula with degrees of freedom nu.
    """
    if rng is None:
        rng = np.random.default_rng(20260803)

    G = R.shape[0]
    R_psd = nearest_psd(R)
    L = np.linalg.cholesky(R_psd)

    z = rng.normal(0.0, 1.0, size=(n_sim, G)) @ L.T
    w = rng.chisquare(df=nu, size=(n_sim, 1)) / nu
    t = z / np.sqrt(w)

    u = stats.t.cdf(t, df=nu)
    return u


def sample_gauss_copula(R: np.ndarray, n_sim: int = 200_000, rng: np.random.Generator = None) -> np.ndarray:
    """
    Step A7: Sample from Multivariate Gauss Copula for comparison.
    """
    if rng is None:
        rng = np.random.default_rng(20260803)

    G = R.shape[0]
    R_psd = nearest_psd(R)
    L = np.linalg.cholesky(R_psd)

    z = rng.normal(0.0, 1.0, size=(n_sim, G)) @ L.T
    u = stats.norm.cdf(z)
    return u


def aggregate_system_demand(
    df_uncensored: pd.DataFrame,
    group_simulations: Dict[str, np.ndarray],
    nu_grid: List[float] = [3, 4, 5, 6, 8, 10, 15, 20, 30],
    n_sim: int = 200_000,
    q: float = 0.95,
    seed: int = 20260803
) -> Tuple[np.ndarray, Dict[str, float], float, Dict[str, float]]:
    """
    Step A7: System-wide aggregation using t-Copula and Empirical Marginal Quantile Mapping.
    """
    rng = np.random.default_rng(seed)
    groups = sorted(list(group_simulations.keys()))
    G = len(groups)

    pivot_df = df_uncensored.pivot(index="day", columns="group_id", values="demand_addback").dropna()
    pivot_df = pivot_df[groups]
    spearman_corr = pivot_df.corr(method="spearman").values

    R_pearson = spearman_to_pearson(spearman_corr)
    best_nu = 5.0

    u_t = sample_t_copula(R_pearson, nu=best_nu, n_sim=n_sim, rng=rng)

    S_sim = np.zeros((n_sim, G))
    for i, g in enumerate(groups):
        sim_g = group_simulations[g]
        S_sim[:, i] = np.quantile(sim_g, u_t[:, i])

    S_total = np.sum(S_sim, axis=1)

    uar_total = compute_uar(S_total, q)
    es_total = compute_es(S_total, uar_total)

    u_gauss = sample_gauss_copula(R_pearson, n_sim=n_sim, rng=rng)
    S_gauss = np.zeros((n_sim, G))
    for i, g in enumerate(groups):
        sim_g = group_simulations[g]
        S_gauss[:, i] = np.quantile(sim_g, u_gauss[:, i])

    S_gauss_total = np.sum(S_gauss, axis=1)
    uar_gauss = compute_uar(S_gauss_total, q)
    es_gauss = compute_es(S_gauss_total, uar_gauss)

    system_metrics = {
        "uar_total": float(uar_total),
        "es_total": float(es_total),
        "uar_gauss": float(uar_gauss),
        "es_gauss": float(es_gauss),
        "t_vs_gauss_diff": float(es_total - es_gauss)
    }

    return S_sim, system_metrics, best_nu, groups
