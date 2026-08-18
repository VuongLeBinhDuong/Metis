import numpy as np
import pandas as pd
from typing import Dict, Tuple
from ..a2_decensor import fit_tobit, TobitFit


def estimate_tier1(df: pd.DataFrame, feature_cols: list[str]) -> Dict[str, TobitFit]:
    """
    Step A4 Tier 1: Group-level Tobit MLE models.
    Returns dictionary mapping group_id -> TobitFit.
    """
    fits = {}
    for g, gdf in df.groupby("group_id"):
        y = gdf["y_log"].values
        c = gdf["c_log"].values
        censored = gdf["is_capped"].values.astype(bool)
        
        if len(feature_cols) > 0 and set(feature_cols).issubset(gdf.columns):
            x = gdf[feature_cols].values
        else:
            x = np.zeros((len(gdf), 0))

        fit = fit_tobit(y, x, censored, c)
        fits[g] = fit

    return fits


def predictive_sample(fit: TobitFit, X_pool: np.ndarray, n_sim: int = 200_000, rng: np.random.Generator = None) -> np.ndarray:
    """
    Sample from Tobit predictive distribution using market factor bootstrap:
      idx = rng.integers(0, len(X_pool), size=n_sim)
      mu = alpha + X_pool[idx] @ beta
      return exp(mu + Normal(0, sigma))
    """
    if rng is None:
        rng = np.random.default_rng(20260803)

    if X_pool.shape[1] == 0 or len(fit.beta) == 0:
        mu = fit.alpha
        sim_log = mu + rng.normal(0.0, fit.sigma, size=n_sim)
    else:
        idx = rng.integers(0, len(X_pool), size=n_sim)
        mu = fit.alpha + X_pool[idx] @ fit.beta
        sim_log = mu + rng.normal(0.0, fit.sigma, size=n_sim)

    return np.exp(np.asarray(sim_log, dtype=float))
