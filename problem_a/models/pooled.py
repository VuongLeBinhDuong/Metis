import numpy as np
from typing import Tuple


def empirical_bayes_shrink(theta: np.ndarray, se2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Step A4 Tier 2: Empirical Bayes James-Stein Shrinkage across groups.
      theta : individual group estimations, shape (G,)
      se2   : variance of individual estimations, shape (G,)
    Returns (theta_shrunk, w).
    """
    theta_bar = float(np.mean(theta))
    var_theta = float(np.var(theta, ddof=1)) if len(theta) > 1 else 0.0
    mean_se2 = float(np.mean(se2))

    tau2 = max(var_theta - mean_se2, 1e-8)
    w = tau2 / (tau2 + se2)
    theta_shrunk = w * theta + (1.0 - w) * theta_bar

    return theta_shrunk, w


def compute_effective_sample_size(n: float, phi: float) -> float:
    """
    n_eff[g] = n[g] * (1 - phi[g]) / (1 + phi[g])
    where phi is lag-1 autocorrelation.
    """
    phi_clipped = np.clip(phi, -0.99, 0.99)
    return float(n * (1.0 - phi_clipped) / (1.0 + phi_clipped))


def lag1_autocorr(x: np.ndarray) -> float:
    """Computes lag-1 autocorrelation of 1D array x."""
    if len(x) < 2:
        return 0.0
    x_diff = x - np.mean(x)
    var = np.var(x)
    if var == 0:
        return 0.0
    return float(np.mean(x_diff[:-1] * x_diff[1:]) / var)
