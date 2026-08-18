import numpy as np
from typing import Tuple


def compute_uar(samples: np.ndarray, q: float = 0.95) -> float:
    """
    Step A6: Utilisation-at-Risk (UaR) = quantile(samples, q).
    """
    if len(samples) == 0:
        return 0.0
    return float(np.quantile(samples, q))


def compute_es(samples: np.ndarray, uar_val: float) -> float:
    """
    Step A6: Expected Shortfall (ES) = mean(samples[samples >= uar_val]).
    Invariant: ES >= UaR.
    """
    if len(samples) == 0:
        return 0.0
    tail = samples[samples >= uar_val]
    if len(tail) == 0:
        return float(uar_val)
    return float(np.mean(tail))


def compute_risk_measures(samples: np.ndarray, q: float = 0.95) -> Tuple[float, float, float]:
    """
    Returns (UaR, ES, buffer) where buffer = ES - UaR.
    """
    uar_val = compute_uar(samples, q)
    es_val = compute_es(samples, uar_val)
    buffer_val = es_val - uar_val
    return uar_val, es_val, buffer_val
