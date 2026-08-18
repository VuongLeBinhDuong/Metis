import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple


def test_kupiec_pof(actual: np.ndarray, predicted_uar: float, alpha: float = 0.05) -> Tuple[float, float, bool]:
    """
    V-01: Kupiec Proportion of Failures (POF) test.
    """
    n = len(actual)
    if n == 0:
        return 0.0, 1.0, True

    x = np.sum(actual > predicted_uar)
    p_hat = x / float(n)
    p0 = alpha

    if x == 0:
        LR = -2.0 * n * np.log(1.0 - p0)
    elif x == n:
        LR = -2.0 * n * np.log(p0)
    else:
        LR = -2.0 * ((n - x) * np.log(1.0 - p0) + x * np.log(p0) - (n - x) * np.log(1.0 - p_hat) - x * np.log(p_hat))

    p_value = float(1.0 - stats.chi2.cdf(LR, df=1))
    passed = (0.03 <= p_hat <= 0.08) and (p_value > 0.01)
    return p_hat, p_value, passed


def test_christoffersen(actual: np.ndarray, predicted_uar: float) -> Tuple[float, bool]:
    """
    V-02: Christoffersen Independence test for exceedance clustering.
    """
    n = len(actual)
    if n < 5:
        return 1.0, True

    hits = (actual > predicted_uar).astype(int)
    n00 = n01 = n10 = n11 = 0

    for t in range(1, n):
        prev, curr = hits[t - 1], hits[t]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        elif prev == 1 and curr == 1:
            n11 += 1

    pi0 = n01 / float(n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = n11 / float(n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / float(n - 1) if (n - 1) > 0 else 0.0

    if pi0 == 0 and pi1 == 0:
        return 1.0, True

    num = (1.0 - pi)**(n00 + n10) * (pi**(n01 + n11))
    den = ((1.0 - pi0)**n00) * (pi0**n01) * ((1.0 - pi1)**n10) * (pi1**n11) if (1.0 - pi0) > 0 and pi0 > 0 and (1.0 - pi1) > 0 and pi1 > 0 else num

    if den == 0 or num == 0:
        return 1.0, True

    LR_ind = -2.0 * np.log(num / den)
    p_value = float(1.0 - stats.chi2.cdf(LR_ind, df=1))
    return p_value, p_value > 0.05


def test_es_ratio(actual: np.ndarray, predicted_uar: float, predicted_es: float) -> Tuple[float, bool]:
    """
    V-04: ES Ratio test = Actual Tail Average / Predicted ES.
    """
    tail = actual[actual > predicted_uar]
    if len(tail) == 0:
        return 1.0, True

    actual_es = float(np.mean(tail))
    es_ratio = actual_es / predicted_es if predicted_es > 0 else 1.0
    passed = 0.90 <= es_ratio <= 1.10
    return float(es_ratio), passed


def compute_psi(initial: np.ndarray, target: np.ndarray, num_buckets: int = 10) -> float:
    """
    Population Stability Index (PSI) to monitor feature & output distribution drift.
    """
    if len(initial) == 0 or len(target) == 0:
        return 0.0

    percentiles = np.linspace(0, 100, num_buckets + 1)
    buckets = np.percentile(initial, percentiles)
    buckets[0] -= 1e-5
    buckets[-1] += 1e-5

    init_counts, _ = np.histogram(initial, bins=buckets)
    target_counts, _ = np.histogram(target, bins=buckets)

    init_pct = init_counts / float(len(initial))
    target_pct = target_counts / float(len(target))

    init_pct = np.where(init_pct == 0, 1e-4, init_pct)
    target_pct = np.where(target_pct == 0, 1e-4, target_pct)

    psi_val = np.sum((target_pct - init_pct) * np.log(target_pct / init_pct))
    return float(psi_val)
