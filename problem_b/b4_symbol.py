import numpy as np
import pandas as pd
from typing import Dict, Tuple


def compute_symbol_dtl_cap(
    adtv_20d: float,
    loan_ratio: float,
    participation_rate: float = 0.20,
    dtl_max_days: float = 4.0
) -> float:
    """
    Step B4 TIER 5: Symbol Daily Exposure Cap based on Days To Liquidate (DTL).
      cap_symbol_day = (ADTV_20d * participation_rate * DTL_max_days) / loan_ratio
    Returns cap in currency units.
    """
    safe_loan_ratio = max(loan_ratio, 0.10)
    cap = (adtv_20d * participation_rate * dtl_max_days) / safe_loan_ratio
    return float(cap)


def predict_har_adtv(adtv_history: np.ndarray) -> float:
    """
    Step B4: Heterogeneous Autoregressive (HAR) model for forecasting ADTV:
      ADTV_{t} = b0 + b_d * ADTV_{t-1} + b_w * ADTV_{w} + b_m * ADTV_{m}
    """
    if len(adtv_history) == 0:
        return 1000.0

    d = adtv_history[-1]
    w = np.mean(adtv_history[-5:]) if len(adtv_history) >= 5 else d
    m = np.mean(adtv_history[-20:]) if len(adtv_history) >= 20 else w

    forecast = 0.1 * m + 0.45 * d + 0.35 * w + 0.1 * m
    return float(forecast)
