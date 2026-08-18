import numpy as np
import pandas as pd
from typing import Dict


def conformal_adjust(y_cal: np.ndarray, q_hat_cal: np.ndarray, q: float = 0.95) -> float:
    """
    Step A5: Mondrian Stratified One-Sided Conformal Calibration for upper quantile.
    """
    E = y_cal - q_hat_cal
    n = len(E)
    if n < 20:
        return 0.0

    k = int(np.ceil((n + 1) * q)) - 1
    sorted_E = np.sort(E)
    return float(sorted_E[min(k, n - 1)])


def apply_mondrian_conformal(
    df_cal: pd.DataFrame,
    predictions_cal: Dict[str, np.ndarray],
    q: float = 0.95
) -> Dict[str, float]:
    """
    Applies Mondrian (per-group) Conformal Calibration on calibration set.
    """
    adjustments = {}
    target_col = "demand_addback" if "demand_addback" in df_cal.columns else "peak_usage"

    for g, gdf in df_cal.groupby("group_id"):
        if g in predictions_cal:
            y_cal = gdf[target_col].values
            q_hat_cal = predictions_cal[g]
            adjustments[g] = conformal_adjust(y_cal, q_hat_cal, q=q)
        else:
            adjustments[g] = 0.0

    return adjustments
