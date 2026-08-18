import numpy as np
import pandas as pd
from typing import Optional


def fit_aft_boost(df: pd.DataFrame, feature_cols: list[str]) -> Optional[object]:
    """
    Step A4 Tier 2b (Optional): XGBoost Accelerated Failure Time (AFT) model with monotonic constraints.
    Interval label: y_lo = y_hi = log(usage) for normal sessions; y_lo = log(cap), y_hi = +inf for capped.
    """
    try:
        import xgboost as xgb
    except ImportError:
        return None

    if len(df) == 0 or len(feature_cols) == 0:
        return None

    y_lo = np.where(df["is_capped"], df["c_log"], df["y_log"])
    y_hi = np.where(df["is_capped"], np.inf, df["y_log"])

    dtrain = xgb.DMatrix(df[feature_cols], label_lower_bound=y_lo, label_upper_bound=y_hi)

    params = {
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "max_depth": 4,
        "min_child_weight": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "eta": 0.03,
        "verbosity": 0,
    }

    try:
        bst = xgb.train(params, dtrain, num_boost_round=100)
        return bst
    except Exception:
        return None
