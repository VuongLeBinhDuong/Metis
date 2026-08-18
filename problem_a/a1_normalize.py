import pandas as pd
import numpy as np


def normalize_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step A1: Normalization of observation unit.
    Transforms peak_usage and pool_limit into natural logarithm scale:
      y[g,t] = log(peak_usage[g,t])
      c[g,t] = log(pool_limit[g,t])
    """
    res = df.copy()
    
    # Ensure positive non-zero values for log
    peak_usage_clipped = np.clip(res["peak_usage"].values, 1e-4, None)
    pool_limit_clipped = np.clip(res["pool_limit"].values, 1e-4, None)

    res["y_log"] = np.log(peak_usage_clipped)
    res["c_log"] = np.log(pool_limit_clipped)
    
    # Derivation of is_capped if not exact
    if "is_capped" not in res.columns:
        res["is_capped"] = res["peak_usage"] >= res["pool_limit"] * 0.999

    return res
