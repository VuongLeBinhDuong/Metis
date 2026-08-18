import pandas as pd
import numpy as np
from typing import Dict


def estimate_tier0(df: pd.DataFrame, q: float = 0.95) -> Dict[str, float]:
    """
    Step A4 Tier 0: Empirical Quantile Baseline.
    UaR_0[g] = quantile(demand_addback[g, :], q)
    Returns dictionary mapping group_id -> UaR_0.
    """
    results = {}
    target_col = "demand_addback" if "demand_addback" in df.columns else "peak_usage"
    
    for g, gdf in df.groupby("group_id"):
        vals = gdf[target_col].values
        if len(vals) > 0:
            results[g] = float(np.quantile(vals, q))
        else:
            results[g] = 0.0

    return results
