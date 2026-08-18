import numpy as np
import pandas as pd
from typing import Dict, Tuple


def estimate_distinct_accounts_eb(df_intents: pd.DataFrame, n_frames: int = 16, n_clusters: int = 4) -> np.ndarray:
    """
    Step B3: Estimates expected distinct borrowing accounts N_expected(k, frame) across 64 cells
    (16 frames x 4 day types) using Empirical Bayes Shrinkage.
    Returns 2D matrix of shape (n_clusters, n_frames).
    """
    # Count distinct accounts per (day, day_type, frame_idx)
    if "day_type" not in df_intents.columns:
        df_intents = df_intents.copy()
        df_intents["day_type"] = 0

    grid = np.zeros((n_clusters, n_frames))
    counts_grid = np.zeros((n_clusters, n_frames))

    grouped = df_intents.groupby(["day", "day_type", "frame_idx"])["account"].nunique().reset_index()

    for (k, f), sub in grouped.groupby(["day_type", "frame_idx"]):
        if 0 <= k < n_clusters and 0 <= f < n_frames:
            grid[k, f] = np.mean(sub["account"])
            counts_grid[k, f] = len(sub)

    overall_mean = np.mean(grid[counts_grid > 0]) if np.sum(counts_grid > 0) > 0 else 10.0

    # Apply shrinkage: lambda_cell = count / (count + 5)
    lambda_grid = counts_grid / (counts_grid + 5.0)
    shrunk_grid = lambda_grid * grid + (1.0 - lambda_grid) * overall_mean

    return np.clip(shrunk_grid, 1.0, None)
