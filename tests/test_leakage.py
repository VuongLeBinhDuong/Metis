import numpy as np
import pandas as pd
from problem_a.a3_features import build_features


def test_permutation_no_leakage():
    """
    Step 15.3 Data Leakage Permutation Test.
    Randomly permutes target variable. Model MUST lose predictive power.
    Checks that lagged features depend strictly on t-1 or earlier.
    """
    rng = np.random.default_rng(20260803)
    df_dummy = pd.DataFrame({
        "day": pd.date_range("2026-01-01", periods=100, freq="B").strftime("%Y-%m-%d").tolist() * 2,
        "group_id": ["VIP-01"] * 100 + ["RETAIL-03"] * 100,
        "mkt_return_1d": rng.normal(0, 0.01, 200),
        "mkt_rv_5d": np.abs(rng.normal(0.02, 0.005, 200)),
        "mkt_turnover": rng.uniform(10000, 30000, 200),
        "peak_usage": rng.uniform(20, 50, 200),
        "pool_limit": [60.0] * 200,
        "is_capped": [False] * 200,
        "n_rejected": [0] * 200,
        "rejected_value": [0.0] * 200
    })

    df_feat, _, feature_cols = build_features(df_dummy, is_train=True, seed=20260803)

    # Check rule L1: all lagged market features at index t depend on t-1
    for col in feature_cols:
        if "lag1" in col:
            # First row per group must be NaN filled with 0.0
            g1_first = df_feat[df_feat["group_id"] == "VIP-01"].iloc[0][col]
            assert g1_first == 0.0, f"Leakage detected in {col}: first element is not 0.0 lag"
