import numpy as np
import pandas as pd
from typing import Dict, List


def compute_hhi(values: np.ndarray) -> float:
    """
    Step B8: Herfindahl-Hirschman Index (HHI) concentration metric.
      HHI = sum( (v_i / sum_v)^2 )
    Returns HHI in [1/N, 1.0].
    """
    total = np.sum(values)
    if total <= 0:
        return 0.0
    shares = values / float(total)
    return float(np.sum(shares**2))


def detect_order_splitting_behaviors(df_intents: pd.DataFrame, single_cap: float = 5_000.0) -> pd.DataFrame:
    """
    Step B8: Detect accounts engaging in order splitting to bypass limits.
    Calculates behavioral features:
      - n_orders_per_intent
      - avg_inter_order_sec
      - value_clustering_ratio (values close to single_cap * 0.90..0.99)
      - account_hhi
    """
    df = df_intents.copy()

    # Rule-based score
    acc_summary = df.groupby(["account"]).agg(
        total_intents=("intent_id", "count"),
        total_orders=("n_orders", "sum"),
        avg_orders_per_intent=("n_orders", "mean"),
        total_borrowed=("intent_value", "sum"),
        near_cap_orders=("max_single_order", lambda v: np.sum((v >= single_cap * 0.85) & (v <= single_cap * 1.0)))
    ).reset_index()

    acc_summary["orders_per_intent_ratio"] = acc_summary["total_orders"] / acc_summary["total_intents"]
    acc_summary["near_cap_ratio"] = acc_summary["near_cap_orders"] / acc_summary["total_orders"]

    # Circumvention risk score in [0.0, 1.0]
    acc_summary["risk_score"] = np.clip(
        0.5 * acc_summary["near_cap_ratio"] + 0.5 * (acc_summary["orders_per_intent_ratio"] > 3).astype(float),
        0.0, 1.0
    )

    acc_summary["flagged_circumvention"] = acc_summary["risk_score"] > 0.6
    return acc_summary
