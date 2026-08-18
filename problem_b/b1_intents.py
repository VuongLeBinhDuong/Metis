import numpy as np
import pandas as pd
from scipy import stats, optimize
from typing import Tuple, List, Dict


def estimate_tau_lognormal_mixture(inter_order_times: np.ndarray) -> float:
    """
    Step B1 Tier 1: 2-lognormal mixture model using EM algorithm to estimate inter-order time cutoff tau.
    Returns tau (in seconds) where posterior probabilities of 2 components cross.
    """
    valid_times = inter_order_times[inter_order_times > 0]
    if len(valid_times) < 20:
        return 60.0  # Fallback default

    log_times = np.log(valid_times)

    # Simple initialization: kmeans-like 2 component split
    med = np.median(log_times)
    c1 = log_times[log_times <= med]
    c2 = log_times[log_times > med]

    mu1, std1 = np.mean(c1), max(np.std(c1), 0.1)
    mu2, std2 = np.mean(c2), max(np.std(c2), 0.1)
    pi1 = 0.5

    # 10 iterations EM
    for _ in range(10):
        # E-step
        pdf1 = stats.norm.pdf(log_times, mu1, std1)
        pdf2 = stats.norm.pdf(log_times, mu2, std2)
        denom = pi1 * pdf1 + (1.0 - pi1) * pdf2 + 1e-12
        gamma1 = (pi1 * pdf1) / denom

        # M-step
        n1 = np.sum(gamma1)
        n2 = len(log_times) - n1
        if n1 < 2 or n2 < 2:
            break

        pi1 = n1 / float(len(log_times))
        mu1 = float(np.sum(gamma1 * log_times) / n1)
        mu2 = float(np.sum((1.0 - gamma1) * log_times) / n2)
        std1 = max(float(np.sqrt(np.sum(gamma1 * (log_times - mu1)**2) / n1)), 0.1)
        std2 = max(float(np.sqrt(np.sum((1.0 - gamma1) * (log_times - mu2)**2) / n2)), 0.1)

    # Find intersection point tau
    x_grid = np.linspace(0.0, 10.0, 1000)
    p1 = pi1 * stats.norm.pdf(x_grid, mu1, std1)
    p2 = (1.0 - pi1) * stats.norm.pdf(x_grid, mu2, std2)
    diff = np.abs(p1 - p2)
    min_idx = np.argmin(diff)
    tau = float(np.exp(x_grid[min_idx]))

    return float(np.clip(tau, 5.0, 300.0))


def reconstruct_original_intents(df_orders: pd.DataFrame, tau_sec: float = 60.0) -> pd.DataFrame:
    """
    Step B1: Group small split orders into Original Intents.
    Orders per (day, account, symbol) within tau_sec of previous order are clustered into 1 intent.
    Intent value = sum or max of order values.
    """
    df_sorted = df_orders.sort_values(by=["day", "account", "symbol", "ts"]).reset_index(drop=True)
    df_sorted["intent_id"] = 0

    intent_counter = 0
    intents = []

    for (d, acc, sym), group in df_sorted.groupby(["day", "account", "symbol"]):
        last_ts = -1e9
        current_intent = intent_counter

        for idx, row in group.iterrows():
            ts = row["ts"]
            if ts - last_ts > tau_sec:
                intent_counter += 1
                current_intent = intent_counter

            last_ts = ts
            intents.append(current_intent)

    df_sorted["intent_id"] = intents

    # Summarize per intent
    intent_summary = df_sorted.groupby(["day", "group_id", "account", "symbol", "intent_id"]).agg(
        ts_start=("ts", "min"),
        ts_end=("ts", "max"),
        n_orders=("loan_value", "count"),
        intent_value=("loan_value", "sum"),
        max_single_order=("loan_value", "max"),
        is_rejected=("reason", lambda r: any(r != "ACCEPT"))
    ).reset_index()

    # Assign 15-min intraday frame (0 to 15, for 240-min continuous market)
    intent_summary["frame_idx"] = (intent_summary["ts_start"] // (15 * 60)).astype(int).clip(0, 15)

    return intent_summary
