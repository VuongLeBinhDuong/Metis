import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from .b7_decision import RealTimeDecisionEngine, Order


def run_replay_simulation(
    df_orders: pd.DataFrame,
    lookup_table: dict,
    multiplier_m: float = 1.0
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Step B9: Replay Engine.
    Replays historic order stream through real-time 5-tier decision engine.
    Calculates Tradeoff Frontier metrics:
      - rejection_rate
      - total_borrowed_accepted
      - hhi_account_peak
    """
    engine = RealTimeDecisionEngine(lookup_table)
    engine.reset_daily_state()

    df_sorted = df_orders.sort_values("ts").reset_index(drop=True)
    results = []

    for idx, row in df_sorted.iterrows():
        order = Order(
            order_id=str(row.get("order_id", idx)),
            account=str(row["account"]),
            symbol=str(row["symbol"]),
            loan_value=float(row["loan_value"]),
            ts=int(row["ts"]),
            frame_idx=int(row.get("frame_idx", (row["ts"] // 900) % 16))
        )

        dec = engine.evaluate_order(order, multiplier_m=multiplier_m)
        results.append({
            "order_id": order.order_id,
            "accepted": dec.accepted,
            "reason_bitmask": dec.reason_bitmask,
            "reasons": "|".join(dec.reasons_list)
        })

    res_df = pd.DataFrame(results)
    n_orders = len(res_df)
    n_rejected = int((~res_df["accepted"]).sum())
    rejection_rate = n_rejected / float(n_orders) if n_orders > 0 else 0.0

    # Account concentration HHI
    accepted_orders = df_sorted[res_df["accepted"]]
    if len(accepted_orders) > 0:
        acc_totals = accepted_orders.groupby("account")["loan_value"].sum().values
        account_hhi = float(np.sum((acc_totals / np.sum(acc_totals))**2))
    else:
        account_hhi = 0.0

    metrics = {
        "n_orders": n_orders,
        "n_rejected": n_rejected,
        "rejection_rate": float(rejection_rate),
        "account_hhi": float(account_hhi),
        "total_loan_accepted": float(accepted_orders["loan_value"].sum()) if len(accepted_orders) > 0 else 0.0
    }

    return res_df, metrics
