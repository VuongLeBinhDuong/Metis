import pandas as pd
import numpy as np
from typing import Dict, Any, List

from .b0_ingest import ConfigB, check_quality_gates_b
from .b1_intents import reconstruct_original_intents, estimate_tau_lognormal_mixture
from .b2_rhythm import fit_day_type_clustering
from .b3_demand import estimate_distinct_accounts_eb
from .b4_symbol import compute_symbol_dtl_cap
from .b5_distill import distill_lookup_table
from .b6_controller import IntradayPIController
from .b7_decision import RealTimeDecisionEngine, Order
from .b8_split_detection import detect_order_splitting_behaviors, compute_hhi
from .b9_backtest import run_replay_simulation


def generate_synthetic_orders_b(n_orders: int = 2000, seed: int = 20260803) -> pd.DataFrame:
    """Generates synthetic intraday order stream for Problem B across multiple days."""
    rng = np.random.default_rng(seed)
    accounts = [f"ACC_{i:03d}" for i in range(1, 51)]
    symbols = ["FPT", "SSI", "HPG", "VHM", "TCB", "MSN", "VNM", "MWG", "TDH", "DIG"]
    groups = ["VIP-01", "VIP-02", "RETAIL-03", "RETAIL-07", "INST-02"]
    dates = pd.date_range("2026-08-01", periods=20, freq="B").strftime("%Y-%m-%d")

    records = []
    orders_per_day = n_orders // len(dates)

    for d in dates:
        current_ts = 0
        for i in range(orders_per_day):
            current_ts += int(rng.exponential(scale=12.0))
            if current_ts > 14400:
                current_ts = 14400

            acc = rng.choice(accounts)
            sym = rng.choice(symbols)
            grp = rng.choice(groups)
            val = float(np.round(rng.lognormal(mean=np.log(800.0), sigma=0.8), 1))

            records.append({
                "order_id": f"ORD_{d}_{i+1:04d}",
                "day": d,
                "group_id": grp,
                "account": acc,
                "symbol": sym,
                "ts": current_ts,
                "loan_value": val,
                "reason": "ACCEPT"
            })

    df = pd.DataFrame(records)
    df["frame_idx"] = (df["ts"] // 900).clip(0, 15)
    return df


def run_pipeline_b(df_orders: pd.DataFrame = None, cfg: ConfigB = ConfigB()) -> Dict[str, Any]:
    """
    End-to-End Orchestrator for Problem B (3 Loops Architecture).
    """
    if df_orders is None:
        df_orders = generate_synthetic_orders_b(n_orders=1500, seed=20260803)

    # Step B0: Quality Gates
    report = check_quality_gates_b(df_orders, cfg)
    if not report.passed:
        raise ValueError(f"Pipeline B stopped: {report.blocking}")

    # Step B1: Original Intent Reconstruction
    df_intents = reconstruct_original_intents(df_orders, tau_sec=cfg.dedup_window_sec)

    # Step B2: Day Type Rhythm Classification
    kmeans_model, pca_model, day_type_names = fit_day_type_clustering(df_intents, n_clusters=4)

    # Step B3: Expected Distinct Accounts Estimation
    shrunk_accounts_grid = estimate_distinct_accounts_eb(df_intents)

    # Step B4: Symbol DTL Caps
    symbols = df_orders["symbol"].unique()
    symbol_caps = {}
    for s in symbols:
        symbol_caps[s] = compute_symbol_dtl_cap(adtv_20d=25_000.0, loan_ratio=0.50, participation_rate=cfg.participation_rate, dtl_max_days=cfg.dtl_max_days)

    # Step B5: Distillation to Lookup Table Artifact (Slow Loop)
    base_frame_caps = np.tile(np.linspace(20000, 60000, 4), (16, 1))
    lookup_table = distill_lookup_table(base_frame_caps, symbol_caps, version="2026.08.B1")

    # Step B6 & B7: Intraday PI Controller & Decision Engine (Medium + Fast Loops)
    controller = IntradayPIController()
    replay_df, backtest_metrics = run_replay_simulation(df_orders, lookup_table, multiplier_m=controller.current_m)

    # Step B8: Split Detection & Circumvention
    circumvention_report = detect_order_splitting_behaviors(df_intents)

    result = {
        "lookup_table_artifact": lookup_table,
        "backtest_metrics": backtest_metrics,
        "flagged_accounts_count": int(circumvention_report["flagged_circumvention"].sum()),
        "intents_reconstructed_count": len(df_intents)
    }

    print(f"[PIPELINE B SUCCESS] Replay Rejection Rate: {backtest_metrics['rejection_rate']:.2%}, Account HHI: {backtest_metrics['account_hhi']:.4f}")
    return result


if __name__ == "__main__":
    res = run_pipeline_b()
    print(res["backtest_metrics"])
