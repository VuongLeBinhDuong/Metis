import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List

from .contracts import ConfigA, check_quality_gates
from .a0_ingest import load_and_validate
from .a1_normalize import normalize_observations
from .a2_decensor import decensor_addback, fit_tobit
from .a3_features import build_features
from .models.baseline import estimate_tier0
from .models.tobit import estimate_tier1, predictive_sample
from .models.pooled import empirical_bayes_shrink, compute_effective_sample_size, lag1_autocorr
from .a5_conformal import apply_mondrian_conformal
from .a6_risk_measures import compute_risk_measures
from .a7_aggregate import aggregate_system_demand
from .a8_allocate import compute_euler_es_allocation
from .a9_validate import test_kupiec_pof, test_christoffersen, test_es_ratio
from .artifact import create_recommendation_artifact


def generate_synthetic_data_a(n_sessions: int = 250, seed: int = 20260803) -> pd.DataFrame:
    """Generates synthetic dataset for Problem A with 5 pools."""
    rng = np.random.default_rng(seed)
    groups = ["VIP-01", "VIP-02", "RETAIL-03", "RETAIL-07", "INST-02"]
    dates = pd.date_range(start="2025-08-01", periods=n_sessions, freq="B").strftime("%Y-%m-%d")

    records = []
    base_limits = {"VIP-01": 60.0, "VIP-02": 45.0, "RETAIL-03": 65.0, "RETAIL-07": 48.0, "INST-02": 35.0}

    for d in dates:
        mkt_ret = float(rng.normal(0.0005, 0.015))
        mkt_rv = float(np.abs(rng.normal(0.02, 0.008)))
        mkt_turnover = float(rng.uniform(15000, 35000))

        for g in groups:
            limit = base_limits[g]
            true_demand = float(rng.lognormal(mean=np.log(limit * 0.75), sigma=0.25))
            peak_usage = min(true_demand, limit)
            is_capped = true_demand >= limit * 0.999

            if is_capped:
                rejected_val = true_demand - limit + float(rng.uniform(0.5, 3.0))
                n_rejected = int(rng.integers(1, 10))
            else:
                rejected_val = 0.0
                n_rejected = 0

            records.append({
                "day": d,
                "group_id": g,
                "pool_limit": limit,
                "peak_usage": peak_usage,
                "is_capped": is_capped,
                "n_rejected": n_rejected,
                "rejected_value": rejected_val,
                "mkt_return_1d": mkt_ret,
                "mkt_rv_5d": mkt_rv,
                "mkt_turnover": mkt_turnover,
                "n_accounts": int(rng.integers(50, 500)),
                "avg_rtt": float(rng.uniform(1.2, 3.5)),
                "portfolio_hhi": float(rng.uniform(0.05, 0.25)),
                "group_age_days": 365,
                "has_transfer_log": True
            })

    return pd.DataFrame(records)


def run_pipeline_a(df_raw: pd.DataFrame = None, cfg: ConfigA = ConfigA()) -> Dict[str, Any]:
    """
    End-to-End Orchestrator for Problem A (Steps A0 to A9).
    """
    if df_raw is None:
        df_raw = generate_synthetic_data_a(n_sessions=cfg.min_sessions, seed=cfg.seed)

    # Step A0: Ingest & Quality Gates
    df, report = load_and_validate(df_raw, cfg)
    if not report.passed:
        raise ValueError(f"Pipeline A stopped at Quality Gate: {report.blocking}")

    # Step A1: Normalization
    df_norm = normalize_observations(df)

    # Step A2: Decensoring (Addback & Tobit)
    df_dec = decensor_addback(df_norm, dedup_window_min=cfg.dedup_window_min)

    # Step A3: Features & HMM
    df_feat, hmm_model, feature_cols = build_features(df_dec, is_train=True, seed=cfg.seed)

    # Split Train / Calibration / Test
    n_total = len(df_feat["day"].unique())
    train_size = n_total - cfg.calibration_window - cfg.test_window - cfg.buffer_sessions
    
    unique_days = sorted(df_feat["day"].unique())
    train_days = unique_days[:train_size]
    cal_days = unique_days[train_size + cfg.buffer_sessions : train_size + cfg.buffer_sessions + cfg.calibration_window]
    test_days = unique_days[-cfg.test_window:]

    df_train = df_feat[df_feat["day"].isin(train_days)].copy()
    df_cal = df_feat[df_feat["day"].isin(cal_days)].copy()
    df_test = df_feat[df_feat["day"].isin(test_days)].copy()

    # Step A4: Models (Tier 0, Tier 1, Tier 2)
    tier0_uar = estimate_tier0(df_train, q=cfg.q)
    tobit_fits = estimate_tier1(df_train, feature_cols)

    # Predictive Simulations
    rng = np.random.default_rng(cfg.seed)
    group_simulations = {}
    groups = sorted(df_feat["group_id"].unique())

    for g in groups:
        gdf_train = df_train[df_train["group_id"] == g]
        fit = tobit_fits[g]
        X_pool = gdf_train[feature_cols].values if len(feature_cols) > 0 else np.zeros((len(gdf_train), 0))
        sims = predictive_sample(fit, X_pool, n_sim=cfg.n_sim, rng=rng)
        group_simulations[g] = sims

    # Step A5: Mondrian Conformal Calibration
    cal_preds = {g: np.full(len(df_cal[df_cal["group_id"] == g]), float(np.quantile(group_simulations[g], cfg.q))) for g in groups}
    conformal_adjs = apply_mondrian_conformal(df_cal, cal_preds, q=cfg.q)

    # Step A6: Group Risk Measures (UaR, ES, Buffer)
    group_results = []
    for g in groups:
        sims = group_simulations[g] + conformal_adjs[g]
        uar_g, es_g, buf_g = compute_risk_measures(sims, cfg.q)
        
        # Test backtest on test set
        test_actual = df_test[df_test["group_id"] == g]["demand_addback"].values
        viol_rate, kupiec_p, kupiec_pass = test_kupiec_pof(test_actual, uar_g)
        chris_p, chris_pass = test_christoffersen(test_actual, uar_g)
        es_r, es_pass = test_es_ratio(test_actual, uar_g, es_g)

        cur_limit = float(df_test[df_test["group_id"] == g]["pool_limit"].iloc[-1])

        group_results.append({
            "group_id": g,
            "pool_current": cur_limit,
            "uar": round(uar_g, 1),
            "es": round(es_g, 1),
            "buffer": round(buf_g, 1),
            "conformal_adjustment": round(conformal_adjs[g], 2),
            "backtest": {
                "viol_rate": round(viol_rate, 3),
                "kupiec_p": round(kupiec_p, 3),
                "christoffersen_p": round(chris_p, 3),
                "es_ratio": round(es_r, 3)
            }
        })

    # Step A7: System Aggregation (Copula)
    S_sim, system_metrics, best_nu, group_order = aggregate_system_demand(
        df_dec, group_simulations, n_sim=cfg.n_sim, q=cfg.q, seed=cfg.seed
    )

    # Step A8: Euler Allocation
    contribs, allocs = compute_euler_es_allocation(S_sim, group_order, system_metrics["es_total"], cfg.safety_factor)

    for res_dict in group_results:
        g = res_dict["group_id"]
        res_dict["es_contribution"] = round(contribs[g], 3)
        res_dict["alloc_recommended"] = round(allocs[g], 1)

    # Step A9 & Artifact Packaging
    data_window = {
        "from": unique_days[0],
        "to": unique_days[-1],
        "n_sessions": n_total
    }

    quality_report_dict = {
        "passed": report.passed,
        "warnings": report.warnings
    }

    model_dict = {
        "tier_used": "tobit_pooled",
        "conformal_applied": True,
        "copula": {"family": "t", "nu": best_nu}
    }

    total_current_limit = sum([r["pool_current"] for r in group_results])

    system_dict = {
        "uar_total": round(system_metrics["uar_total"], 1),
        "es_total": round(system_metrics["es_total"], 1),
        "core_funding": round(system_metrics["uar_total"] * 1.05, 1),
        "stress_buffer": round(system_metrics["es_total"] - system_metrics["uar_total"], 1),
        "recommended_funding": round(system_metrics["es_total"] * cfg.safety_factor, 1),
        "available_funding": round(total_current_limit, 1),
        "headroom": round(total_current_limit - system_metrics["es_total"], 1),
        "overbooking_ratio": round(system_metrics["es_total"] / max(total_current_limit, 1.0), 2)
    }

    artifact = create_recommendation_artifact(
        version="2026.08.W32",
        scope_key="tenant=VPBANKS|plane=governance|problem=A",
        data_window=data_window,
        quality_report_dict=quality_report_dict,
        model_dict=model_dict,
        system_dict=system_dict,
        groups_list=group_results,
        status="DRAFT"
    )

    print(f"[PIPELINE A SUCCESS] Generated Artifact Content Hash: {artifact['content_hash']}")
    return artifact


if __name__ == "__main__":
    art = run_pipeline_a()
    import json
    print(json.dumps(art, indent=2))
