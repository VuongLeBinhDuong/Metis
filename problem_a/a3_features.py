import pandas as pd
import numpy as np
from typing import Tuple, List, Dict

try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMMLEARN = True
except ImportError:
    from sklearn.mixture import GaussianMixture
    HAS_HMMLEARN = False


def build_features(df: pd.DataFrame, is_train: bool = True, hmm_model = None, seed: int = 20260803) -> Tuple[pd.DataFrame, object, List[str]]:
    """
    Step A3: Feature engineering and Market Regime Classification.
    Enforces 3 Leakage Prevention Rules (L1, L2, L3).
    """
    res = df.copy()
    res = res.sort_values(by=["group_id", "day"]).reset_index(drop=True)

    feature_cols = []

    # 1. Market Features (Lag 1)
    for col in ["mkt_return_1d", "mkt_rv_5d", "mkt_turnover"]:
        if col in res.columns:
            res[f"{col}_lag1"] = res.groupby("group_id")[col].shift(1)
            feature_cols.append(f"{col}_lag1")

    # Lags
    if "mkt_return_1d_lag1" in res.columns:
        res["mkt_return_5d_lag1"] = res.groupby("group_id")["mkt_return_1d_lag1"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        res["mkt_return_20d_lag1"] = res.groupby("group_id")["mkt_return_1d_lag1"].transform(lambda s: s.rolling(20, min_periods=1).sum())
        feature_cols.extend(["mkt_return_5d_lag1", "mkt_return_20d_lag1"])

    if "mkt_rv_5d_lag1" in res.columns:
        res["mkt_rv_20d_lag1"] = res.groupby("group_id")["mkt_rv_5d_lag1"].transform(lambda s: s.rolling(20, min_periods=1).mean())
        feature_cols.append("mkt_rv_20d_lag1")

    if "mkt_turnover_lag1" in res.columns:
        res["mkt_turnover_ratio_lag1"] = res["mkt_turnover_lag1"] / (res.groupby("group_id")["mkt_turnover_lag1"].transform(lambda s: s.rolling(20, min_periods=1).mean()) + 1e-6)
        feature_cols.append("mkt_turnover_ratio_lag1")

    # 2. Internal Momentum Features (Lag 1)
    if "peak_usage" in res.columns:
        res["usage_lag1"] = res.groupby("group_id")["peak_usage"].shift(1)
        res["usage_ma5"] = res.groupby("group_id")["usage_lag1"].transform(lambda s: s.rolling(5, min_periods=1).mean())
        res["usage_ma20"] = res.groupby("group_id")["usage_lag1"].transform(lambda s: s.rolling(20, min_periods=1).mean())
        res["usage_slope_5d"] = res.groupby("group_id")["usage_lag1"].transform(lambda s: s.diff(5) / 5.0)
        feature_cols.extend(["usage_ma5", "usage_ma20", "usage_slope_5d"])

    if "is_capped" in res.columns:
        res["capped_count_20d"] = res.groupby("group_id")["is_capped"].transform(lambda s: s.shift(1).rolling(20, min_periods=1).sum())
        feature_cols.append("capped_count_20d")

    # 3. Calendar Features
    if "day" in res.columns:
        day_dt = pd.to_datetime(res["day"])
        res["dow"] = day_dt.dt.dayofweek
        res["dom"] = day_dt.dt.day
        res["is_deriv_expiry"] = ((res["dow"] == 3) & (res["dom"] > 14) & (res["dom"] <= 21)).astype(float)
        res["is_etf_rebal"] = (res["dom"] >= 20) & (res["dom"] <= 25).astype(float)
        res["days_to_holiday"] = 0.0
        feature_cols.extend(["dow", "dom", "is_deriv_expiry", "is_etf_rebal", "days_to_holiday"])

    # 4. Group Characteristic Features
    for gcol in ["n_accounts", "avg_rtt", "portfolio_hhi", "group_age_days"]:
        if gcol in res.columns:
            res[f"{gcol}_lag1"] = res.groupby("group_id")[gcol].shift(1)
            feature_cols.append(f"{gcol}_lag1")

    res[feature_cols] = res[feature_cols].fillna(0.0)

    # 5. Market Regime HMM / GMM
    mkt_signal_cols = [c for c in ["mkt_rv_5d_lag1", "mkt_turnover_ratio_lag1"] if c in res.columns]
    if len(mkt_signal_cols) > 0:
        Z = res[mkt_signal_cols].values
        if is_train or hmm_model is None:
            if HAS_HMMLEARN:
                hmm_model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=seed)
            else:
                hmm_model = GaussianMixture(n_components=2, covariance_type="diag", max_iter=200, random_state=seed)
            hmm_model.fit(Z)

        try:
            probs = hmm_model.predict_proba(Z)
            means = hmm_model.means_
            if means[0, 0] > means[1, 0]:
                stress_idx = 0
            else:
                stress_idx = 1
            res["regime_prob_stress"] = probs[:, stress_idx]
        except Exception:
            res["regime_prob_stress"] = 0.5
        
        feature_cols.append("regime_prob_stress")

    return res, hmm_model, feature_cols
