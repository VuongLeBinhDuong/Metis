import dataclasses
from dataclasses import dataclass
from typing import List, Tuple, Optional
import pandas as pd
import numpy as np


@dataclass(frozen=True)
class ConfigA:
    q: float = 0.95
    n_sim: int = 200_000
    seed: int = 20260803
    min_sessions: int = 250
    max_missing_pct: float = 0.02
    max_capped_rate: float = 0.40
    calibration_window: int = 60
    min_cal_sessions: int = 20
    buffer_sessions: int = 5
    test_window: int = 60
    step_sessions: int = 20
    dedup_window_min: int = 5
    safety_factor: float = 1.0


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    blocking: List[str]
    warnings: List[str]


def check_quality_gates(df: pd.DataFrame, cfg: ConfigA = ConfigA()) -> QualityReport:
    """
    Check 7 Data Quality Gates for Problem A (QG-01 to QG-07).
    """
    blocking = []
    warnings = []

    required_cols = [
        "day", "group_id", "pool_limit", "peak_usage", "is_capped",
        "n_rejected", "rejected_value", "mkt_return_1d", "mkt_rv_5d", "mkt_turnover"
    ]

    # Check required columns
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        blocking.append(f"QG-02: Missing required columns: {missing_cols}")
        return QualityReport(passed=False, blocking=blocking, warnings=warnings)

    # QG-07: Duplicate (day, group_id)
    dups = df.duplicated(subset=["day", "group_id"]).sum()
    if dups > 0:
        blocking.append(f"QG-07: Found {dups} duplicate (day, group_id) records")

    # QG-02: Missing data rate in mandatory fields
    total_cells = df[required_cols].size
    missing_cells = df[required_cols].isna().sum().sum()
    missing_rate = missing_cells / float(total_cells) if total_cells > 0 else 0.0
    if missing_rate > cfg.max_missing_pct:
        blocking.append(f"QG-02: Overall missing data rate {missing_rate:.2%} > {cfg.max_missing_pct:.2%}")

    # Per group checks
    groups = df["group_id"].unique()
    for g in groups:
        gdf = df[df["group_id"] == g]
        n_obs = len(gdf)

        # QG-01: Number of sessions per group < min_sessions
        if n_obs < cfg.min_sessions:
            blocking.append(f"QG-01: Group {g} has only {n_obs} sessions (< {cfg.min_sessions})")

        # QG-03: Group is_capped but n_rejected == 0 across all sessions
        capped_sessions = gdf[gdf["is_capped"] == True]
        if len(capped_sessions) > 0 and capped_sessions["n_rejected"].sum() == 0:
            blocking.append(f"QG-03: Group {g} has is_capped=True but n_rejected=0 in all sessions")

        # QG-04: Capped session rate per group > max_capped_rate (warning)
        capped_rate = len(capped_sessions) / float(n_obs) if n_obs > 0 else 0.0
        if capped_rate > cfg.max_capped_rate:
            warnings.append(f"QG-04: Group {g} capped rate {capped_rate:.2%} > {cfg.max_capped_rate:.2%}")

        # QG-06: peak_usage > pool_limit * 1.001
        invalid_peak = gdf[gdf["peak_usage"] > gdf["pool_limit"] * 1.001]
        if len(invalid_peak) > 0:
            blocking.append(f"QG-06: Group {g} has {len(invalid_peak)} rows where peak_usage > pool_limit * 1.001")

    # QG-05: pool_limit changes without transfer log (Simulated check/warning)
    for g in groups:
        gdf = df[df["group_id"] == g].sort_values("day")
        limit_changes = (gdf["pool_limit"].diff().abs() > 1e-5)
        if "has_transfer_log" in gdf.columns:
            unlogged = gdf[limit_changes & (gdf["has_transfer_log"] == False)]
            if len(unlogged) > 0:
                warnings.append(f"QG-05: Group {g} has {len(unlogged)} unlogged pool_limit changes")

    passed = len(blocking) == 0
    return QualityReport(passed=passed, blocking=blocking, warnings=warnings)
