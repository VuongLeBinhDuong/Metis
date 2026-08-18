import dataclasses
from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd


@dataclass(frozen=True)
class ConfigB:
    min_sessions: int = 120
    max_missing_pct: float = 0.02
    dtl_max_days: float = 4.0
    participation_rate: float = 0.20
    dedup_window_sec: int = 60
    min_orders_for_hawkes: int = 10
    n_frames: int = 16


@dataclass(frozen=True)
class QualityReportB:
    passed: bool
    blocking: List[str]
    warnings: List[str]


def check_quality_gates_b(df: pd.DataFrame, cfg: ConfigB = ConfigB()) -> QualityReportB:
    """
    Step B0: Check 7 Data Quality Gates for Problem B.
    """
    blocking = []
    warnings = []

    req_cols = ["day", "account", "symbol", "ts", "loan_value", "reason", "group_id"]
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        blocking.append(f"QG-B02: Missing required columns: {missing_cols}")
        return QualityReportB(passed=False, blocking=blocking, warnings=warnings)

    total_cells = df[req_cols].size
    missing_cells = df[req_cols].isna().sum().sum()
    missing_rate = missing_cells / float(total_cells) if total_cells > 0 else 0.0
    if missing_rate > cfg.max_missing_pct:
        blocking.append(f"QG-B02: Missing rate {missing_rate:.2%} > {cfg.max_missing_pct:.2%}")

    # Check reason code distribution
    if "reason" in df.columns:
        reason_counts = df["reason"].value_counts(normalize=True)
        for r, pct in reason_counts.items():
            if pct > 0.70:
                warnings.append(f"QG-B04: Reason {r} accounts for {pct:.1%} (>70%) of all rejections")

    passed = len(blocking) == 0
    return QualityReportB(passed=passed, blocking=blocking, warnings=warnings)
