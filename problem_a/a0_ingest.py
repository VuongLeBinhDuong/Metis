import pandas as pd
from typing import Tuple
from .contracts import ConfigA, QualityReport, check_quality_gates


def load_and_validate(source: pd.DataFrame, cfg: ConfigA = ConfigA()) -> Tuple[pd.DataFrame, QualityReport]:
    """
    Step A0: Load and validate raw input data.
    MUST be called before any downstream step. If report.passed is False, pipeline stops.
    """
    df = source.copy()
    
    # Pre-sorting
    if "day" in df.columns and "group_id" in df.columns:
        df = df.sort_values(by=["group_id", "day"]).reset_index(drop=True)

    report = check_quality_gates(df, cfg)

    if not report.passed:
        print(f"[PIPELINE STOPPED] Quality Gate Validation Failed: {report.blocking}")

    return df, report
