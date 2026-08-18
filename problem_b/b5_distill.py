import numpy as np
import pandas as pd
from scipy import optimize
from typing import Dict, Any, List
import json
import hashlib
from datetime import datetime


def enforce_isotonic_monotonicity(raw_caps: np.ndarray) -> np.ndarray:
    """
    Step B5: Enforces monotonic non-decreasing property across liquidity tiers using Isotonic Regression.
    """
    try:
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(out_of_bounds="clip")
        x = np.arange(len(raw_caps))
        return ir.fit_transform(x, raw_caps)
    except ImportError:
        # Simple cumulative max fallback
        return np.maximum.accumulate(raw_caps)


def distill_lookup_table(
    base_frame_caps: np.ndarray, # shape (16, 4)
    symbol_dtl_caps: Dict[str, float],
    version: str = "2026.08.B1"
) -> Dict[str, Any]:
    """
    Step B5: Distills complex models into a versioned, static, deterministic Lookup Table Artifact.
    Table dimensions: 16 intraday 15-min frames x 4 liquidity tiers x 4 day types.
    """
    # Enforce monotonicity across liquidity tiers for each frame
    distilled_frames = np.zeros_like(base_frame_caps)
    for f in range(base_frame_caps.shape[0]):
        distilled_frames[f, :] = enforce_isotonic_monotonicity(base_frame_caps[f, :])

    table_data = {
        "artifact_type": "intraday_limit_lookup_table",
        "version": version,
        "generated_at": datetime.now().isoformat(),
        "n_frames": 16,
        "n_tiers": 4,
        "frame_tier_caps": distilled_frames.tolist(),
        "symbol_caps": symbol_dtl_caps
    }

    serialized = json.dumps(table_data, sort_keys=True)
    table_data["content_hash"] = "sha256:" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    table_data["approval"] = {"maker": None, "checker": None, "status": "DRAFT"}

    return table_data
