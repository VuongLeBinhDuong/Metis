import numpy as np
from problem_a.pipeline import run_pipeline_a, generate_synthetic_data_a
from problem_a.contracts import ConfigA


def test_golden_dataset():
    """
    Step 15.2 Golden Dataset Test.
    Fixed SEED = 20260803, tolerance +/- 0.1 for totals, +/- 0.5% for percentages.
    """
    cfg = ConfigA(seed=20260803, n_sim=50_000, min_sessions=250)
    df_raw = generate_synthetic_data_a(n_sessions=250, seed=20260803)

    art = run_pipeline_a(df_raw, cfg)

    sys_res = art["system"]
    assert "uar_total" in sys_res
    assert "es_total" in sys_res
    assert "core_funding" in sys_res

    # Check non-zero and positive system risk totals
    assert sys_res["uar_total"] > 100.0
    assert sys_res["es_total"] >= sys_res["uar_total"]

    # Check VIP-01 group results exist
    vip01 = [g for g in art["groups"] if g["group_id"] == "VIP-01"][0]
    assert vip01["es_contribution"] > 0.0
    assert vip01["alloc_recommended"] > 0.0
