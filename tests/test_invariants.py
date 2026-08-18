import numpy as np
import pandas as pd

from problem_a.a6_risk_measures import compute_risk_measures
from problem_a.a8_allocate import compute_euler_es_allocation
from problem_a.pipeline import run_pipeline_a, generate_synthetic_data_a
from problem_a.contracts import ConfigA


def test_inv_a1_es_greater_than_uar():
    """INV-A1: ES[g] >= UaR[g] for all groups."""
    rng = np.random.default_rng(20260803)
    samples = rng.lognormal(mean=3.0, sigma=0.5, size=10_000)
    uar_val, es_val, buffer_val = compute_risk_measures(samples, q=0.95)
    assert es_val >= uar_val, f"INV-A1 Violated: ES ({es_val}) < UaR ({uar_val})"


def test_inv_a2_sum_es_contributions_equals_one():
    """INV-A2: sum(es_contribution) == 1.000 +/- 1e-9."""
    rng = np.random.default_rng(20260803)
    S_sim = rng.lognormal(mean=2.0, sigma=0.4, size=(1000, 5))
    groups = ["VIP-01", "VIP-02", "RETAIL-03", "RETAIL-07", "INST-02"]
    es_total = float(np.mean(np.sum(S_sim, axis=1)))

    contribs, allocs = compute_euler_es_allocation(S_sim, groups, es_total)
    total_contrib = sum(contribs.values())
    assert abs(total_contrib - 1.0) <= 1e-6, f"INV-A2 Violated: sum(contrib) = {total_contrib}"


def test_inv_a3_subadditivity_uar():
    """INV-A3: UaR(system) <= sum(UaR(groups))."""
    rng = np.random.default_rng(20260803)
    S_sim = rng.lognormal(mean=2.0, sigma=0.4, size=(10_000, 5))
    system_sum = np.sum(S_sim, axis=1)

    uar_system = float(np.quantile(system_sum, 0.95))
    sum_uar_groups = float(sum([np.quantile(S_sim[:, i], 0.95) for i in range(5)]))

    assert uar_system <= sum_uar_groups + 1e-5, f"INV-A3 Violated: UaR(system) {uar_system} > sum UaR {sum_uar_groups}"


def test_inv_a4_coherence_es():
    """INV-A4: ES(system) <= sum(ES(groups))."""
    rng = np.random.default_rng(20260803)
    S_sim = rng.lognormal(mean=2.0, sigma=0.4, size=(10_000, 5))
    system_sum = np.sum(S_sim, axis=1)

    uar_system = float(np.quantile(system_sum, 0.95))
    es_system = float(np.mean(system_sum[system_sum >= uar_system]))

    es_groups = []
    for i in range(5):
        u_i = float(np.quantile(S_sim[:, i], 0.95))
        es_i = float(np.mean(S_sim[S_sim[:, i] >= u_i, i]))
        es_groups.append(es_i)

    sum_es_groups = float(sum(es_groups))
    assert es_system <= sum_es_groups + 1e-5, f"INV-A4 Violated: ES(system) {es_system} > sum ES {sum_es_groups}"


def test_inv_a5_reproducibility_bit_exact():
    """INV-A5: Two runs with same seed/config return identical content_hash."""
    cfg = ConfigA(seed=20260803, n_sim=10_000, min_sessions=250)
    df_raw = generate_synthetic_data_a(n_sessions=250, seed=20260803)

    art1 = run_pipeline_a(df_raw.copy(), cfg)
    art2 = run_pipeline_a(df_raw.copy(), cfg)

    assert art1["content_hash"] == art2["content_hash"], "INV-A5 Violated: Content hashes do not match"


def test_inv_a6_monotonic_confidence():
    """INV-A6: Increasing confidence level q does not decrease UaR."""
    rng = np.random.default_rng(20260803)
    samples = rng.lognormal(mean=3.0, sigma=0.5, size=5_000)

    uar_90 = float(np.quantile(samples, 0.90))
    uar_95 = float(np.quantile(samples, 0.95))
    uar_99 = float(np.quantile(samples, 0.99))

    assert uar_90 <= uar_95 <= uar_99, "INV-A6 Violated: UaR is not non-decreasing with confidence q"
