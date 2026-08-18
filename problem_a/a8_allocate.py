import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


def compute_euler_es_allocation(
    S_sim: np.ndarray,
    groups: list[str],
    es_total: float,
    safety_factor: float = 1.0
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Step A8: Euler Allocation based on Expected Shortfall.
    """
    S_total = np.sum(S_sim, axis=1)
    thr = float(np.quantile(S_total, 0.95))
    mask = S_total >= thr

    if np.sum(mask) == 0:
        mask = np.ones(len(S_total), dtype=bool)

    tail_sum = np.sum(S_total[mask])
    G = len(groups)

    contribs = {}
    allocations = {}

    for i, g in enumerate(groups):
        g_tail_sum = np.sum(S_sim[mask, i])
        c_g = float(g_tail_sum / tail_sum) if tail_sum > 0 else 1.0 / G
        contribs[g] = c_g
        allocations[g] = float(c_g * es_total * safety_factor)

    total_contrib = sum(contribs.values())
    if abs(total_contrib - 1.0) > 1e-6:
        for g in contribs:
            contribs[g] /= total_contrib

    return contribs, allocations


def optimize_cvar_lp_allocation(
    current_limits: Dict[str, float],
    es_contributions: Dict[str, float],
    es_total: float,
    legal_caps: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    """
    Step A8 Upgrade Option: CVaR Linear Programming Allocation with business constraints.
    """
    try:
        import cvxpy as cp
    except ImportError:
        allocs = {}
        for g, cur in current_limits.items():
            base_alloc = es_contributions[g] * es_total
            cap = legal_caps.get(g, cur * 1.5) if legal_caps else cur * 1.5
            allocs[g] = float(np.clip(base_alloc, cur * 0.8, min(cur * 1.2, cap)))
        return allocs

    groups = sorted(list(current_limits.keys()))
    n = len(groups)
    alloc = cp.Variable(n)

    constraints = []
    for i, g in enumerate(groups):
        cur = current_limits[g]
        cap = legal_caps.get(g, cur * 1.5) if legal_caps else cur * 1.5
        constraints.append(alloc[i] <= 1.2 * cur)
        constraints.append(alloc[i] >= 0.8 * cur)
        constraints.append(alloc[i] <= cap)

    target_alloc = np.array([es_contributions[g] * es_total for g in groups])
    objective = cp.Minimize(cp.sum_squares(alloc - target_alloc))

    prob = cp.Problem(objective, constraints)
    prob.solve()

    if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        return {g: float(alloc.value[i]) for i, g in enumerate(groups)}
    else:
        return {g: float(np.clip(es_contributions[g] * es_total, current_limits[g] * 0.8, current_limits[g] * 1.2)) for g in groups}
