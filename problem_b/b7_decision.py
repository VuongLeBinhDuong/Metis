from dataclasses import dataclass
from typing import Dict, List, Tuple
import time


# Bitmask definitions for 5 Tiers
REASON_ACCEPT = 0
REASON_TIER_1_ORDER_CAP = 1 << 0      # 1
REASON_TIER_2_ROLLING_CAP = 1 << 1    # 2
REASON_TIER_3_SUBACCT_DAILY = 1 << 2  # 4
REASON_TIER_4_FRAME_BUDGET = 1 << 3   # 8
REASON_TIER_5_SYMBOL_DTL = 1 << 4     # 16


@dataclass
class Order:
    order_id: str
    account: str
    symbol: str
    loan_value: float
    ts: int  # timestamp in seconds from market open
    frame_idx: int


@dataclass
class DecisionResult:
    accepted: bool
    effective_cap: float
    reason_bitmask: int
    reasons_list: List[str]


class RealTimeDecisionEngine:
    """
    Step B7 (Fast Loop - In-Memory Real-Time Decision Engine).
    Evaluates incoming order against 5 simultaneous control tiers in under 1 millisecond.
    NO network I/O, NO machine learning model calls.
    Returns ALL violated tiers via bitmask logging.
    """
    def __init__(self, lookup_table: dict):
        self.lookup_table = lookup_table
        
        # State counters (In-Memory)
        self.rolling_15m_orders: Dict[Tuple[str, int], float] = {}  # (account, frame) -> sum_val
        self.daily_account_usage: Dict[str, float] = {}              # account -> sum_val
        self.frame_budget_usage: Dict[int, float] = {}               # frame_idx -> sum_val
        self.symbol_daily_exposure: Dict[str, float] = {}            # symbol -> sum_val

        # Static / Configured limits
        self.single_order_max = 5_000.0  # 5 billion VND
        self.rolling_15m_max = 10_000.0  # 10 billion VND
        self.daily_account_max = 30_000.0 # 30 billion VND

    def reset_daily_state(self):
        self.rolling_15m_orders.clear()
        self.daily_account_usage.clear()
        self.frame_budget_usage.clear()
        self.symbol_daily_exposure.clear()

    def evaluate_order(self, order: Order, multiplier_m: float = 1.0) -> DecisionResult:
        bitmask = 0
        reasons = []

        val = order.loan_value
        acc = order.account
        sym = order.symbol
        frame = order.frame_idx

        # 1. Tier 1: Single Order Cap
        if val > self.single_order_max:
            bitmask |= REASON_TIER_1_ORDER_CAP
            reasons.append("TIER_1_SINGLE_ORDER_CAP")

        # 2. Tier 2: Rolling 15-min Subaccount Cap
        current_rolling = self.rolling_15m_orders.get((acc, frame), 0.0)
        if current_rolling + val > self.rolling_15m_max:
            bitmask |= REASON_TIER_2_ROLLING_CAP
            reasons.append("TIER_2_ROLLING_15M_CAP")

        # 3. Tier 3: Subaccount Daily Cap
        current_daily_acc = self.daily_account_usage.get(acc, 0.0)
        if current_daily_acc + val > self.daily_account_max:
            bitmask |= REASON_TIER_3_SUBACCT_DAILY
            reasons.append("TIER_3_SUBACCT_DAILY_CAP")

        # 4. Tier 4: Intraday 15-min Frame Total Budget Cap (with PI multiplier m)
        base_frame_cap = 50_000.0
        if "frame_tier_caps" in self.lookup_table:
            caps = self.lookup_table["frame_tier_caps"]
            if 0 <= frame < len(caps):
                base_frame_cap = caps[frame][1]  # TIER 1 liquidity default

        effective_frame_cap = base_frame_cap * multiplier_m
        current_frame_used = self.frame_budget_usage.get(frame, 0.0)

        if current_frame_used + val > effective_frame_cap:
            bitmask |= REASON_TIER_4_FRAME_BUDGET
            reasons.append("TIER_4_FRAME_BUDGET_CAP")

        # 5. Tier 5: Symbol Daily Exposure Cap (DTL)
        sym_cap = self.lookup_table.get("symbol_caps", {}).get(sym, 20_000.0)
        current_sym_exp = self.symbol_daily_exposure.get(sym, 0.0)

        if current_sym_exp + val > sym_cap:
            bitmask |= REASON_TIER_5_SYMBOL_DTL
            reasons.append("TIER_5_SYMBOL_DTL_CAP")

        accepted = (bitmask == 0)

        # If ACCEPTED, update state counters
        if accepted:
            self.rolling_15m_orders[(acc, frame)] = current_rolling + val
            self.daily_account_usage[acc] = current_daily_acc + val
            self.frame_budget_usage[frame] = current_frame_used + val
            self.symbol_daily_exposure[sym] = current_sym_exp + val

        effective_cap = min(self.single_order_max, self.rolling_15m_max - current_rolling, sym_cap - current_sym_exp)
        return DecisionResult(
            accepted=accepted,
            effective_cap=max(effective_cap, 0.0),
            reason_bitmask=bitmask,
            reasons_list=reasons if reasons else ["ACCEPT"]
        )
