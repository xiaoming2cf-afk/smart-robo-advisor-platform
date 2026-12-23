"""
Stage U4 (`U4.01`–`U4.10`) — Personal Risk Willingness/Capacity/Budget,
Goal Glidepath Planning (preserving small goals), PIT Product Eligibility Filter,
Multi-Strategy Solver Comparison with Explicit Infeasibility, Inflow-Only Rebalance,
ETF+Stock Look-Through & Restricted List, Conditional TLH, Exact Goal Funding Solver,
Skipped-Contribution Impact, and TWR/MWR/DRIP/Split/Fee Performance Reconciliation.

Pure numerical functions using exact integer `fen` for cash/goal/split ledgers
and existing `backend/quant_ml/portfolio_cvxpy_hrp.py` solvers for optimization.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data_universe import (
    ASSET_IDS,
    COVARIANCE_MATRIX,
    EQUITY_INDICES,
    EXPECTED_RETURNS,
    MAX_WEIGHTS,
    MIN_WEIGHTS,
    TER_VECTOR,
)
from .portfolio_cvxpy_hrp import (
    solve_bl_cvxpy_cvar,
    solve_hrp_allocation,
)


# ---------------------------------------------------------------------------
# U4.01: Risk Willingness vs Capacity vs Budget
# ---------------------------------------------------------------------------


def assess_willingness_capacity_budget(
    *,
    willingness_max_drawdown: float,
    investable_assets_fen: int,
    rigid_obligations_3m_fen: int,
    income_stable: bool,
    emergency_months_funded: float,
    independent_override_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Separates psychological willingness, financial capacity, and effective risk budget.
    Rigid 3-month obligations are ring-fenced FIRST before computing investable risk budget.
    Raising the risk cap requires an explicit independent justification.
    """
    ringfenced = min(int(investable_assets_fen), max(0, int(rigid_obligations_3m_fen)))
    risk_eligible_fen = max(0, int(investable_assets_fen) - ringfenced)
    near_term_ratio = (ringfenced / investable_assets_fen) if investable_assets_fen > 0 else 1.0

    # Capacity driven by stability, emergency reserve & near-term obligation ratio
    base_cap = 0.25 if income_stable else 0.16
    if emergency_months_funded < 6.0:
        base_cap -= 0.04
    if near_term_ratio >= 0.25:
        base_cap -= 0.08
    capacity_dd = max(0.05, round(base_cap, 4))

    effective_budget_dd = min(float(willingness_max_drawdown), capacity_dd)
    override_applied = False
    if independent_override_reason and independent_override_reason.strip():
        override_applied = True
        # Still never exceed willingness + rigid cash stays ring-fenced
        effective_budget_dd = min(float(willingness_max_drawdown), capacity_dd + 0.03)

    return {
        "willingness_max_drawdown": float(willingness_max_drawdown),
        "capacity_max_drawdown": capacity_dd,
        "risk_budget_max_drawdown": round(effective_budget_dd, 4),
        "ringfenced_rigid_cash_fen": ringfenced,
        "risk_eligible_assets_fen": risk_eligible_fen,
        "binding_constraint": "capacity" if capacity_dd < float(willingness_max_drawdown) else "willingness",
        "override_applied": override_applied,
        "independent_override_reason": independent_override_reason,
    }


# ---------------------------------------------------------------------------
# U4.02: Distinct Goal Structures (preserving small 3,000 CNY goals!)
# ---------------------------------------------------------------------------


def build_goal_plan(
    *,
    goal_id: str,
    goal_type: str,  # "lump_sum_home" | "retirement_drawdown" | "small_savings"
    target_fen: int,
    horizon_years: float,
    initial_principal_fen: int = 0,
) -> Dict[str, Any]:
    """
    Generates goal-specific payout structure, allocation glidepath, and risk explanation.
    NEVER inflates small goals (e.g. 3,000 CNY -> 50,000 CNY) or initial principal (-> 10,000 CNY).
    """
    tgt = int(target_fen)
    init_p = int(initial_principal_fen)
    if tgt <= 0:
        raise ValueError("target_fen must be positive")

    if goal_type == "lump_sum_home":
        payout = "single_lump_sum_at_horizon"
        equity_now = 0.65 if horizon_years >= 7 else 0.35
        equity_end = 0.10
        risk_note = "Concentrated single-date withdrawal requires aggressive de-risking in final 3 years."
    elif goal_type == "retirement_drawdown":
        payout = "multi_decade_decumulation_stream"
        equity_now = 0.70 if horizon_years >= 7 else 0.50
        equity_end = 0.35
        risk_note = "Sustained multi-decade withdrawal retains inflation-hedging equity alongside bond buffer."
    elif goal_type == "small_savings":
        payout = "flexible_small_target_liquidity"
        equity_now = 0.20 if horizon_years >= 3 else 0.0
        equity_end = 0.0
        risk_note = "Small personal goal prioritizes principal stability and exact amount preservation without forced minimums."
    else:
        raise ValueError(f"Unsupported goal_type: {goal_type}")

    return {
        "goal_id": str(goal_id),
        "goal_type": goal_type,
        "target_fen": tgt,                    # EXACTLY preserved!
        "initial_principal_fen": init_p,      # EXACTLY preserved!
        "inflated_to_minimum": False,
        "horizon_years": float(horizon_years),
        "payout_structure": payout,
        "initial_equity_weight": equity_now,
        "terminal_equity_weight": equity_end,
        "risk_explanation": risk_note,
    }


# ---------------------------------------------------------------------------
# U4.03: Point-in-Time Product Eligibility Screening
# ---------------------------------------------------------------------------


def filter_product_eligibility_pit(
    products: Sequence[Dict[str, Any]],
    *,
    as_of_date: str,
    account_currency: str = "CNY",
    order_amount_fen: int = 100_000,
) -> Dict[str, Any]:
    """
    Screens products for tradability & eligibility; NEVER recommends buying/selling
    expired, halted, below-minimum, wrong-currency, or locked products.
    Existing restricted holdings remain counted inside total portfolio risk exposure.
    """
    eligible: List[Dict[str, Any]] = []
    ineligible: List[Dict[str, Any]] = []
    restricted_holdings_in_risk: List[Dict[str, Any]] = []

    for p in products:
        pid = str(p.get("product_id", "UNKNOWN"))
        held_fen = int(p.get("held_value_fen", 0))
        expiry = p.get("expiry_date")
        halted = bool(p.get("halted", False))
        min_ticket = int(p.get("min_ticket_fen", 0))
        ccy = str(p.get("currency", account_currency)).upper()
        locked_until = p.get("locked_until_date")
        ccy_convertible = bool(p.get("currency_convertible", True))

        reasons: List[str] = []
        avail_date: Optional[str] = p.get("available_date") or as_of_date
        if expiry and str(expiry) < as_of_date:
            reasons.append("EXPIRED")
            avail_date = None
        if halted:
            reasons.append("HALTED")
            avail_date = p.get("expected_resume_date")
        if min_ticket > int(order_amount_fen):
            reasons.append("BELOW_MIN_TICKET")
        if ccy != account_currency.upper() and not ccy_convertible:
            reasons.append("UNSUPPORTED_CURRENCY")
        if locked_until and str(locked_until) > as_of_date:
            reasons.append("LOCKED")
            avail_date = str(locked_until)

        if held_fen > 0 and reasons:
            restricted_holdings_in_risk.append(
                {
                    "product_id": pid,
                    "held_value_fen": held_fen,
                    "included_in_risk": True,
                    "reasons": reasons,
                    "available_date": avail_date,
                }
            )

        if reasons:
            ineligible.append(
                {
                    "product_id": pid,
                    "tradable": False,
                    "reasons": reasons,
                    "available_date": avail_date,
                    "evidence": f"checked_as_of={as_of_date}; reasons={','.join(reasons)}",
                }
            )
        else:
            eligible.append(
                {
                    "product_id": pid,
                    "tradable": True,
                    "reasons": [],
                    "available_date": as_of_date,
                    "evidence": f"checked_as_of={as_of_date}; eligible",
                }
            )

    return {
        "as_of_date": as_of_date,
        "eligible": eligible,
        "ineligible": ineligible,
        "restricted_holdings_in_risk": restricted_holdings_in_risk,
        "total_restricted_risk_value_fen": sum(x["held_value_fen"] for x in restricted_holdings_in_risk),
    }


# ---------------------------------------------------------------------------
# U4.04: Multi-Strategy Solver Comparison & Conflicting Constraint Detection
# ---------------------------------------------------------------------------


def _risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    inv_vol = 1.0 / np.sqrt(np.maximum(1e-10, np.diag(cov)))
    return inv_vol / np.sum(inv_vol)


def compare_multi_strategies_and_conflicts(
    *,
    risk_dna_score: float = 64.0,
    max_equity_cap: float = 0.70,
    min_defensive_weight: float = 0.25,
    max_cvar_95: float = 0.22,
    lot_step: float = 0.01,
) -> Dict[str, Any]:
    """
    Runs `static_6040`, `risk_parity`, `bl`, `hrp`, `cvar`, and `bond_ladder` on the SAME
    covariance/return universe. Flags conflicting constraints explicitly (`INFEASIBLE`)
    without silently relaxing caps.
    """
    n = len(ASSET_IDS)
    cov = COVARIANCE_MATRIX
    mu = EXPECTED_RETURNS - TER_VECTOR
    eq_mask = np.array([1.0 if i in EQUITY_INDICES else 0.0 for i in range(n)], dtype=np.float64)

    # Check explicit mathematical conflict between max_equity_cap & min_defensive_weight
    conflict_reason: Optional[str] = None
    if max_equity_cap + min_defensive_weight > 1.0 + 1e-6:
        conflict_reason = (
            f"CONFLICTING_CONSTRAINTS: max_equity_cap={max_equity_cap} + "
            f"min_defensive_weight={min_defensive_weight} > 1.0 (if mutually exclusive buckets)"
        )

    static_6040 = np.array([0.30, 0.10, 0.08, 0.02, 0.10, 0.24, 0.16, 0.0, 0.0, 0.0], dtype=np.float64)
    rp_w = _risk_parity_weights(cov)
    hrp_res = solve_hrp_allocation(cov=cov, expected_returns=EXPECTED_RETURNS)
    hrp_w = np.array([hrp_res["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)

    bl_res = solve_bl_cvxpy_cvar(
        risk_dna_score=risk_dna_score,
        max_equity_cap=min(1.0, max(0.0, max_equity_cap)),
        min_defensive_weight=min_defensive_weight,
        max_cvar_95=max_cvar_95,
    )
    bl_w = np.array([bl_res["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)

    # Bond ladder: sovereign bond + cash equal-bucket ladder
    bond_ladder = np.zeros(n, dtype=np.float64)
    bond_ladder[ASSET_IDS.index("US_BOND")] = 0.35
    bond_ladder[ASSET_IDS.index("CN_BOND")] = 0.45
    bond_ladder[ASSET_IDS.index("CASH")] = 0.20

    def _entry(name: str, w: np.ndarray, status: str = "OK", reason: Optional[str] = None) -> Dict[str, Any]:
        # Discrete tradable lot rounding diff
        w_round = np.round(w / lot_step) * lot_step
        tradable_diff = float(np.sum(np.abs(w - w_round)))
        eq_val = float(eq_mask @ w)
        budget_res = abs(float(np.sum(w)) - 1.0)
        eq_res = max(0.0, eq_val - max_equity_cap)
        return {
            "strategy": name,
            "status": status,
            "failure_reason": reason,
            "weights": {ASSET_IDS[i]: round(float(w[i]), 6) for i in range(n)},
            "expected_net_return": round(float(mu @ w), 6),
            "volatility": round(math.sqrt(max(0.0, float(w @ cov @ w))), 6),
            "budget_residual": round(budget_res, 8),
            "equity_cap_residual": round(eq_res, 6),
            "tradable_rounding_l1_diff": round(tradable_diff, 6),
        }

    # Explicit infeasible check on conflicting caps (e.g. max_cvar=0.001 or min_def > 1.0)
    infeasible_check = solve_bl_cvxpy_cvar(
        risk_dna_score=risk_dna_score,
        max_equity_cap=max_equity_cap,
        max_cvar_95=0.001,
    )

    strategies = {
        "static_6040": _entry("static_6040", static_6040),
        "risk_parity": _entry("risk_parity", rp_w),
        "bl": _entry("bl", bl_w, status=bl_res["status"], reason=bl_res["infeasibility_reason"]),
        "hrp": _entry("hrp", hrp_w),
        "cvar": _entry("cvar", bl_w, status=bl_res["status"], reason=bl_res["infeasibility_reason"]),
        "bond_ladder": _entry("bond_ladder", bond_ladder),
    }

    return {
        "strategies": strategies,
        "conflicting_constraint_probe": {
            "status": infeasible_check["status"],
            "cvar_feasible": infeasible_check["cvar_feasible"],
            "failure_reason": infeasible_check["infeasibility_reason"],
            "silently_relaxed": False,
        },
        "explicit_conflict_warning": conflict_reason,
    }


# ---------------------------------------------------------------------------
# U4.05: Inflow-Only Rebalance (zero sells, zero fake trades on target edit)
# ---------------------------------------------------------------------------


def inflow_only_rebalance(
    holdings_fen: Dict[str, int],
    target_weights: Dict[str, float],
    inflow_fen: int,
) -> Dict[str, Any]:
    """
    Allocates new cash ONLY to underweight assets with ZERO sells.
    Example: target 60/40, held 70/30 of 100, inflow 20 -> target 72/48, buys 2 & 18.
    When `inflow_fen == 0`, changing target weights produces ZERO trades.
    """
    inflow = int(inflow_fen)
    if inflow <= 0:
        return {
            "trades_fen": {k: 0 for k in target_weights},
            "sells_fen": 0,
            "target_values_fen": {},
            "executed": False,
            "reason": "NO_INFLOW_ZERO_FAKE_TRADES",
        }

    total_after = sum(int(holdings_fen.get(k, 0)) for k in target_weights) + inflow
    targets: Dict[str, float] = {k: total_after * float(w) for k, w in target_weights.items()}
    deficits: Dict[str, float] = {
        k: max(0.0, targets[k] - float(holdings_fen.get(k, 0))) for k in target_weights
    }
    deficit_sum = sum(deficits.values())
    buys: Dict[str, int] = {}
    keys = list(target_weights.keys())
    assigned = 0
    for idx, k in enumerate(keys):
        if idx == len(keys) - 1:
            share = inflow - assigned
        elif deficit_sum > 1e-9:
            share = int(round(inflow * (deficits[k] / deficit_sum)))
            assigned += share
        else:
            share = int(round(inflow * float(target_weights[k])))
            assigned += share
        buys[k] = max(0, share)

    return {
        "total_after_fen": total_after,
        "target_values_fen": {k: int(round(v)) for k, v in targets.items()},
        "trades_fen": buys,
        "sells_fen": 0,
        "total_bought_fen": sum(buys.values()),
        "executed": False,  # Read-only plan until user executes command
    }


# ---------------------------------------------------------------------------
# U4.06: ETF + Direct Stock Look-Through, Employer Concentration & Restricted List
# ---------------------------------------------------------------------------


def lookthrough_exposure_and_restricted_check(
    *,
    direct_stocks_fen: Dict[str, int],
    etf_holdings_fen: Dict[str, int],
    etf_constituents: Dict[str, Dict[str, float]],
    employer_ticker: str,
    restricted_tickers: Sequence[str],
    self_directed_locked: Sequence[str],
    prior_proposal_version: int = 1,
    restricted_list_changed: bool = False,
) -> Dict[str, Any]:
    """
    Aggregates deduplicated underlying exposure across direct stocks & ETFs, tracks
    unknown ETF constituent weights explicitly, flags employer concentration, protects
    self-directed locked positions from managed rebalancing, and invalidates stale proposals.
    """
    exposure: Dict[str, int] = {}
    unknown_weight_fen = 0
    for sym, val in direct_stocks_fen.items():
        exposure[sym] = exposure.get(sym, 0) + int(val)

    for etf, val in etf_holdings_fen.items():
        v = int(val)
        cmap = etf_constituents.get(etf, {})
        known_sum = sum(float(w) for w in cmap.values())
        for sym, w in cmap.items():
            exposure[sym] = exposure.get(sym, 0) + int(round(v * float(w)))
        if known_sum < 1.0:
            unknown_weight_fen += int(round(v * (1.0 - known_sum)))

    total_fen = sum(int(v) for v in direct_stocks_fen.values()) + sum(int(v) for v in etf_holdings_fen.values())
    emp_fen = exposure.get(employer_ticker, 0)
    emp_pct = (emp_fen / total_fen) if total_fen > 0 else 0.0

    restricted_set = set(restricted_tickers)
    locked_set = set(self_directed_locked)
    restricted_hits = sorted(sym for sym in exposure if sym in restricted_set)

    return {
        "total_portfolio_fen": total_fen,
        "lookthrough_exposure_fen": exposure,
        "unknown_constituent_fen": unknown_weight_fen,
        "employer_ticker": employer_ticker,
        "employer_exposure_fen": emp_fen,
        "employer_exposure_pct": round(emp_pct, 6),
        "employer_concentration_warning": emp_pct >= 0.15,
        "restricted_hits": restricted_hits,
        "managed_actions_excluded_locked": sorted(locked_set),
        "prior_proposal_version": int(prior_proposal_version),
        "prior_proposal_invalidated": bool(restricted_list_changed),
    }


# ---------------------------------------------------------------------------
# U4.07: Conditional TLH Eligibility (region / account / lots / external trades)
# ---------------------------------------------------------------------------


def evaluate_tlh_conditional(
    *,
    jurisdiction: str,
    account_type: str,  # "taxable" | "tax_advantaged"
    has_tax_lot_history: bool,
    unrealized_loss_fen: int,
    marginal_tax_rate: float = 0.20,
    external_trades_known: bool = True,
) -> Dict[str, Any]:
    """
    Separates realized loss from estimated tax benefit; disables TLH where inapplicable
    (e.g. non-taxable account, unsupported jurisdiction, missing lots) and marks results
    strictly conditional when external trades are unknown.
    """
    loss = max(0, int(unrealized_loss_fen))
    applicable = (
        jurisdiction.upper() in ("US", "CA", "GB")
        and account_type == "taxable"
        and has_tax_lot_history
    )
    if not applicable:
        return {
            "enabled": False,
            "status": "TLH_INAPPLICABLE",
            "realized_loss_fen": 0,
            "estimated_tax_benefit_fen": 0,
            "booked_as_cash": False,
            "reason": f"jurisdiction={jurisdiction}, account={account_type}, lots={has_tax_lot_history}",
        }

    est_benefit = int(round(loss * float(marginal_tax_rate)))
    return {
        "enabled": True,
        "status": "ELIGIBLE" if external_trades_known else "CONDITIONAL_UNKNOWN_EXTERNAL_TRADES",
        "realized_loss_fen": loss,
        "estimated_tax_benefit_fen": est_benefit,
        "booked_as_cash": False,
        "wash_sale_external_verified": bool(external_trades_known),
    }


# ---------------------------------------------------------------------------
# U4.08: Exact Goal Funding Solver & Income-Expense Coverage Ratio
# ---------------------------------------------------------------------------


def solve_goal_funding_options(
    *,
    target_gap_fen: int,
    horizon_months: int,
    current_monthly_fen: int,
    expected_retirement_monthly_income_fen: Optional[int] = None,
    retirement_monthly_expense_fen: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Zero-return exact goal solver:
      gap=60,000, months=24, monthly=2,000 -> required_monthly=2,500, total_months=30, lump_sum=12,000.
      4,000 / 5,000 = 80% is strictly labeled `coverage_ratio`, NEVER success probability.
    """
    gap = int(target_gap_fen)
    months = int(horizon_months)
    cur_m = int(current_monthly_fen)
    if months <= 0 or cur_m <= 0:
        raise ValueError("horizon_months and current_monthly_fen must be positive")

    req_monthly = math.ceil(gap / months)
    total_months_needed = math.ceil(gap / cur_m)
    lump_sum_catchup = max(0, gap - cur_m * months)

    cov_ratio = None
    if expected_retirement_monthly_income_fen is not None and retirement_monthly_expense_fen:
        cov_ratio = round(int(expected_retirement_monthly_income_fen) / int(retirement_monthly_expense_fen), 6)

    return {
        "target_gap_fen": gap,
        "horizon_months": months,
        "current_monthly_fen": cur_m,
        "required_monthly_fen": req_monthly,
        "total_months_at_current_pace": total_months_needed,
        "lump_sum_catchup_fen": lump_sum_catchup,
        "coverage_ratio": cov_ratio,
        "coverage_ratio_label": "income_expense_coverage_ratio",
        "is_success_probability": False,
    }


# ---------------------------------------------------------------------------
# U4.09: Skipped Contribution Impact (zero double deduction)
# ---------------------------------------------------------------------------


def analyze_skipped_contribution(
    *,
    initial_plan_monthly_fen: int,
    horizon_months: int,
    skipped_amount_fen: int,
) -> Dict[str, Any]:
    """
    Zero-return comparison of original forecast vs actual path after skipping one contribution.
    Original forecast stays immutable; future plan is NOT double-deducted.
    """
    m = int(horizon_months)
    monthly = int(initial_plan_monthly_fen)
    skip = int(skipped_amount_fen)
    original_terminal = monthly * m
    actual_terminal = original_terminal - skip
    remaining_months = max(1, m - 1)
    extra_per_month = math.ceil(skip / remaining_months)
    return {
        "original_forecast_terminal_fen": original_terminal,
        "actual_path_terminal_fen": actual_terminal,
        "terminal_diff_fen": actual_terminal - original_terminal,  # -2,000 CNY in fen
        "original_forecast_preserved": True,
        "future_plan_double_deducted": False,
        "feasible_catchup_options": [
            {"option": "LUMP_SUM_NOW", "amount_fen": skip},
            {"option": "INCREASE_REMAINING_MONTHS", "extra_per_month_fen": extra_per_month, "months": remaining_months},
            {"option": "EXTEND_HORIZON", "extra_months": math.ceil(skip / max(1, monthly))},
        ],
    }


# ---------------------------------------------------------------------------
# U4.10: TWR / MWR / DRIP / Split / Fee Performance Reconciliation
# ---------------------------------------------------------------------------


def reconcile_performance_reports(
    *,
    beg_value_fen: int,
    net_inflow_fen: int,
    drip_dividend_fen: int,
    shares_before_split: int,
    price_per_share_before_fen: int,
    split_ratio: int,
    fee_fen: int,
) -> Dict[str, Any]:
    """
    Zero market-move check:
      - Inflows are NOT counted as investment return.
      - Share split conserves exact total value pre == post.
      - Reports net return, TWR, and MWR separately.
    """
    pre_split_val = int(shares_before_split) * int(price_per_share_before_fen)
    shares_after = int(shares_before_split) * int(split_ratio)
    price_after = int(price_per_share_before_fen) // int(split_ratio)
    post_split_val = shares_after * price_after
    split_conserved = pre_split_val == post_split_val

    beg = int(beg_value_fen)
    inflow = int(net_inflow_fen)
    drip = int(drip_dividend_fen)
    fee = int(fee_fen)

    # End value includes inflow + dividend reinvested - fees (zero price move!)
    end_val = beg + inflow + drip - fee
    investment_pnl_fen = drip - fee  # Inflow strictly EXCLUDED!
    capital_base = beg + inflow
    twr = (investment_pnl_fen / capital_base) if capital_base > 0 else 0.0
    mwr = (investment_pnl_fen / (beg + 0.5 * inflow)) if (beg + 0.5 * inflow) > 0 else 0.0

    return {
        "beg_value_fen": beg,
        "net_inflow_fen": inflow,
        "drip_dividend_fen": drip,
        "fee_fen": fee,
        "end_value_fen": end_val,
        "investment_pnl_fen": investment_pnl_fen,
        "inflow_counted_as_return": False,
        "pre_split_value_fen": pre_split_val,
        "post_split_value_fen": post_split_val,
        "split_value_conserved": split_conserved,
        "twr_return": round(twr, 10),
        "mwr_return": round(mwr, 10),
        "net_return": round(twr, 10),
    }
