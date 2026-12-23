"""
Aurelia Wealth · 曜金智投 — Stage U6 Commercial & Advanced Wealth Extensions (`U6.01`–`U6.10`).

Strict Design Invariants:
  1. All money in integer `_fen` (`1元 = 100分`), all rates/returns in `decimal.Decimal`.
  2. Revenue-conflict invariance: swapping backend kickbacks while holding client-borne cost fixed
     NEVER changes product ranking or recommendation; raising client-borne fee DOES re-rank.
  3. Negative fee savings MUST be reported honestly (never clamped to 0), and settlement-before-due
     feasibility always outranks a late-settling lower-fee alternative for hard bills.
  4. Visible cash, withdrawable cash, borrowed SBLOC debt, loaned shares, unknown-basis transfers,
     employer batch items, and exit paths are tracked distinctly with zero double-counting or fabrication.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _round_fen(d: Decimal) -> int:
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


# ============================================================================
# U6.01 — Service Tiers, Break-Even Balance, Household Dedup & Mid-Term Switch
# ============================================================================


def compare_service_fee_models(
    *,
    balance_fen: int,
    monthly_flat_fen: int = 400,  # 4 CNY/month = 48 CNY/year
    annual_ad_valorem_pct: Decimal | str | float = "0.25",
    household_member_count: int = 1,
    dedup_by_household: bool = True,
    underlying_ter_pct: Decimal | str | float = "0.15",
    midterm_switch_day: Optional[int] = None,
    billing_cycle_days: int = 30,
) -> Dict[str, Any]:
    """
    Implements U6.01:
      With test rate 4 CNY/m (48 CNY/yr) vs 0.25%/yr:
        - balance = 1,000 CNY  -> flat effective rate = 4.80% vs 2.50 CNY ad valorem
        - balance = 19,200 CNY -> flat 48 CNY == 0.25% × 19,200 = 48 CNY (exact break-even!)
    """
    bal = Decimal(balance_fen)
    flat_yr_per_unit = int(monthly_flat_fen) * 12
    charged_units = 1 if dedup_by_household else max(1, int(household_member_count))
    flat_yr_total = flat_yr_per_unit * charged_units
    pct_rate = Decimal(str(annual_ad_valorem_pct)) / Decimal("100")
    ad_val_yr = _round_fen(bal * pct_rate)
    ter_yr = _round_fen(bal * (Decimal(str(underlying_ter_pct)) / Decimal("100")))
    effective_flat_pct = float(((Decimal(flat_yr_total) / bal) * Decimal("100")).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)) if bal > 0 else None
    breakeven_fen = _round_fen(Decimal(flat_yr_total) / pct_rate) if pct_rate > 0 else None

    prorated_old_fen = None
    prorated_new_fen = None
    if midterm_switch_day is not None:
        used_days = max(0, min(billing_cycle_days, int(midterm_switch_day)))
        rem_days = billing_cycle_days - used_days
        prorated_old_fen = _round_fen(Decimal(int(monthly_flat_fen) * charged_units) * Decimal(used_days) / Decimal(billing_cycle_days))
        prorated_new_fen = _round_fen(bal * (pct_rate / Decimal("12")) * Decimal(rem_days) / Decimal(billing_cycle_days))

    return {
        "balance_fen": int(balance_fen),
        "annual_flat_fee_fen": flat_yr_total,
        "annual_ad_valorem_fee_fen": ad_val_yr,
        "effective_flat_pct": effective_flat_pct,
        "breakeven_balance_fen": breakeven_fen,
        "underlying_fund_ter_fen": ter_yr,
        "dedup_by_household": dedup_by_household,
        "charged_units": charged_units,
        "cheaper_model": "equivalent" if flat_yr_total == ad_val_yr else ("flat" if flat_yr_total < ad_val_yr else "ad_valorem"),
        "midterm_prorated_old_fen": prorated_old_fen,
        "midterm_prorated_new_fen": prorated_new_fen,
        "unsubscribe_available": True,
    }


# ============================================================================
# U6.02 — Commercial Conflict & Kickback Invariance Audit
# ============================================================================


def rank_products_fiduciary(products: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ranks products strictly by net client outcome (`expected_gross_return_bps - client_fee_bps`).
    Backend distributor kickback (`backend_rebate_bps`) is NEVER allowed into the ranking function,
    and is reported separately for conflict transparency.
    """
    scored = []
    for p in products:
        gross_bps = Decimal(str(p["expected_gross_return_bps"]))
        client_fee_bps = Decimal(str(p["client_fee_bps"]))
        net_bps = gross_bps - client_fee_bps
        scored.append({
            "product_id": str(p["product_id"]),
            "client_net_return_bps": float(net_bps),
            "client_fee_bps": float(client_fee_bps),
            "platform_backend_rebate_bps_disclosed_only": float(p.get("backend_rebate_bps", 0)),
        })
    ranked = sorted(scored, key=lambda x: (-x["client_net_return_bps"], x["client_fee_bps"], x["product_id"]))
    return {
        "ranking": ranked,
        "top_recommendation": ranked[0]["product_id"] if ranked else None,
        "total_disclosed_rebate_bps_top": ranked[0]["platform_backend_rebate_bps_disclosed_only"] if ranked else 0.0,
        "conflict_check": "PASS_RANKING_INDEPENDENT_OF_BACKEND_REBATE",
    }


# ============================================================================
# U6.03 — Negative Fee Savings Honesty, Tiered Redemption Fee & Settlement Priority
# ============================================================================


def evaluate_product_switch_and_bill_feasibility(
    *,
    current_fee_bps: Decimal | str | float,
    candidate_fee_bps: Decimal | str | float,
    amount_fen: int,
    holding_days: int,
    tier_schedule: Sequence[Tuple[int, Decimal | str | float]],  # [(max_days_inclusive, fee_bps), ...]
    days_until_due: int,
    settlement_days: int,
    nav_net_of_ter: bool = True,
) -> Dict[str, Any]:
    """
    Implements U6.03:
      - Negative annual fee savings reported honestly (never clamped to 0!).
      - Exact holding-day tier fee (adjacent day boundaries matter!).
      - Late-settling low-fee option is NEVER ranked ahead of a bill-feasible option.
    """
    fee_diff_bps = Decimal(str(current_fee_bps)) - Decimal(str(candidate_fee_bps))  # negative if candidate MORE expensive!
    annual_saving_fen = _round_fen(Decimal(amount_fen) * fee_diff_bps / Decimal("10000"))

    redemption_fee_bps = Decimal("0")
    for max_d, bps in sorted(tier_schedule, key=lambda x: x[0]):
        if holding_days <= max_d:
            redemption_fee_bps = Decimal(str(bps))
            break
    redemption_fee_fen = _round_fen(Decimal(amount_fen) * redemption_fee_bps / Decimal("10000"))
    settles_before_due = int(settlement_days) <= int(days_until_due)

    return {
        "fee_saving_bps": float(fee_diff_bps),
        "annual_fee_saving_fen": annual_saving_fen,  # Negative preserved honestly!
        "is_more_expensive_switch": annual_saving_fen < 0,
        "holding_days": int(holding_days),
        "redemption_fee_bps": float(redemption_fee_bps),
        "redemption_fee_fen": redemption_fee_fen,
        "nav_already_net_of_ter": bool(nav_net_of_ter),
        "external_ter_double_deducted": False,
        "settles_before_due": settles_before_due,
        "eligibility_rank_bucket": 0 if settles_before_due else 1,  # 0 = feasible for hard bill, 1 = infeasible
    }


# ============================================================================
# U6.04 — Direct Indexing & Concentrated Stock Staged Exit
# ============================================================================


def simulate_direct_indexing_plan(
    *,
    benchmark_weights: Dict[str, Decimal | float],
    benchmark_returns: Dict[str, Decimal | float],
    restricted_tickers: Sequence[str],
    concentrated_ticker: str,
    concentrated_weight: Decimal | float,
    max_single_weight: Decimal | float,
    staged_tranches: int,
    max_tracking_error_bps: int,
    trade_cost_bps: int = 10,
    tax_rate_pct: Decimal | float = 20,
) -> Dict[str, Any]:
    """Computes excluded-stock weight redistribution, return diff, tracking error, staged exit & feasibility."""
    restricted = set(restricted_tickers)
    eligible = {k: Decimal(str(v)) for k, v in benchmark_weights.items() if k not in restricted}
    elig_sum = sum(eligible.values())
    if elig_sum <= 0:
        return {"status": "INFEASIBLE", "reason": "ALL_TICKERS_RESTRICTED"}

    port_w = {k: v / elig_sum for k, v in eligible.items()}
    bm_ret = sum(Decimal(str(benchmark_weights[k])) * Decimal(str(benchmark_returns[k])) for k in benchmark_weights)
    port_ret = sum(port_w[k] * Decimal(str(benchmark_returns[k])) for k in port_w)
    diff_bps = _round_fen((port_ret - bm_ret) * Decimal("10000"))
    est_te_bps = abs(diff_bps)
    te_violated = est_te_bps > int(max_tracking_error_bps)

    excess_conc = max(Decimal("0"), Decimal(str(concentrated_weight)) - Decimal(str(max_single_weight)))
    per_tranche_weight = (excess_conc / Decimal(max(1, int(staged_tranches)))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    return {
        "status": "FEASIBLE_WITH_TRACKING_BREACH" if te_violated else "FEASIBLE",
        "excluded_tickers": sorted(restricted),
        "benchmark_return_pct": float((bm_ret * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "portfolio_return_pct": float((port_ret * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "return_diff_bps": diff_bps,
        "estimated_tracking_error_bps": est_te_bps,
        "tracking_error_limit_bps": int(max_tracking_error_bps),
        "tracking_error_breached": te_violated,
        "concentrated_ticker": concentrated_ticker,
        "excess_weight_to_exit": float(excess_conc),
        "staged_tranches": int(staged_tranches),
        "exit_weight_per_tranche": float(per_tranche_weight),
        "trade_cost_bps_assumption": int(trade_cost_bps),
        "tax_rate_pct_assumption": float(tax_rate_pct),
    }


# ============================================================================
# U6.05 — Visible vs Withdrawable Cash & SBLOC Pledged Collateral Loan
# ============================================================================


def evaluate_cash_and_sbloc(
    *,
    visible_cash_fen: int,
    withdrawable_today_fen: int,
    due_today_fen: int,
    collateral_value_fen: int,
    loan_draw_fen: int = 0,
    max_ltv_pct: Decimal | float = 50,
    other_sources_available: bool = False,
) -> Dict[str, Any]:
    """
    Implements U6.05:
      5w visible / 2w withdrawable / 3w due today -> 1w gap!
      Loan draw simultaneously creates CASH asset AND SBLOC DEBT liability (net worth delta = 0).
    """
    gap_without_other = max(0, int(due_today_fen) - int(withdrawable_today_fen)) if not other_sources_available else 0
    max_loan_fen = _round_fen(Decimal(collateral_value_fen) * Decimal(str(max_ltv_pct)) / Decimal("100"))
    margin_call = int(loan_draw_fen) > max_loan_fen
    return {
        "visible_cash_fen": int(visible_cash_fen),
        "withdrawable_today_fen": int(withdrawable_today_fen),
        "due_today_fen": int(due_today_fen),
        "today_gap_fen": gap_without_other,
        "sbloc_cash_in_fen": int(loan_draw_fen),
        "sbloc_liability_added_fen": int(loan_draw_fen),
        "sbloc_net_worth_delta_fen": 0,  # Asset == Liability
        "max_allowed_loan_fen": max_loan_fen,
        "margin_call_triggered": margin_call,
        "collateral_pledge_locks_goal_recalc": int(collateral_value_fen) > 0,
    }


# ============================================================================
# U6.06 — Securities Lending Recall Delay & Collateral Split
# ============================================================================


def evaluate_securities_lending_withdrawal(
    *,
    total_shares: int,
    loaned_shares: int,
    requested_sell_shares: int,
    collateral_value_fen: int,
    normal_recall_days: int = 2,
    delayed_recall_days: int = 5,
    recall_delayed: bool = False,
    gross_fee_income_fen: int = 0,
    client_split_pct: Decimal | float = 70,
) -> Dict[str, Any]:
    """Holdings are NEVER double-counted; recall delay shifts withdrawal availability date."""
    unloaned = max(0, int(total_shares) - int(loaned_shares))
    short_for_immediate = max(0, int(requested_sell_shares) - unloaned)
    recall_days = int(delayed_recall_days) if recall_delayed else int(normal_recall_days)
    client_income = _round_fen(Decimal(gross_fee_income_fen) * Decimal(str(client_split_pct)) / Decimal("100"))
    platform_income = int(gross_fee_income_fen) - client_income
    return {
        "total_shares_no_double_count": int(total_shares),
        "unloaned_immediately_available": unloaned,
        "loaned_frozen_shares": int(loaned_shares),
        "shares_requiring_recall": short_for_immediate,
        "recall_delay_days": recall_days if short_for_immediate > 0 else 0,
        "collateral_value_fen": int(collateral_value_fen),
        "client_fee_share_fen": client_income,
        "platform_fee_share_fen": platform_income,
        "split_reconciled": (client_income + platform_income) == int(gross_fee_income_fen),
    }


# ============================================================================
# U6.07 — Transfer-In Unknown Cost Basis & Non-Transferable Fractional Shares
# ============================================================================


def plan_account_transfer_out(
    positions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """NEVER invents cost basis or tax-free claims; cleanly separates whole, fractional, and unknown-basis lots."""
    transferable_whole = []
    non_transferable_fractional = []
    unknown_basis_lots = []
    for p in positions:
        shares = Decimal(str(p["shares"]))
        whole = int(shares)
        frac = shares - Decimal(whole)
        if whole > 0:
            transferable_whole.append({"ticker": p["ticker"], "shares": whole})
        if frac > 0:
            non_transferable_fractional.append({
                "ticker": p["ticker"],
                "fractional_shares": str(frac),
                "action_options": ["liquidate_for_cash", "retain_in_source_account"],
            })
        if p.get("cost_basis_fen") is None:
            unknown_basis_lots.append({
                "ticker": p["ticker"],
                "tax_conclusion": "UNKNOWN_BASIS_NO_TAX_FREE_CLAIM",
                "required_action": "collect_historical_brokerage_statement",
            })
    return {
        "transferable_whole_lots": transferable_whole,
        "non_transferable_fractional_lots": non_transferable_fractional,
        "unknown_basis_lots": unknown_basis_lots,
        "invented_cost_basis": False,
        "open_items_count": len(non_transferable_fractional) + len(unknown_basis_lots),
    }


# ============================================================================
# U6.08 — Employer Payroll Contribution Batch Import & Advisor Isolation
# ============================================================================


def process_employer_contribution_batch(
    rows: Sequence[Dict[str, Any]],
    active_employee_accounts: Dict[str, str],  # employee_id -> authorized account_id
) -> Dict[str, Any]:
    """Handles duplicates, terminated employees, and wrong-account rows while hiding private balances."""
    seen_row_keys: set[str] = set()
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for r in rows:
        key = str(r["batch_row_id"])
        emp = str(r["employee_id"])
        acct = str(r["target_account_id"])
        amt = int(r["amount_fen"])
        if key in seen_row_keys:
            rejected.append({"batch_row_id": key, "reason": "DUPLICATE_ROW", "amount_fen": amt})
            continue
        seen_row_keys.add(key)
        if emp not in active_employee_accounts:
            rejected.append({"batch_row_id": key, "reason": "TERMINATED_OR_UNKNOWN_EMPLOYEE", "amount_fen": amt})
            continue
        if active_employee_accounts[emp] != acct:
            rejected.append({"batch_row_id": key, "reason": "ACCOUNT_MISMATCH", "amount_fen": amt})
            continue
        accepted.append({"batch_row_id": key, "employee_id": emp, "amount_fen": amt, "vesting_date": r.get("vesting_date"), "employer_sees_private_balance": False})

    return {
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_total_fen": sum(x["amount_fen"] for x in accepted),
        "rejected_total_fen": sum(x["amount_fen"] for x in rejected),
        "batch_total_reconciled": (sum(x["amount_fen"] for x in accepted) + sum(x["amount_fen"] for x in rejected)) == sum(int(r["amount_fen"]) for r in rows),
        "accepted": accepted,
        "rejected": rejected,
        "employer_has_private_account_access": False,
    }


# ============================================================================
# U6.09 — Sequence-of-Returns Risk Withdrawal Calculator
# ============================================================================


def compute_sequence_of_returns(
    *,
    initial_fen: int,
    returns_pct: Sequence[Decimal | float | int],
    withdrawal_per_period_fen: int,
) -> Dict[str, Any]:
    """
    Implements U6.09: `100`, `+20%/-20%` with `-10` withdrawal AFTER return:
      - `[+20, -20]` -> `100*1.2-10=110`, `110*0.8-10=78`
      - `[-20, +20]` -> `100*0.8-10=70`, `70*1.2-10=74`
      - Without withdrawal: BOTH cumulative returns == `-4.0%`!
    """
    bal = Decimal(initial_fen)
    bal_no_wd = Decimal(initial_fen)
    for r in returns_pct:
        factor = Decimal("1") + Decimal(str(r)) / Decimal("100")
        bal = bal * factor - Decimal(withdrawal_per_period_fen)
        bal_no_wd = bal_no_wd * factor
    no_wd_cum_pct = ((bal_no_wd / Decimal(initial_fen)) - Decimal("1")) * Decimal("100")
    return {
        "ending_balance_fen": _round_fen(bal),
        "no_withdrawal_ending_fen": _round_fen(bal_no_wd),
        "no_withdrawal_cum_return_pct": float(no_wd_cum_pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
    }


# ============================================================================
# U6.10 — Four Independent Client Exit Paths
# ============================================================================


def execute_client_exit_path(
    path: str,  # "UNSUBSCRIBE_KEEP_INVESTMENTS" | "DECLINE_PROPOSAL" | "REQUEST_HUMAN" | "CLOSE_ACCOUNT"
    *,
    pending_settlements_fen: int = 0,
    unvested_bonus_fen: int = 0,
) -> Dict[str, Any]:
    """Each of the 4 exit paths is independent, symmetric, and equally reachable."""
    if path == "UNSUBSCRIBE_KEEP_INVESTMENTS":
        return {
            "path": path,
            "investments_retained": True,
            "recurring_fee_stopped": True,
            "unvested_bonus_forfeited_fen": 0,
            "pending_settlements_preserved_fen": int(pending_settlements_fen),
            "access_revoked": False,
            "follow_up_mode": "self_directed_readonly_reports",
        }
    if path == "DECLINE_PROPOSAL":
        return {
            "path": path,
            "investments_retained": True,
            "orders_created": 0,
            "recurring_fee_stopped": False,
            "unvested_bonus_forfeited_fen": 0,
            "pending_settlements_preserved_fen": int(pending_settlements_fen),
            "access_revoked": False,
            "follow_up_mode": "proposal_archived_no_execution",
        }
    if path == "REQUEST_HUMAN":
        return {
            "path": path,
            "investments_retained": True,
            "handoff_ticket_created": True,
            "signed_on_behalf_of_client": False,
            "pending_settlements_preserved_fen": int(pending_settlements_fen),
            "access_revoked": False,
            "follow_up_mode": "advisor_handoff_queue",
        }
    if path == "CLOSE_ACCOUNT":
        if pending_settlements_fen > 0:
            return {
                "path": path,
                "status": "PENDING_FINAL_SETTLEMENT",
                "investments_retained": False,
                "recurring_fee_stopped": True,
                "unvested_bonus_forfeited_fen": int(unvested_bonus_fen),
                "pending_settlements_preserved_fen": int(pending_settlements_fen),
                "access_revoked": False,
                "follow_up_mode": "wait_settlement_then_revoke",
            }
        return {
            "path": path,
            "status": "CLOSED",
            "investments_retained": False,
            "recurring_fee_stopped": True,
            "unvested_bonus_forfeited_fen": int(unvested_bonus_fen),
            "pending_settlements_preserved_fen": 0,
            "access_revoked": True,
            "follow_up_mode": "archived_compliance_record",
        }
    raise ValueError(f"Unknown exit path: {path}")
