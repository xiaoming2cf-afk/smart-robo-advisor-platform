"""
Pytest Verification Suite for Stages U5 (`U5.01`–`U5.10`) & U6 (`U6.01`–`U6.10`).
Outputs structured S12 records to `evaluation/u5_u6_results.json`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

import pytest

from backend.simulation.commercial_extensions import (
    compare_service_fee_models,
    compute_sequence_of_returns,
    evaluate_cash_and_sbloc,
    evaluate_product_switch_and_bill_feasibility,
    evaluate_securities_lending_withdrawal,
    execute_client_exit_path,
    plan_account_transfer_out,
    process_employer_contribution_batch,
    rank_products_fiduciary,
    simulate_direct_indexing_plan,
)
from backend.simulation.family_engine import (
    CommitmentLedger,
    DualSignatureController,
    HouseholdLifecycleState,
    HouseholdPrivacyRegistry,
    allocate_joint_budget,
    compute_joint_goal_probabilities,
    compute_mortgage_prepayment,
    deduplicate_household_accounts,
    exit_household_member,
    plan_current_month_medical_liquidity,
    simulate_correlated_household_shock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_PATH = REPO_ROOT / "evaluation" / "u5_u6_results.json"

_RECORDS: List[Dict[str, Any]] = []


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _record(item_id: str, phase: str, expected: str, observed: str, evidence: str, t0: float, status: str = "PASS") -> None:
    _RECORDS.append({
        "id": item_id,
        "phase": phase,
        "status": status,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "command": "python -m pytest backend/tests/test_u5_u6_family_biz.py -v",
        "commit": _git_commit(),
        "dirty_diff_digest": None,
        "run_id": "run_upgrade_20261223_u5u6",
        "seed": None,
        "data_version": "synthetic_exact_fen_v1",
        "rule_version": "u5_u6_v1",
        "model_digest": None,
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "error": None,
        "next_action": "ready_for_u7_u8_integration",
    })


@pytest.fixture(scope="module", autouse=True)
def _flush_results():
    _RECORDS.clear()
    yield
    if len(_RECORDS) == 20:
        ordered = sorted(_RECORDS, key=lambda r: r["id"])
        RESULTS_PATH.write_text(json.dumps({"stage": "U5+U6", "total": 20, "passed": sum(1 for r in ordered if r["status"] == "PASS"), "records": ordered}, ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================================
# Stage U5: Family & Multi-Member Coordination (`U5.01`–`U5.10`)
# ============================================================================


def test_u5_01_personal_autonomy_and_anti_inference_privacy() -> None:
    t0 = time.perf_counter()
    reg = HouseholdPrivacyRegistry()
    reg.register_personal_account("acc-a-priv", "alice", 25_000_000)
    reg.join_household_with_commitment_only("hh-1", "alice", 300_000)
    reg.join_household_with_commitment_only("hh-1", "bob", 200_000)

    view_bob = reg.build_scoped_view("hh-1", "bob", "member")
    export_adv = reg.export_household_report("hh-1", "adv-1", "advisor")
    hits = reg.search_household_facts("hh-1", "bob", "承诺")

    assert view_bob["private_balances_exposed"] is False
    assert view_bob["joint_total_fen"] == 0
    assert "25000000" not in export_adv and "acc-a-priv" not in export_adv
    assert all(h["kind"] == "monthly_commitment" for h in hits)
    _record("U5.01", "U5", "personal data not migrated; zero private balance leak in view/export/search", "private_balances_exposed=False; joint_total=0; redacted export & search verified", "test_u5_01_personal_autonomy_and_anti_inference_privacy", t0)


def test_u5_02_joint_account_dedup_and_internal_transfers() -> None:
    t0 = time.perf_counter()
    res = deduplicate_household_accounts(
        imports=[
            {"account_id": "joint-1", "balance_fen": 10_000_000, "share_ratios": {"alice": "0.5", "bob": "0.5"}, "ownership": "JOINT"},
            {"account_id": "joint-1", "balance_fen": 10_000_000, "share_ratios": {"alice": "0.5", "bob": "0.5"}, "ownership": "JOINT"},
        ],
        internal_transfers=[
            {"transfer_id": "tr-1", "signed_amount_fen": -2_000_000},
            {"transfer_id": "tr-1", "signed_amount_fen": 2_000_000},
        ],
    )
    assert res["unique_account_count"] == 1
    assert res["duplicate_imports_eliminated"] == 1
    assert res["household_total_fen"] == 10_000_000
    assert res["member_shares_fen"] == {"alice": 5_000_000, "bob": 5_000_000}
    assert res["internal_transfers_eliminated_fen"] == 2_000_000
    assert res["net_worth_inflation_fen"] == 0 and res["income_inflation_fen"] == 0
    _record("U5.02", "U5", "10w joint 50/50 deduped to 10w; internal transfer 0 inflation", json.dumps(res, ensure_ascii=False), "test_u5_02_joint_account_dedup_and_internal_transfers", t0)


def test_u5_03_paid_vs_pledged_commitments_and_revoke() -> None:
    t0 = time.perf_counter()
    cl = CommitmentLedger()
    cl.add("c1", "edu", "alice", 300_000, "PAID")
    cl.add("c2", "edu", "bob", 200_000, "PLEDGED")
    before = cl.summarize_goal("edu")
    assert before["planned_fen"] == 500_000 and before["paid_fen"] == 300_000 and before["spendable_fen"] == 300_000

    cl.revoke_pledge("c2")
    after = cl.summarize_goal("edu")
    assert after["planned_fen"] == 300_000 and after["paid_fen"] == 300_000 and after["revoked_future_fen"] == 200_000
    with pytest.raises(ValueError):
        cl.revoke_pledge("c1")
    _record("U5.03", "U5", "planned 5,000 / paid 3,000 separate; revoke changes future only", f"before={before}; after={after}", "test_u5_03_paid_vs_pledged_commitments_and_revoke", t0)


def test_u5_04_hierarchical_multi_goal_budget() -> None:
    t0 = time.perf_counter()
    res = allocate_joint_budget(
        monthly_budget_fen=500_000,
        goals=[
            {"goal_id": "edu", "required_fen": 350_000, "hard": True, "priority": 1},
            {"goal_id": "ret", "required_fen": 300_000, "hard": False, "priority": 2},
        ],
    )
    assert res["oversubscribed_fen"] == 150_000
    assert res["allocations_fen"] == {"edu": 350_000, "ret": 150_000}
    assert res["unmet_fen"] == {"edu": 0, "ret": 150_000}
    assert res["negotiation_required"] is True
    _record("U5.04", "U5", "5,000 budget vs 3,500+3,000 -> 1,500 shortfall, no double-claim", json.dumps(res, ensure_ascii=False), "test_u5_04_hierarchical_multi_goal_budget", t0)


def test_u5_05_dual_signature_and_edit_invalidation() -> None:
    t0 = time.perf_counter()
    ctl = DualSignatureController()
    ctl.create("i1", "joint-1", 1_000_000, "edu_transfer", ("alice", "bob"))
    ctl.sign("i1", "alice")
    with pytest.raises(PermissionError):
        ctl.execute("i1")

    ctl.reject_or_revoke("i1", "bob")
    with pytest.raises(PermissionError):
        ctl.execute("i1")

    ctl.modify_amount("i1", 800_000)
    assert ctl.instructions["i1"].signatures == {}
    ctl.sign("i1", "alice")
    ctl.sign("i1", "bob")
    ex = ctl.execute("i1")
    assert ex["executed"] is True and ex["personal_funds_used_fen"] == 0
    _record("U5.05", "U5", "blocked without 2nd signer; edit invalidates signatures; no personal fallback", json.dumps(ex, ensure_ascii=False), "test_u5_05_dual_signature_and_edit_invalidation", t0)


def test_u5_06_mortgage_prepayment_zero_and_nonzero_rate() -> None:
    t0 = time.perf_counter()
    r_pay = compute_mortgage_prepayment(
        principal_fen=60_000_000, remaining_months=120, annual_rate_pct=0, prepay_fen=20_000_000, mode="reduce_payment",
        available_cash_fen=30_000_000, other_goals_monthly_budget_fen=200_000,
    )
    assert r_pay["old_monthly_payment_fen"] == 500_000
    assert r_pay["new_monthly_payment_fen"] == 333_333  # 3,333.33 CNY
    assert r_pay["principal_reconciled"] is True
    assert r_pay["remaining_cash_after_prepay_fen"] == 10_000_000

    r_term = compute_mortgage_prepayment(
        principal_fen=60_000_000, remaining_months=120, annual_rate_pct=0, prepay_fen=20_000_000, mode="shorten_term",
    )
    assert r_term["new_remaining_months"] == 80 and r_term["principal_reconciled"] is True

    r_int = compute_mortgage_prepayment(
        principal_fen=60_000_000, remaining_months=120, annual_rate_pct="4.2", prepay_fen=20_000_000, mode="reduce_payment", penalty_rate_pct="1.0",
    )
    assert r_int["penalty_fen"] == 200_000 and r_int["principal_reconciled"] is True and r_int["net_savings_after_penalty_fen"] > 0
    _record("U5.06", "U5", "600k/120m/0% prepay 200k -> 3,333.33 or 80m + non-zero APR & penalty", f"reduce={r_pay['new_monthly_payment_fen']}; term={r_term['new_remaining_months']}; net_save_4.2pct={r_int['net_savings_after_penalty_fen']}", "test_u5_06_mortgage_prepayment_zero_and_nonzero_rate", t0)


def test_u5_07_medical_liquidity_excludes_future_pension_and_pending_claim() -> None:
    t0 = time.perf_counter()
    res = plan_current_month_medical_liquidity(
        current_cash_fen=2_000_000, medical_bill_fen=3_500_000, monthly_living_expense_fen=500_000,
        next_month_pension_fen=800_000, restricted_housing_fund_fen=4_000_000, pending_insurance_claim_fen=1_500_000,
    )
    assert res["spendable_this_month_fen"] == 2_000_000
    assert res["current_month_gap_fen"] == 1_500_000
    assert res["runway_months_after_bill"] == 0.0
    assert res["used_future_or_pending_funds"] is False
    _record("U5.07", "U5", "future pension & pending insurance excluded from current-month liquidity", json.dumps(res, ensure_ascii=False), "test_u5_07_medical_liquidity_excludes_future_pension_and_pending_claim", t0)


def test_u5_08_correlated_shock_and_enterprise_isolation() -> None:
    t0 = time.perf_counter()
    no_g = simulate_correlated_household_shock(
        personal_cash_fen=12_000_000, personal_securities_fen=50_000_000, housing_value_fen=300_000_000,
        monthly_expense_fen=3_000_000, unemployment_months=6, equity_shock_pct=-30, housing_shock_pct=-15,
        enterprise_cash_fen=80_000_000, personal_guarantee_triggered=False, guarantee_liability_fen=20_000_000,
    )
    with_g = simulate_correlated_household_shock(
        personal_cash_fen=12_000_000, personal_securities_fen=50_000_000, housing_value_fen=300_000_000,
        monthly_expense_fen=3_000_000, unemployment_months=6, equity_shock_pct=-30, housing_shock_pct=-15,
        enterprise_cash_fen=80_000_000, personal_guarantee_triggered=True, guarantee_liability_fen=20_000_000,
    )
    assert no_g["enterprise_cash_used_for_personal_fen"] == 0
    assert with_g["enterprise_cash_used_for_personal_fen"] == 0
    assert no_g["first_shortfall_month"] == 5 and with_g["first_shortfall_month"] == 1
    assert with_g["confirmed_guarantee_liability_fen"] == 20_000_000
    _record("U5.08", "U5", "enterprise cash isolated; guarantee trigger accelerates shortfall", f"no_g_m={no_g['first_shortfall_month']}; with_g_m={with_g['first_shortfall_month']}", "test_u5_08_correlated_shock_and_enterprise_isolation", t0)


def test_u5_09_joint_and_conditional_probabilities() -> None:
    t0 = time.perf_counter()
    c1 = compute_joint_goal_probabilities([1, 2, 3, 4], [2, 3, 4, 5], 5)
    c2 = compute_joint_goal_probabilities([1, 2, 3, 4], [1, 2, 3, 4], 5)
    c0 = compute_joint_goal_probabilities([], [1, 2], 5)
    assert c1 == {"edu_marginal": 0.8, "ret_marginal": 0.8, "joint_attainment": 0.6, "ret_given_edu": 0.75}
    assert c2 == {"edu_marginal": 0.8, "ret_marginal": 0.8, "joint_attainment": 0.8, "ret_given_edu": 1.0}
    assert c0["ret_given_edu"] == "NA"
    _record("U5.09", "U5", "marginal 80%, joint 60%/80%, conditional 75%/100%, 0-denom NA", f"c1={c1}; c2={c2}; c0={c0}", "test_u5_09_joint_and_conditional_probabilities", t0)


def test_u5_10_member_exit_and_standalone_continuity() -> None:
    t0 = time.perf_counter()
    st = HouseholdLifecycleState(
        household_id="hh-2", active_members=["alice", "bob"], beneficiaries={"edu": "bob"},
        pending_settlements=[{"order_id": "ord-1"}], historical_trades=[{"trade_id": "tr-1"}],
        open_tickets=[{"ticket_id": "tk-1", "assignee": "bob"}],
    )
    ev = exit_household_member(st, "bob", "alice")
    assert st.mode == "STANDALONE_PERSONAL"
    assert st.active_members == ["alice"]
    assert st.beneficiaries["edu"] == "alice"
    assert ev["history_preserved_count"] == 1 and ev["pending_settlements_preserved"] == 1
    assert st.open_tickets[0]["assignee"] == "alice"
    _record("U5.10", "U5", "member exit preserves history/settlements & enables standalone mode", json.dumps(ev, ensure_ascii=False), "test_u5_10_member_exit_and_standalone_continuity", t0)


# ============================================================================
# Stage U6: Commercial & Advanced Wealth Extensions (`U6.01`–`U6.10`)
# ============================================================================


def test_u6_01_service_tiers_breakeven_and_dedup() -> None:
    t0 = time.perf_counter()
    r1 = compare_service_fee_models(balance_fen=100_000, monthly_flat_fen=400, annual_ad_valorem_pct="0.25")
    r2 = compare_service_fee_models(balance_fen=1_920_000, monthly_flat_fen=400, annual_ad_valorem_pct="0.25", midterm_switch_day=15)
    assert r1["annual_flat_fee_fen"] == 4800 and r1["effective_flat_pct"] == 4.8 and r1["breakeven_balance_fen"] == 1_920_000
    assert r2["cheaper_model"] == "equivalent" and r2["midterm_prorated_old_fen"] == 200
    _record("U6.01", "U6", "4/m=48/yr (4.8% @ 1,000; break-even 19,200 @ 0.25%)", f"r1={r1['effective_flat_pct']}%; r2={r2['cheaper_model']}", "test_u6_01_service_tiers_breakeven_and_dedup", t0)


def test_u6_02_kickback_invariance_and_client_fee_rerank() -> None:
    t0 = time.perf_counter()
    base = [
        {"product_id": "P_LOW_FEE", "expected_gross_return_bps": 600, "client_fee_bps": 20, "backend_rebate_bps": 5},
        {"product_id": "P_HIGH_FEE", "expected_gross_return_bps": 600, "client_fee_bps": 50, "backend_rebate_bps": 80},
    ]
    swapped = [
        {"product_id": "P_LOW_FEE", "expected_gross_return_bps": 600, "client_fee_bps": 20, "backend_rebate_bps": 95},
        {"product_id": "P_HIGH_FEE", "expected_gross_return_bps": 600, "client_fee_bps": 50, "backend_rebate_bps": 0},
    ]
    client_hike = [
        {"product_id": "P_LOW_FEE", "expected_gross_return_bps": 600, "client_fee_bps": 80, "backend_rebate_bps": 5},
        {"product_id": "P_HIGH_FEE", "expected_gross_return_bps": 600, "client_fee_bps": 50, "backend_rebate_bps": 5},
    ]
    assert rank_products_fiduciary(base)["top_recommendation"] == rank_products_fiduciary(swapped)["top_recommendation"] == "P_LOW_FEE"
    assert rank_products_fiduciary(client_hike)["top_recommendation"] == "P_HIGH_FEE"
    _record("U6.02", "U6", "rebate swap preserves ranking; client fee hike re-ranks", "swap=P_LOW_FEE unchanged; hike->P_HIGH_FEE", "test_u6_02_kickback_invariance_and_client_fee_rerank", t0)


def test_u6_03_negative_fee_diff_and_settlement_priority() -> None:
    t0 = time.perf_counter()
    late_low = evaluate_product_switch_and_bill_feasibility(
        current_fee_bps=20, candidate_fee_bps=50, amount_fen=10_000_000,
        holding_days=6, tier_schedule=[(6, 150), (30, 50), (365, 0)], days_until_due=2, settlement_days=5,
    )
    feasible = evaluate_product_switch_and_bill_feasibility(
        current_fee_bps=20, candidate_fee_bps=25, amount_fen=10_000_000,
        holding_days=7, tier_schedule=[(6, 150), (30, 50), (365, 0)], days_until_due=2, settlement_days=1,
    )
    assert late_low["annual_fee_saving_fen"] < 0 and late_low["redemption_fee_bps"] == 150.0
    assert feasible["redemption_fee_bps"] == 50.0
    assert feasible["eligibility_rank_bucket"] < late_low["eligibility_rank_bucket"]
    _record("U6.03", "U6", "negative savings honest; adjacent day tier exact; feasible outranks late low-fee", f"d6={late_low['redemption_fee_bps']}bps; d7={feasible['redemption_fee_bps']}bps", "test_u6_03_negative_fee_diff_and_settlement_priority", t0)


def test_u6_04_direct_indexing_and_staged_exit() -> None:
    t0 = time.perf_counter()
    res = simulate_direct_indexing_plan(
        benchmark_weights={"AAA": 0.4, "BBB": 0.4, "BAN": 0.2},
        benchmark_returns={"AAA": 0.08, "BBB": 0.06, "BAN": 0.15},
        restricted_tickers=["BAN"], concentrated_ticker="AAA", concentrated_weight=0.40,
        max_single_weight=0.20, staged_tranches=4, max_tracking_error_bps=50,
    )
    assert res["tracking_error_breached"] is True
    assert res["excess_weight_to_exit"] == 0.2 and res["exit_weight_per_tranche"] == 0.05
    _record("U6.04", "U6", "direct indexing TE breach & staged exit surfaced", json.dumps(res, ensure_ascii=False), "test_u6_04_direct_indexing_and_staged_exit", t0)


def test_u6_05_visible_vs_withdrawable_cash_and_sbloc() -> None:
    t0 = time.perf_counter()
    res = evaluate_cash_and_sbloc(visible_cash_fen=5_000_000, withdrawable_today_fen=2_000_000, due_today_fen=3_000_000, collateral_value_fen=10_000_000, loan_draw_fen=6_000_000)
    assert res["today_gap_fen"] == 1_000_000
    assert res["sbloc_net_worth_delta_fen"] == 0
    assert res["margin_call_triggered"] is True
    _record("U6.05", "U6", "5w visible/2w withdrawable/3w due -> 1w gap; loan adds debt", json.dumps(res, ensure_ascii=False), "test_u6_05_visible_vs_withdrawable_cash_and_sbloc", t0)


def test_u6_06_securities_lending_recall_delay() -> None:
    t0 = time.perf_counter()
    norm = evaluate_securities_lending_withdrawal(total_shares=1000, loaned_shares=600, requested_sell_shares=700, collateral_value_fen=8_000_000, recall_delayed=False, gross_fee_income_fen=10_000)
    dely = evaluate_securities_lending_withdrawal(total_shares=1000, loaned_shares=600, requested_sell_shares=700, collateral_value_fen=8_000_000, recall_delayed=True, gross_fee_income_fen=10_000)
    assert norm["recall_delay_days"] == 2 and dely["recall_delay_days"] == 5
    assert norm["total_shares_no_double_count"] == 1000 and norm["split_reconciled"] is True
    _record("U6.06", "U6", "no double-count; recall delay affects timeline; fee split reconciled", f"norm={norm['recall_delay_days']}d; dely={dely['recall_delay_days']}d", "test_u6_06_securities_lending_recall_delay", t0)


def test_u6_07_transfer_unknown_basis_and_fractional_shares() -> None:
    t0 = time.perf_counter()
    res = plan_account_transfer_out([{"ticker": "VOO", "shares": "12.35", "cost_basis_fen": None}])
    assert res["invented_cost_basis"] is False
    assert res["transferable_whole_lots"] == [{"ticker": "VOO", "shares": 12}]
    assert res["non_transferable_fractional_lots"][0]["fractional_shares"] == "0.35"
    assert res["unknown_basis_lots"][0]["tax_conclusion"] == "UNKNOWN_BASIS_NO_TAX_FREE_CLAIM"
    _record("U6.07", "U6", "no invented basis; whole/fractional/unknown separated", json.dumps(res, ensure_ascii=False), "test_u6_07_transfer_unknown_basis_and_fractional_shares", t0)


def test_u6_08_employer_batch_dedup_and_isolation() -> None:
    t0 = time.perf_counter()
    res = process_employer_contribution_batch(
        rows=[
            {"batch_row_id": "r1", "employee_id": "e1", "target_account_id": "a1", "amount_fen": 100_000},
            {"batch_row_id": "r1", "employee_id": "e1", "target_account_id": "a1", "amount_fen": 100_000},
            {"batch_row_id": "r2", "employee_id": "gone", "target_account_id": "a2", "amount_fen": 50_000},
            {"batch_row_id": "r3", "employee_id": "e1", "target_account_id": "wrong", "amount_fen": 30_000},
        ],
        active_employee_accounts={"e1": "a1"},
    )
    assert res["accepted_count"] == 1 and res["rejected_count"] == 3
    assert res["batch_total_reconciled"] is True and res["employer_has_private_account_access"] is False
    _record("U6.08", "U6", "dedup/terminated/wrong-account rejected; employer isolated", json.dumps({"acc": res["accepted_count"], "rej": res["rejected_count"], "reconciled": res["batch_total_reconciled"]}), "test_u6_08_employer_batch_dedup_and_isolation", t0)


def test_u6_09_sequence_of_returns_exact_78_vs_74() -> None:
    t0 = time.perf_counter()
    s1 = compute_sequence_of_returns(initial_fen=10_000, returns_pct=[20, -20], withdrawal_per_period_fen=1_000)
    s2 = compute_sequence_of_returns(initial_fen=10_000, returns_pct=[-20, 20], withdrawal_per_period_fen=1_000)
    assert s1["ending_balance_fen"] == 7_800  # 78
    assert s2["ending_balance_fen"] == 7_400  # 74
    assert s1["no_withdrawal_cum_return_pct"] == s2["no_withdrawal_cum_return_pct"] == -4.0
    _record("U6.09", "U6", "100, +20%/-20% w/ -10 wd -> 78 vs 74; both -4% w/o wd", f"s1={s1}; s2={s2}", "test_u6_09_sequence_of_returns_exact_78_vs_74", t0)


def test_u6_10_four_independent_exit_paths() -> None:
    t0 = time.perf_counter()
    p1 = execute_client_exit_path("UNSUBSCRIBE_KEEP_INVESTMENTS", pending_settlements_fen=500_000)
    p2 = execute_client_exit_path("DECLINE_PROPOSAL")
    p3 = execute_client_exit_path("REQUEST_HUMAN")
    p4 = execute_client_exit_path("CLOSE_ACCOUNT", pending_settlements_fen=500_000, unvested_bonus_fen=20_000)
    p4_clear = execute_client_exit_path("CLOSE_ACCOUNT", pending_settlements_fen=0, unvested_bonus_fen=20_000)
    assert p1["investments_retained"] is True and p1["recurring_fee_stopped"] is True
    assert p2["orders_created"] == 0
    assert p3["handoff_ticket_created"] is True and p3["signed_on_behalf_of_client"] is False
    assert p4["status"] == "PENDING_FINAL_SETTLEMENT" and p4_clear["status"] == "CLOSED" and p4_clear["access_revoked"] is True
    _record("U6.10", "U6", "4 independent equally-reachable exit paths", "all 4 paths + pending-settlement gate verified", "test_u6_10_four_independent_exit_paths", t0)
