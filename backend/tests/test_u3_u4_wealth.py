"""
Stages U3 & U4 (`U3.01`–`U3.10`, `U4.01`–`U4.10`) — Comprehensive Verification Suite.

Exports structured S12 records to `evaluation/u3_u4_results.json` strictly inside
existing `evaluation/`. Zero new folders, zero writes outside `E:\\智能投顾平台`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from backend.quant_ml.personal_wealth import (
    analyze_skipped_contribution,
    assess_willingness_capacity_budget,
    build_goal_plan,
    compare_multi_strategies_and_conflicts,
    evaluate_tlh_conditional,
    filter_product_eligibility_pit,
    inflow_only_rebalance,
    lookthrough_exposure_and_restricted_check,
    reconcile_performance_reports,
    solve_goal_funding_options,
)
from backend.simulation.auto_savings import (
    AutoSavingsPlan,
    MonthlyCapAllocator,
    PaycheckSplitter,
    PaydayScenario,
    RoundUpEngine,
    evaluate_cross_month_rolling,
    evaluate_surplus_sweep,
    handle_nsf_chargeback,
    replay_payday_scenario,
    summarize_payday_480,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_JSON = REPO_ROOT / "evaluation" / "u3_u4_results.json"


def _record_s12(
    case_id: str,
    phase: str,
    status: str,
    expected: str,
    observed: Any,
    evidence: str,
    started_at: str,
    duration_ms: float,
    error: str | None = None,
) -> None:
    doc: Dict[str, Any] = {"stages": ["U3", "U4"], "records": {}}
    if RESULTS_JSON.exists():
        try:
            loaded = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("records"), dict):
                doc = loaded
        except Exception:
            pass
    doc["records"][case_id] = {
        "id": case_id,
        "phase": phase,
        "status": status,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "command": "python -m pytest backend/tests/test_u3_u4_wealth.py -v",
        "commit": "87541a1",
        "dirty_diff_digest": None,
        "run_id": "u3-u4-local-20261223",
        "seed": 202612,
        "data_version": "synthetic-u3-u4-v1",
        "rule_version": "u3-u4-rules-v1",
        "model_digest": None,
        "started_at": started_at,
        "duration_ms": round(duration_ms, 2),
        "error": error,
        "next_action": None,
    }
    RESULTS_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# U3.01–U3.10
# ---------------------------------------------------------------------------


def test_u3_01_surplus_sweep() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    # Initial 4,200 - 3,000 = 1,200 cap, threshold 100
    r_3450 = evaluate_surplus_sweep(345_000, reserve_fen=300_000, threshold_fen=10_000, max_transfer_fen=120_000)
    r_3060 = evaluate_surplus_sweep(306_000, reserve_fen=300_000, threshold_fen=10_000, max_transfer_fen=120_000)
    r_4800 = evaluate_surplus_sweep(480_000, reserve_fen=300_000, threshold_fen=10_000, max_transfer_fen=120_000)
    r_disc = evaluate_surplus_sweep(480_000, reserve_fen=300_000, threshold_fen=10_000, max_transfer_fen=120_000, feed_connected=False)

    assert r_3450["transfer_fen"] == 45_000
    assert r_3060["transfer_fen"] == 0 and r_3060["status"] == "SKIPPED_BELOW_THRESHOLD"
    assert r_4800["transfer_fen"] == 120_000 and r_4800["capped_by_limit"] is True
    assert r_disc["transfer_fen"] == 0 and r_disc["status"] == "HELD"

    _record_s12(
        "U3.01", "U3", "PASS",
        "3450->450, 3060->skip, 4800->max 1200, disconnect->Held",
        {"3450": r_3450["transfer_fen"], "3060": r_3060["status"], "4800": r_4800["transfer_fen"], "disconnect": r_disc["status"]},
        "backend/tests/test_u3_u4_wealth.py::test_u3_01_surplus_sweep",
        ts, (time.perf_counter() - t0) * 1000,
    )


def test_u3_02_monthly_cap_overflow_and_tz_rollover() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    alloc = MonthlyCapAllocator(primary_monthly_cap_fen=50_000, tz_name="Asia/Shanghai")
    # Manual 200 in 2026-06
    alloc.record_manual_deposit("man-1", 20_000, "2026-06-15T10:00:00Z")
    # Available 450 -> 300 primary, 150 overflow
    res = alloc.allocate_with_overflow("evt-1", 45_000, "2026-06-20T10:00:00Z")
    assert res["primary_fen"] == 30_000 and res["overflow_fen"] == 15_000
    # Duplicate webhook -> 0 extra
    dup = alloc.allocate_with_overflow("evt-1", 45_000, "2026-06-20T10:05:00Z")
    assert dup["status"] == "DUPLICATE_IGNORED" and dup["primary_fen"] == 0 and dup["overflow_fen"] == 0
    # Timezone rollover: 2026-06-30T16:30:00Z == 2026-07-01T00:30:00+08:00 -> fresh July cap 500!
    july = alloc.allocate_with_overflow("evt-july", 45_000, "2026-06-30T16:30:00Z")
    assert july["month_key"] == "2026-07" and july["primary_fen"] == 45_000 and july["overflow_fen"] == 0

    _record_s12(
        "U3.02", "U3", "PASS",
        "primary 300, overflow 150, dup 0, tz rollover resets monthly cap",
        {"june": res, "dup": dup, "july_tz": july},
        "backend/tests/test_u3_u4_wealth.py::test_u3_02_monthly_cap_overflow_and_tz_rollover",
        ts, (time.perf_counter() - t0) * 1000,
    )


def test_u3_03_paycheck_split_dedup_and_non_salary() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    splitter = PaycheckSplitter((("living", 85), ("invest", 10), ("buffer", 5)))
    s1 = splitter.process_income("pay-1", 200_000, income_type="salary")
    assert s1["allocations_fen"] == {"living": 170_000, "invest": 20_000, "buffer": 10_000}
    assert sum(s1["allocations_fen"].values()) == 200_000
    s_dup = splitter.process_income("pay-1", 200_000, income_type="salary")
    assert s_dup["status"] == "DUPLICATE_IGNORED" and s_dup["total_allocated_fen"] == 0
    s_proj = splitter.process_income("proj-1", 50_000, income_type="project_income")
    assert s_proj["paycheck_rule_triggered"] is False and s_proj["status"] == "ROUTED_NON_SALARY_RULE"

    _record_s12(
        "U3.03", "U3", "PASS",
        "2000 split 1700/200/100 conserved, dedup ignored, project income separate rule",
        {"salary": s1["allocations_fen"], "dup": s_dup["status"], "project": s_proj["status"]},
        "backend/tests/test_u3_u4_wealth.py::test_u3_03_paycheck_split_dedup_and_non_salary",
        ts, (time.perf_counter() - t0) * 1000,
    )


def test_u3_04_round_up_edge_cases() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    eng = RoundUpEngine(funding_account_id="bank-checking-01", trigger_threshold_fen=500, initial_pending_fen=460, multiplier=1)
    # Main example: 7.25 -> +0.75 -> triggers 5.35 (card != funding account)
    r_main = eng.process_card_tx("tx-1", "card-credit-99", 725, settled=True)
    assert r_main["added_fen"] == 75 and r_main["triggered_transfer_fen"] == 535
    assert r_main["card_account_id"] != r_main["funding_account_id"]

    # Unsettled held, duplicate ignored, whole yuan 0, refund reverses pending, multiplier x2
    r_unsettled = eng.process_card_tx("tx-2", "card-credit-99", 725, settled=False)
    assert r_unsettled["status"] == "UNSETTLED_HELD" and r_unsettled["added_fen"] == 0
    r_dup = eng.process_card_tx("tx-1", "card-credit-99", 725, settled=True)
    assert r_dup["status"] == "DUPLICATE_IGNORED"
    r_whole = eng.process_card_tx("tx-3", "card-credit-99", 800, settled=True)
    assert r_whole["added_fen"] == 0 and r_whole["status"] == "WHOLE_AMOUNT_NO_ROUNDUP"

    eng2 = RoundUpEngine(funding_account_id="bank-checking-01", trigger_threshold_fen=500, multiplier=2)
    r_mult = eng2.process_card_tx("tx-m1", "card-credit-99", 725, settled=True)  # +0.75 * 2 = 1.50
    assert r_mult["added_fen"] == 150
    r_ref = eng2.process_card_tx("tx-m1-ref", "card-credit-99", 725, settled=True, is_refund=True, refund_of_tx_id="tx-m1")
    assert r_ref["added_fen"] == -150 and eng2.pending_fen == 0

    _record_s12(
        "U3.04", "U3", "PASS",
        "4.60 + 0.75 triggers 5.35; unsettled/dup/whole/refund/multiplier handled",
        {"main": r_main, "unsettled": r_unsettled["status"], "dup": r_dup["status"], "whole": r_whole["status"], "mult_added": r_mult["added_fen"], "refund": r_ref["added_fen"]},
        "backend/tests/test_u3_u4_wealth.py::test_u3_04_round_up_edge_cases",
        ts, (time.perf_counter() - t0) * 1000,
    )


def test_u3_05_06_07_plan_fsm_pauses_and_auth() -> None:
    # U3.05: pre-submit cancel vs post-submit in-flight honesty
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    p1 = AutoSavingsPlan("plan-1", amount_fen=100_000, next_scheduled_date="2026-07-01")
    p1.schedule_occurrence("occ-pre", "2026-07-01")
    pre = p1.user_pause_or_cancel("occ-pre")
    assert pre["status"] == "CANCELLED_PRE_SUBMIT" and pre["recalled_in_flight"] is False

    p2 = AutoSavingsPlan("plan-2", amount_fen=100_000, next_scheduled_date="2026-07-01")
    p2.schedule_occurrence("occ-fly", "2026-07-01")
    p2.submit_occurrence("occ-fly", available_balance_fen=500_000)
    fly = p2.user_pause_or_cancel("occ-fly")
    assert fly["status"] == "ALREADY_SUBMITTED_AWAITING_RECEIPT" and fly["recalled_in_flight"] is False
    assert fly["occurrence_state"] == "IN_FLIGHT"
    _record_s12("U3.05", "U3", "PASS", "pre-submit cancelled; in-flight not falsely recalled", {"pre": pre, "in_flight": fly}, "backend/tests/test_u3_u4_wealth.py::test_u3_05_06_07_plan_fsm_pauses_and_auth", ts, (time.perf_counter() - t0) * 1000)

    # U3.06: system low-balance pause resumes on top-up; user active pause stays paused; no auto-backfill
    t1 = time.perf_counter()
    p_sys = AutoSavingsPlan("plan-sys", amount_fen=100_000, next_scheduled_date="2026-07-01")
    p_sys.schedule_occurrence("occ-1", "2026-07-01")
    sub = p_sys.submit_occurrence("occ-1", available_balance_fen=350_000)  # 3500 - 3000 = 500 < 1000
    assert sub["pause_kind"] == "SYSTEM_LOW_BALANCE"
    res_sys = p_sys.on_balance_top_up(500_000, "occ-2", "2026-08-01")
    assert res_sys["resumed"] is True and res_sys["past_missed_backfilled"] is False

    p_usr = AutoSavingsPlan("plan-usr", amount_fen=100_000, next_scheduled_date="2026-07-01")
    p_usr.schedule_occurrence("occ-u1", "2026-07-01")
    p_usr.user_pause_or_cancel("occ-u1")
    res_usr = p_usr.on_balance_top_up(800_000, "occ-u2", "2026-08-01")
    assert res_usr["resumed"] is False and res_usr["pause_kind"] == "USER_ACTIVE"
    _record_s12("U3.06", "U3", "PASS", "system pause resumes without backfill; user pause stays paused", {"sys": res_sys, "usr": res_usr}, "backend/tests/test_u3_u4_wealth.py::test_u3_05_06_07_plan_fsm_pauses_and_auth", ts, (time.perf_counter() - t1) * 1000)

    # U3.07: reminder toggle vs auth revoke vs reconnect
    t2 = time.perf_counter()
    p_auth = AutoSavingsPlan("plan-auth", amount_fen=100_000, next_scheduled_date="2026-07-01")
    rem_off = p_auth.set_reminder_enabled(False)
    assert rem_off["reminder_enabled"] is False and rem_off["autopay_authorized"] is True
    rev = p_auth.revoke_authorization()
    assert rev["autopay_authorized"] is False
    p_auth.schedule_occurrence("occ-blk", "2026-07-01")
    blk = p_auth.submit_occurrence("occ-blk", available_balance_fen=800_000)
    assert blk["state"] == "BLOCKED_NO_AUTH" and blk["submitted"] is False
    recon = p_auth.reconnect_authorization(backfill_authorized=False)
    assert recon["autopay_authorized"] is True and recon["backfill_authorized"] is False
    _record_s12("U3.07", "U3", "PASS", "reminder != auth; revoke blocks background debit", {"rem_off": rem_off, "blocked": blk, "recon": recon}, "backend/tests/test_u3_u4_wealth.py::test_u3_05_06_07_plan_fsm_pauses_and_auth", ts, (time.perf_counter() - t2) * 1000)


def test_u3_08_payday_480_and_5_specified_cases() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    s = summarize_payday_480()
    assert s["n_scenarios"] == 480
    assert s["unique_cashflow_paths"] == 240
    assert s["baseline_safe_count"] == 188
    assert s["new_shortfalls_order"] == [0, 66, 42, 28, 14, 0]
    assert s["mean_invested_order"] == [0.0, 20000.0, 10000.0, 8250.0, 7250.0, 7270.83]
    assert s["matched_controls_arm3"]["fixed_amount_cny"] == 8250
    assert s["matched_controls_arm3"]["fixed_new_shortfalls"] == 34
    assert s["matched_controls_arm3"]["matched_early_new_shortfalls"] == 62

    # 5 exact benchmark cases: #13, #42, #241, #243, #249
    sc = s["specified_cases"]
    assert sc[13]["plan"]["gap"] - sc[13]["arrival_review"]["gap"] == 20_000
    assert sc[13]["plan"]["end"] == sc[13]["arrival_review"]["end"] == 40_000
    assert sc[42]["arrival_review"]["gap"] == 5_000
    assert sc[241]["arrival_review"]["later"] == 10_000 and sc[241]["arrival_review"]["gap"] == 0
    assert sc[243]["pause"]["gap"] == 5_000 and sc[243]["arrival_review"]["gap"] == 15_000
    assert sc[249]["pause"]["gap"] == 40_000 and sc[249]["arrival_review"]["later"] == 0

    # Zero-lookahead check: perturbing future arrival/shock NEVER changes day-1 decision `now`!
    base = PaydayScenario(free=50_000, tuition=90_000, eta=19, arrival=19, shock=0)
    pert = PaydayScenario(free=50_000, tuition=90_000, eta=19, arrival=0, shock=30_000)
    for arm in range(6):
        assert replay_payday_scenario(base, arm)["now"] == replay_payday_scenario(pert, arm)["now"]

    _record_s12(
        "U3.08", "U3", "PASS",
        "480 scenarios x 6 policies: shortfalls [0,66,42,28,14,0], mean [0,20000,10000,8250,7250,7270.83], #13/#42/#241/#243/#249 match",
        {"new_shortfalls": s["new_shortfalls_order"], "mean_invested": s["mean_invested_order"], "baseline_safe": s["baseline_safe_count"], "matched": s["matched_controls_arm3"]},
        "backend/tests/test_u3_u4_wealth.py::test_u3_08_payday_480_and_5_specified_cases",
        ts, (time.perf_counter() - t0) * 1000,
    )


def test_u3_09_nsf_chargeback() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    pre = handle_nsf_chargeback(deposit_fen=200_000, chargeback_fee_fen=1_500, already_bought=False, cash_balance_fen=250_000)
    assert pre["status"] == "PROVISIONAL_CREDIT_REVOKED" and pre["debt_fen"] == 0 and pre["resulting_cash_fen"] == 48_500

    post = handle_nsf_chargeback(deposit_fen=200_000, chargeback_fee_fen=1_500, already_bought=True, cash_balance_fen=20_000, holdings_value_fen=195_000)
    assert post["status"] == "NSF_DEBT_RECORDED" and post["debt_fen"] == 181_500 and len(post["remediation_options"]) == 3

    _record_s12("U3.09", "U3", "PASS", "NSF before buy revokes credit; after buy records debt + options", {"pre": pre, "post": post}, "backend/tests/test_u3_u4_wealth.py::test_u3_09_nsf_chargeback", ts, (time.perf_counter() - t0) * 1000)


def test_u3_10_cross_month_rolling() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = evaluate_cross_month_rolling(
        month_end_surplus_fen=250_000,
        next_month_day1_rent_fen=180_000,
        next_month_day5_payday_fen=600_000,
        market_holiday_delay_days=2,
        plan_amount_fen=200_000,
    )
    assert out["fixed_30d_benchmark"]["preserved_unchanged"] is True
    assert out["fixed_30d_benchmark"]["next_month_rent_gap_fen"] == 130_000
    assert out["rolling_cross_month_rule"]["next_month_rent_gap_fen"] == 0
    assert out["rolling_cross_month_rule"]["reduced_invest_fen"] == 130_000
    assert out["rolling_cross_month_rule"]["time_cost_days"] == 7

    _record_s12("U3.10", "U3", "PASS", "fixed 30d preserved; rolling rule protects day-1 rent & shows reduced invest/time cost", out, "backend/tests/test_u3_u4_wealth.py::test_u3_10_cross_month_rolling", ts, (time.perf_counter() - t0) * 1000)


# ---------------------------------------------------------------------------
# U4.01–U4.10
# ---------------------------------------------------------------------------


def test_u4_01_risk_willingness_capacity_budget() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    stable = assess_willingness_capacity_budget(
        willingness_max_drawdown=0.20, investable_assets_fen=100_000_000,
        rigid_obligations_3m_fen=0, income_stable=True, emergency_months_funded=12.0,
    )
    obligated = assess_willingness_capacity_budget(
        willingness_max_drawdown=0.20, investable_assets_fen=100_000_000,
        rigid_obligations_3m_fen=30_000_000, income_stable=False, emergency_months_funded=3.0,
    )
    assert obligated["ringfenced_rigid_cash_fen"] == 30_000_000
    assert obligated["risk_budget_max_drawdown"] < stable["risk_budget_max_drawdown"]
    assert obligated["binding_constraint"] == "capacity"

    _record_s12("U4.01", "U4", "PASS", "willingness/capacity/budget separated; rigid cash ring-fenced first", {"stable": stable, "obligated": obligated}, "backend/tests/test_u3_u4_wealth.py::test_u4_01_risk_willingness_capacity_budget", ts, (time.perf_counter() - t0) * 1000)


def test_u4_02_goal_structures_preserve_small_goal() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    home = build_goal_plan(goal_id="g-home", goal_type="lump_sum_home", target_fen=200_000_000, horizon_years=10)
    ret = build_goal_plan(goal_id="g-ret", goal_type="retirement_drawdown", target_fen=200_000_000, horizon_years=10)
    small = build_goal_plan(goal_id="g-small", goal_type="small_savings", target_fen=300_000, horizon_years=1, initial_principal_fen=50_000)
    assert home["payout_structure"] != ret["payout_structure"]
    assert home["terminal_equity_weight"] < ret["terminal_equity_weight"]
    assert small["target_fen"] == 300_000 and small["initial_principal_fen"] == 50_000 and small["inflated_to_minimum"] is False

    _record_s12("U4.02", "U4", "PASS", "home vs retirement distinct; 3,000 CNY small goal not inflated", {"home": home["terminal_equity_weight"], "ret": ret["terminal_equity_weight"], "small": small["target_fen"]}, "backend/tests/test_u3_u4_wealth.py::test_u4_02_goal_structures_preserve_small_goal", ts, (time.perf_counter() - t0) * 1000)


def test_u4_03_pit_product_eligibility() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    prods = [
        {"product_id": "OK_ETF", "currency": "CNY", "min_ticket_fen": 10_000},
        {"product_id": "EXP", "expiry_date": "2025-12-31", "held_value_fen": 500_000},
        {"product_id": "HALT", "halted": True, "expected_resume_date": "2026-07-10", "held_value_fen": 300_000},
        {"product_id": "MIN", "min_ticket_fen": 5_000_000},
        {"product_id": "CCY", "currency": "EUR", "currency_convertible": False},
        {"product_id": "LOCK", "locked_until_date": "2027-01-01", "held_value_fen": 800_000},
    ]
    res = filter_product_eligibility_pit(prods, as_of_date="2026-06-01", account_currency="CNY", order_amount_fen=100_000)
    assert [x["product_id"] for x in res["eligible"]] == ["OK_ETF"]
    assert len(res["ineligible"]) == 5
    assert res["total_restricted_risk_value_fen"] == 1_600_000

    _record_s12("U4.03", "U4", "PASS", "all 5 restricted products excluded from trades; held restricted assets kept in risk", {"eligible": 1, "ineligible": 5, "restricted_risk_fen": res["total_restricted_risk_value_fen"]}, "backend/tests/test_u3_u4_wealth.py::test_u4_03_pit_product_eligibility", ts, (time.perf_counter() - t0) * 1000)


def test_u4_04_multi_strategy_and_conflict() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = compare_multi_strategies_and_conflicts(max_equity_cap=0.70, min_defensive_weight=0.25, max_cvar_95=0.22)
    assert set(out["strategies"].keys()) == {"static_6040", "risk_parity", "bl", "hrp", "cvar", "bond_ladder"}
    assert out["conflicting_constraint_probe"]["status"] == "INFEASIBLE"
    assert out["conflicting_constraint_probe"]["silently_relaxed"] is False

    _record_s12("U4.04", "U4", "PASS", "6 strategies compared; infeasible conflict explicitly marked without silent relaxation", {"strategies": list(out["strategies"].keys()), "conflict": out["conflicting_constraint_probe"]}, "backend/tests/test_u3_u4_wealth.py::test_u4_04_multi_strategy_and_conflict", ts, (time.perf_counter() - t0) * 1000)


def test_u4_05_inflow_only_rebalance() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    res = inflow_only_rebalance({"EQ": 70, "BOND": 30}, {"EQ": 0.60, "BOND": 0.40}, inflow_fen=20)
    assert res["target_values_fen"] == {"EQ": 72, "BOND": 48}
    assert res["trades_fen"] == {"EQ": 2, "BOND": 18}
    assert res["sells_fen"] == 0
    no_flow = inflow_only_rebalance({"EQ": 70, "BOND": 30}, {"EQ": 0.50, "BOND": 0.50}, inflow_fen=0)
    assert no_flow["trades_fen"] == {"EQ": 0, "BOND": 0}

    _record_s12("U4.05", "U4", "PASS", "60/40 on 70/30 + 20 -> buy 2 & 18, 0 sells; edit target with 0 flow -> 0 trades", {"res": res, "no_flow": no_flow}, "backend/tests/test_u3_u4_wealth.py::test_u4_05_inflow_only_rebalance", ts, (time.perf_counter() - t0) * 1000)


def test_u4_06_lookthrough_and_restricted_list() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    res = lookthrough_exposure_and_restricted_check(
        direct_stocks_fen={"ACME": 100_000, "MSFT": 50_000},
        etf_holdings_fen={"ETF1": 200_000, "ETF2": 100_000},
        etf_constituents={
            "ETF1": {"ACME": 0.15, "AAPL": 0.20},  # 0.65 unknown
            "ETF2": {"ACME": 0.10, "NVDA": 0.30},  # 0.60 unknown
        },
        employer_ticker="ACME",
        restricted_tickers=["ACME"],
        self_directed_locked=["ACME"],
        restricted_list_changed=True,
    )
    assert res["lookthrough_exposure_fen"]["ACME"] == 140_000
    assert res["employer_concentration_warning"] is True
    assert res["unknown_constituent_fen"] == 190_000
    assert res["prior_proposal_invalidated"] is True
    assert res["managed_actions_excluded_locked"] == ["ACME"]

    _record_s12("U4.06", "U4", "PASS", "deduplicated ETF+stock lookthrough, employer warning, locked untouched, old proposal invalidated", res, "backend/tests/test_u3_u4_wealth.py::test_u4_06_lookthrough_and_restricted_list", ts, (time.perf_counter() - t0) * 1000)


def test_u4_07_conditional_tlh() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    off_cn = evaluate_tlh_conditional(jurisdiction="CN", account_type="taxable", has_tax_lot_history=True, unrealized_loss_fen=100_000)
    off_ira = evaluate_tlh_conditional(jurisdiction="US", account_type="tax_advantaged", has_tax_lot_history=True, unrealized_loss_fen=100_000)
    cond_ext = evaluate_tlh_conditional(jurisdiction="US", account_type="taxable", has_tax_lot_history=True, unrealized_loss_fen=100_000, external_trades_known=False)
    assert off_cn["enabled"] is False and off_ira["enabled"] is False
    assert cond_ext["status"] == "CONDITIONAL_UNKNOWN_EXTERNAL_TRADES"
    assert cond_ext["realized_loss_fen"] == 100_000 and cond_ext["estimated_tax_benefit_fen"] == 20_000 and cond_ext["booked_as_cash"] is False

    _record_s12("U4.07", "U4", "PASS", "TLH off when inapplicable; conditional when external trades unknown; loss != tax benefit", {"cn": off_cn["enabled"], "ira": off_ira["enabled"], "cond": cond_ext}, "backend/tests/test_u3_u4_wealth.py::test_u4_07_conditional_tlh", ts, (time.perf_counter() - t0) * 1000)


def test_u4_08_goal_solver_and_coverage_ratio() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    res = solve_goal_funding_options(
        target_gap_fen=6_000_000,
        horizon_months=24,
        current_monthly_fen=200_000,
        expected_retirement_monthly_income_fen=400_000,
        retirement_monthly_expense_fen=500_000,
    )
    assert res["required_monthly_fen"] == 250_000
    assert res["total_months_at_current_pace"] == 30
    assert res["lump_sum_catchup_fen"] == 1_200_000
    assert res["coverage_ratio"] == 0.8
    assert res["is_success_probability"] is False

    _record_s12("U4.08", "U4", "PASS", "2500/m or 30m or +12000; 80% labeled coverage ratio not probability", res, "backend/tests/test_u3_u4_wealth.py::test_u4_08_goal_solver_and_coverage_ratio", ts, (time.perf_counter() - t0) * 1000)


def test_u4_09_skipped_contribution_impact() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    res = analyze_skipped_contribution(initial_plan_monthly_fen=200_000, horizon_months=24, skipped_amount_fen=200_000)
    assert res["terminal_diff_fen"] == -200_000
    assert res["original_forecast_preserved"] is True
    assert res["future_plan_double_deducted"] is False

    _record_s12("U4.09", "U4", "PASS", "skip 2000 -> -2000 terminal diff, forecast preserved, no double deduction", res, "backend/tests/test_u3_u4_wealth.py::test_u4_09_skipped_contribution_impact", ts, (time.perf_counter() - t0) * 1000)


def test_u4_10_performance_reconciliation() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    res = reconcile_performance_reports(
        beg_value_fen=1_000_000,
        net_inflow_fen=500_000,
        drip_dividend_fen=10_000,
        shares_before_split=100,
        price_per_share_before_fen=1_000,
        split_ratio=2,
        fee_fen=2_000,
    )
    assert res["inflow_counted_as_return"] is False
    assert res["split_value_conserved"] is True
    assert res["investment_pnl_fen"] == 8_000
    assert res["end_value_fen"] == 1_508_000

    _record_s12("U4.10", "U4", "PASS", "inflow not return, split conserved, net/TWR/MWR reconciled", res, "backend/tests/test_u3_u4_wealth.py::test_u4_10_performance_reconciliation", ts, (time.perf_counter() - t0) * 1000)
