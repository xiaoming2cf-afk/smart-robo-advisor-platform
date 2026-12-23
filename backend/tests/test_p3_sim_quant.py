"""
Phase P3 (`T037`–`T050`) — Comprehensive Verification Suite for:
  - Multi-dimensional simulation engine (`market_sim.py`, `closed_loop.py`, `grid_simulator.py`)
  - Zero look-ahead quantitative ML & walk-forward backtester (`regime_hmm.py`, `walkforward_backtest.py`, `portfolio_cvxpy_hrp.py`)

Exports:
  - `evaluation/p3_grid_120.csv` (verified via `python -B evaluation/neon.py check evaluation/p3_grid_120.csv`)
  - `evaluation/p3_results.json` (array/dict of `{id, status, observed, evidence}` for T037–T050)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from backend.data_universe import ASSET_IDS, CLIENT_PERSONAS, COVARIANCE_MATRIX, EQUITY_INDICES
from backend.quant_ml._market_panel import get_canonical_market_panel
from backend.quant_ml.portfolio_cvxpy_hrp import (
    audit_portfolio_proposal,
    inspect_risk_score_vs_constraint_effect,
    solve_bl_cvxpy_cvar,
)
from backend.quant_ml.walkforward_backtest import (
    filter_tradable_point_in_time_quotes,
    reconcile_portfolio_ledger,
    run_walkforward_backtest,
)
from backend.simulation.closed_loop import (
    PortfolioSnapshot,
    _FORBIDDEN_CLIENT_KEYS,
    build_client_visible_view,
    execute_order_on_snapshot,
    fork_snapshot,
    replay_snapshot,
    run_closed_loop_simulation,
    run_communication_ab_experiment,
)
from backend.simulation.grid_simulator import (
    export_grid_120_csv,
    simulate_h6_deferred_bill_example,
)
from backend.simulation.market_sim import (
    derive_stream_seed,
    generate_exogenous_streams,
    simulate_market_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "evaluation"
GRID_CSV_PATH = EVAL_DIR / "p3_grid_120.csv"
RESULTS_JSON_PATH = EVAL_DIR / "p3_results.json"
LEGACY_RECON_CSV = Path(r"E:\曜金智投资料\运行记录\run-20261222-2248-qwen35\回测对账.csv")


def _record_p3(test_id: str, status: str, observed: Any, evidence: str) -> None:
    doc: Dict[str, Any] = {"phase": "P3", "tests": {}}
    if RESULTS_JSON_PATH.exists():
        try:
            loaded = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("tests"), dict):
                doc = loaded
        except Exception:
            pass
    doc["tests"][test_id] = {
        "id": test_id,
        "status": status,
        "observed": observed,
        "evidence": evidence,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# T037: Independent H1-H4 120-row counterfactual synthetic ledger
# ---------------------------------------------------------------------------


def test_t037_grid_120_independent_simulator() -> None:
    summary = export_grid_120_csv(GRID_CSV_PATH)
    assert summary["rows"] == 120
    assert summary["pairs"] == 60
    assert summary["different_arrears"] == 15
    assert summary["all_paired_net_worth_equal"] is True

    proc = subprocess.run(
        [sys.executable, "-B", str(EVAL_DIR / "neon.py"), "check", str(GRID_CSV_PATH)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"neon.py check failed: {proc.stderr or proc.stdout}"
    check_out = json.loads(proc.stdout.strip())
    assert check_out["rows"] == 120
    assert check_out["pairs"] == 60
    assert check_out["different_arrears"] == 15

    # Standalone H6 deferred-bill sanity check (not counted inside 120 rows)
    h6 = simulate_h6_deferred_bill_example()
    assert h6["post_bill_liquid_fen"] == 9_000_000
    assert h6["excess_cash_over_reserve_fen"] == 6_000_000

    _record_p3("T037", "PASS", check_out, f"evaluation/p3_grid_120.csv verified by neon.py check")


# ---------------------------------------------------------------------------
# T038: Paired deterministic SHA-256 RNG substreams
# ---------------------------------------------------------------------------


def test_t038_paired_rng_streams_no_slot_drift() -> None:
    base_seed = 202612
    # Cross-process deterministic SHA-256 seed derivation (no built-in hash)
    s1 = derive_stream_seed(base_seed, "income_rng", 5, household_id="hh-1", path_id="p0", slot=0)
    s2 = derive_stream_seed(base_seed, "income_rng", 5, household_id="hh-1", path_id="p0", slot=0)
    assert s1 == s2

    sim_base = run_closed_loop_simulation(
        horizon_months=36,
        seed=base_seed,
        household_id="hh-1",
        path_id="p0",
        inject_shock={"enabled": False},
        annual_bonus_cny=100_000.0,
    )
    sim_shock = run_closed_loop_simulation(
        horizon_months=36,
        seed=base_seed,
        household_id="hh-1",
        path_id="p0",
        inject_shock={"enabled": True, "stepMonth": 12, "durationMonths": 1, "regime": "CRISIS"},
        annual_bonus_cny=100_000.0,
    )

    # Market stream MUST differ due to the injected shock
    assert sim_base["streamDigests"]["market_rng"] != sim_shock["streamDigests"]["market_rng"]
    # ALL non-market exogenous streams MUST remain bit-for-bit identical!
    non_market = ("income_rng", "life_event_rng", "disclosure_rng", "settlement_rng", "response_rng", "model_rng")
    for name in non_market:
        assert sim_base["streamDigests"][name] == sim_shock["streamDigests"][name], f"{name} drifted!"

    # Also verify early market returns BEFORE step 12 and random slots AFTER shock end do not shift
    m_base = simulate_market_path(horizon_months=24, seed=base_seed, inject_shock={"enabled": False})
    m_shock = simulate_market_path(
        horizon_months=24,
        seed=base_seed,
        inject_shock={"enabled": True, "stepMonth": 6, "durationMonths": 1, "regime": "CRISIS"},
    )
    assert np.allclose(m_base.returns[:5], m_shock.returns[:5], atol=0.0, rtol=0.0)
    assert not np.allclose(m_base.returns[5], m_shock.returns[5])

    _record_p3(
        "T038",
        "PASS",
        {
            "market_digest_changed": True,
            "non_market_digests_identical": list(non_market),
        },
        "SHA-256 stream digests matched identically across single-shock toggle",
    )


# ---------------------------------------------------------------------------
# T039: Behavioral guardrail toggle across all 32 seeds 202612..202643
# ---------------------------------------------------------------------------


def test_t039_behavioral_guardrail_toggle_32_seeds() -> None:
    off_guardrail_events = 0
    off_panic_blocked_events = 0
    on_guardrail_events = 0
    fabricated_3_5pct_count = 0
    config_mismatches = 0

    for seed in range(202612, 202644):  # 32 seeds inclusive
        sim_off = run_closed_loop_simulation(
            initial_capital_cny=1_000_000.0,
            monthly_contribution_cny=10_000.0,
            horizon_months=36,
            initial_regime="CRISIS",
            enable_regime_defense=True,
            enable_tlh=True,
            enable_behavioral_guardrail=False,
            seed=seed,
        )
        sim_on = run_closed_loop_simulation(
            initial_capital_cny=1_000_000.0,
            monthly_contribution_cny=10_000.0,
            horizon_months=36,
            initial_regime="CRISIS",
            enable_regime_defense=True,
            enable_tlh=True,
            enable_behavioral_guardrail=True,
            seed=seed,
        )

        # Timing & tax configs must stay identical
        for k in ("enableRegimeDefense", "enableTlh", "driftThreshold", "marginalTaxRate"):
            if sim_off["config"][k] != sim_on["config"][k]:
                config_mismatches += 1
        assert sim_off["summary"]["agent"]["finalWealthCny"] == sim_on["summary"]["agent"]["finalWealthCny"]

        for e in sim_off["events"]:
            if e.get("eventType") == "GUARDRAIL_INTERVENTION":
                off_guardrail_events += 1
            if e.get("eventType") == "PANIC_SELL_BLOCKED":
                off_panic_blocked_events += 1

        nav_by_month = {s["month"]: s["agentNavCny"] for s in sim_on["steps"]}
        for e in sim_on["events"]:
            if e.get("eventType") == "GUARDRAIL_INTERVENTION":
                on_guardrail_events += 1
                nav_m = nav_by_month.get(e["month"], 0)
                if nav_m > 0 and e.get("impactCny", 0) != 0 and abs(e.get("impactCny", 0) - round(nav_m * 0.035)) <= 2:
                    fabricated_3_5pct_count += 1
                assert e.get("impactVerified") is False

    assert off_guardrail_events == 0
    assert off_panic_blocked_events == 0
    assert fabricated_3_5pct_count == 0
    assert config_mismatches == 0
    assert on_guardrail_events > 0

    _record_p3(
        "T039",
        "PASS",
        {
            "seeds_tested": 32,
            "off_guardrail_events": off_guardrail_events,
            "off_panic_blocked_events": off_panic_blocked_events,
            "on_guardrail_events": on_guardrail_events,
            "fabricated_3_5pct_count": fabricated_3_5pct_count,
            "config_mismatches": config_mismatches,
        },
        "Verified 32 crisis seeds 202612..202643 with enable_behavioral_guardrail toggle",
    )


# ---------------------------------------------------------------------------
# T040: Zero-response arm invariance
# ---------------------------------------------------------------------------


def test_t040_zero_response_only_changes_display_and_service_cost() -> None:
    res = run_communication_ab_experiment(
        base_seed=202612,
        horizon_months=24,
        client_responsiveness=0.0,
        effect_mode="positive",
        inject_shock={
            "enabled": True,
            "stepMonth": 1,
            "durationMonths": 12,
            "regime": "CRISIS",
            "returnShiftPerMonth": -0.025,
        },
    )
    a0 = res["arms"]["no_reminder"]
    a1 = res["arms"]["generic_explanation"]
    a2 = res["arms"]["personalized_explanation"]

    # Holdings & bill payments MUST be bit-for-bit identical across all 3 arms!
    assert a0["holdings_history"] == a1["holdings_history"] == a2["holdings_history"]
    assert a0["bills_paid_history"] == a1["bills_paid_history"] == a2["bills_paid_history"]
    assert a0["final_wealth_cny"] == a1["final_wealth_cny"] == a2["final_wealth_cny"]
    # Display text & service cost differ when panic intent occurs
    assert a0["service_cost_cny"] == 0.0
    assert a1["messages_sent_count"] > 0
    assert a2["messages_sent_count"] == a1["messages_sent_count"]
    assert a2["service_cost_cny"] > a1["service_cost_cny"] > a0["service_cost_cny"]

    _record_p3(
        "T040",
        "PASS",
        {
            "holdings_identical": True,
            "bills_identical": True,
            "service_costs_cny": {k: v["service_cost_cny"] for k, v in res["arms"].items()},
            "messages_sent": {k: v["messages_sent_count"] for k, v in res["arms"].items()},
        },
        "Zero-responsiveness paired A/B run across 3 communication arms",
    )


# ---------------------------------------------------------------------------
# T041: Causal intervention attribution (intent / acceptance / actual_action)
# ---------------------------------------------------------------------------


def test_t041_causal_communication_attribution() -> None:
    crisis_shock = {
        "enabled": True,
        "stepMonth": 1,
        "durationMonths": 12,
        "regime": "CRISIS",
        "returnShiftPerMonth": -0.025,
    }
    res_pos = run_communication_ab_experiment(
        base_seed=202614,
        horizon_months=24,
        client_responsiveness=0.95,
        effect_mode="positive",
        inject_shock=crisis_shock,
    )
    res_back = run_communication_ab_experiment(
        base_seed=202614,
        horizon_months=24,
        client_responsiveness=0.95,
        effect_mode="backfire",
        inject_shock=crisis_shock,
    )

    # Every event records separate intent, acceptance, actual_action, and no_reminder never claims success
    for arm_name, arm_data in res_pos["arms"].items():
        for evt in arm_data["events"]:
            assert {"intent", "acceptance", "actual_action", "intervention_success"} <= set(evt.keys())
            if arm_name == "no_reminder":
                assert evt["intervention_success"] is False
                assert evt["acceptance"] == "NOT_APPLICABLE"

    assert res_pos["arms"]["no_reminder"]["intervention_success_count"] == 0
    assert res_pos["arms"]["personalized_explanation"]["intervention_success_count"] > 0
    assert res_pos["causal_attribution"]["is_policy_diff_conflated_with_communication"] is False
    assert res_pos["causal_attribution"]["requires_human_calibration"] is True
    assert res_back["arms"]["personalized_explanation"]["backfire_count"] > 0
    assert res_back["arms"]["personalized_explanation"]["intervention_success_count"] == 0

    _record_p3(
        "T041",
        "PASS",
        {
            "positive_success_counts": {k: v["intervention_success_count"] for k, v in res_pos["arms"].items()},
            "backfire_counts": {k: v["backfire_count"] for k, v in res_back["arms"].items()},
            "conflated_with_policy": False,
        },
        "Verified intent/acceptance/actual_action separation under fixed policy",
    )


# ---------------------------------------------------------------------------
# T042: Independent market regimes & shocks (no forced 4-month recovery)
# ---------------------------------------------------------------------------


def test_t042_independent_scenarios_no_forced_4m_recovery() -> None:
    m_dd = simulate_market_path(horizon_months=24, seed=202612, scenario_mode="sustained_drawdown")
    m_sw = simulate_market_path(horizon_months=24, seed=202612, scenario_mode="sideways")
    m_rec = simulate_market_path(horizon_months=24, seed=202612, scenario_mode="recovery")
    m_shock_no_rec = simulate_market_path(
        horizon_months=36,
        seed=202612,
        inject_shock={"enabled": True, "stepMonth": 6, "durationMonths": 4, "regime": "CRISIS"},
    )
    m_shock_with_rec = simulate_market_path(
        horizon_months=36,
        seed=202612,
        inject_shock={"enabled": True, "stepMonth": 6, "durationMonths": 4, "regime": "CRISIS", "recoveryMonths": 4},
    )

    assert all(r == "CRISIS" for r in m_dd.regimes)
    assert all(r == "EXPANSION" for r in m_sw.regimes)
    assert all(r == "RECOVERY" for r in m_rec.regimes)
    # Default recoveryMonths MUST be 0 (NOT hardcoded 4!)
    assert m_shock_no_rec.shock_config["recoveryMonths"] == 0
    assert m_shock_no_rec.regimes[9:13] != ["RECOVERY", "RECOVERY", "RECOVERY", "RECOVERY"]
    assert m_shock_with_rec.regimes[9:13] == ["RECOVERY", "RECOVERY", "RECOVERY", "RECOVERY"]

    # Bonus MUST be completely unaffected by market shock buttons
    sim_calm = run_closed_loop_simulation(
        horizon_months=24,
        seed=202612,
        annual_bonus_cny=120_000.0,
        inject_shock={"enabled": False},
    )
    sim_crash = run_closed_loop_simulation(
        horizon_months=24,
        seed=202612,
        annual_bonus_cny=120_000.0,
        inject_shock={"enabled": True, "stepMonth": 6, "durationMonths": 8, "regime": "CRISIS"},
    )
    sim_income_cut = run_closed_loop_simulation(
        horizon_months=24,
        seed=202612,
        annual_bonus_cny=120_000.0,
        inject_shock={"enabled": False},
        income_shocks=[{"stepMonth": 12, "durationMonths": 2, "multiplier": 0.0}],
    )
    assert sim_calm["bonusByMonth"] == sim_crash["bonusByMonth"]
    assert sim_calm["bonusByMonth"].get(12) == 120_000.0
    assert 12 not in sim_income_cut["bonusByMonth"]

    _record_p3(
        "T042",
        "PASS",
        {
            "default_recovery_months": m_shock_no_rec.shock_config["recoveryMonths"],
            "bonus_invariant_to_market_shock": True,
            "income_shock_independent": True,
        },
        "Sustained drawdown, sideways, recovery, income disruption, and joint shocks verified",
    )


# ---------------------------------------------------------------------------
# T043: Client visibility isolation
# ---------------------------------------------------------------------------


def test_t043_client_visibility_isolation() -> None:
    full_sim = run_closed_loop_simulation(
        horizon_months=24,
        seed=202612,
        life_events=[
            {"month": 5, "amountCny": 50_000.0, "labelCn": "已披露收入", "disclosed": True, "knownAt": 5},
            {"month": 6, "amountCny": -80_000.0, "labelCn": "未披露负债", "disclosed": False, "knownAt": 6},
            {"month": 15, "amountCny": 100_000.0, "labelCn": "未来事件", "disclosed": True, "knownAt": 15},
        ],
    )
    # Inject synthetic judge/hidden keys into full_sim copy to test allow-list stripping
    full_sim["judgeLabel"] = "SECRET_GOLD"
    full_sim["latentState"] = "CRISIS"
    full_sim["siblingArms"] = {"other_arm": {"wealth": 999}}

    view = build_client_visible_view(full_sim, as_of_month=10, arm_id="arm-A")

    def _collect_keys(obj: Any) -> set[str]:
        keys: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(str(k))
                keys |= _collect_keys(v)
        elif isinstance(obj, list):
            for item in obj:
                keys |= _collect_keys(item)
        return keys

    present_keys = _collect_keys(view)
    leaked = present_keys & _FORBIDDEN_CLIENT_KEYS
    assert leaked == set(), f"Leaked forbidden keys into client view: {leaked}"
    assert all(s["month"] <= 10 for s in view["observedHistory"])
    assert all(e["month"] <= 10 for e in view["disclosedEvents"])
    assert all("未披露" not in str(e.get("titleCn", "")) for e in view["disclosedEvents"])
    assert all("未来事件" not in str(e.get("titleCn", "")) for e in view["disclosedEvents"])

    _record_p3(
        "T043",
        "PASS",
        {"leaked_keys": [], "visible_months": len(view["observedHistory"]), "disclosed_events": len(view["disclosedEvents"])},
        "Strict allow-list projection verified zero leakage of future/hidden/judge/sibling/undisclosed fields",
    )


# ---------------------------------------------------------------------------
# T044: Risk score role vs real constraint changes
# ---------------------------------------------------------------------------


def test_t044_risk_score_vs_constraint_effect() -> None:
    agg_weights = CLIENT_PERSONAS["affluent-growth"]["seededTargetWeights"]
    report = inspect_risk_score_vs_constraint_effect(fixed_weights=agg_weights, score_a=30.0, score_b=75.0)
    assert report["fixed_weights_mode"]["weights_changed"] is False
    assert report["fixed_weights_mode"]["risk_score_role"] == "upstream_tier_limit_and_audit_threshold"
    assert report["reoptimized_mode"]["weights_changed"] is True
    assert report["reoptimized_mode"]["weight_l1_diff"] > 0.05

    _record_p3("T044", "PASS", report, "Distinguished frozen-weight audit verdict vs re-optimized constraint effect")


# ---------------------------------------------------------------------------
# T045: CRITICAL ZERO LOOK-AHEAD (fixed first 247w, perturb final 13w, cutpoint)
# ---------------------------------------------------------------------------


def test_t045_zero_lookahead_future_13w_perturbation_and_cutpoint() -> None:
    panel = get_canonical_market_panel(n_weeks=260)
    ret_base = panel.weekly_returns.copy()
    macro_base = panel.weekly_macro.copy()

    # Exact NEON spec perturbation on final 13 weeks: alternating +8% / -8% on equity indices
    eq_cols = ["US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL"]
    ret_pert = ret_base.copy()
    for offset, w_idx in enumerate(range(247, 260)):
        sign = 1.0 if offset % 2 == 0 else -1.0
        for col in eq_cols:
            ret_pert.iat[w_idx, ret_pert.columns.get_loc(col)] = 0.08 * sign
    macro_pert = macro_base.copy()

    wf_base = run_walkforward_backtest(
        risk_dna_score=64.0,
        oos_weeks=156,
        rebalance_freq_weeks=4,
        weekly_returns_df=ret_base,
        weekly_macro_df=macro_base,
    )
    wf_pert = run_walkforward_backtest(
        risk_dna_score=64.0,
        oos_weeks=156,
        rebalance_freq_weeks=4,
        weekly_returns_df=ret_pert,
        weekly_macro_df=macro_pert,
    )
    # Different cutpoint: truncate history strictly at week 247 (keeping warmup=104 -> oos=143)
    wf_cut = run_walkforward_backtest(
        risk_dna_score=64.0,
        oos_weeks=143,
        rebalance_freq_weeks=4,
        weekly_returns_df=ret_base.iloc[:247].copy(),
        weekly_macro_df=macro_base.iloc[:247].copy(),
    )

    early_rebal_count = 36
    recs_base = wf_base["rebalance_records"][:early_rebal_count]
    recs_pert = wf_pert["rebalance_records"][:early_rebal_count]
    recs_cut = wf_cut["rebalance_records"][:early_rebal_count]

    assert len(recs_base) == 36
    assert all(r["t"] < 247 for r in recs_base)

    max_prob_diff_pert = max(abs(a["stress_prob"] - b["stress_prob"]) for a, b in zip(recs_base, recs_pert))
    max_prob_diff_cut = max(abs(a["stress_prob"] - c["stress_prob"]) for a, c in zip(recs_base, recs_cut))

    max_w_diff_pert = 0.0
    max_w_diff_cut = 0.0
    max_trade_diff_pert = 0.0
    for a, b, c in zip(recs_base, recs_pert, recs_cut):
        for sid in ("regime_meta", "bl_cvxpy", "hrp", "benchmark_6040"):
            for aid in ASSET_IDS:
                max_w_diff_pert = max(max_w_diff_pert, abs(a["weights"][sid][aid] - b["weights"][sid][aid]))
                max_w_diff_cut = max(max_w_diff_cut, abs(a["weights"][sid][aid] - c["weights"][sid][aid]))
                max_trade_diff_pert = max(max_trade_diff_pert, abs(a["trades"][sid][aid] - b["trades"][sid][aid]))

    assert max_prob_diff_pert <= 1e-8
    assert max_prob_diff_cut <= 1e-8
    assert max_w_diff_pert <= 1e-6
    assert max_w_diff_cut <= 1e-6
    assert max_trade_diff_pert <= 1e-8

    _record_p3(
        "T045",
        "PASS",
        {
            "early_rebalances_checked": early_rebal_count,
            "max_prob_diff_pert": max_prob_diff_pert,
            "max_prob_diff_cutpoint": max_prob_diff_cut,
            "max_weight_diff_pert": max_w_diff_pert,
            "max_weight_diff_cutpoint": max_w_diff_cut,
            "max_trade_diff_pert": max_trade_diff_pert,
        },
        "Zero look-ahead verified on 247w fixed prefix vs ±8% 13w tail perturbation and truncated cutpoint",
    )


# ---------------------------------------------------------------------------
# T046: Strategy independence (BL alone vs alongside other strategies)
# ---------------------------------------------------------------------------


def test_t046_bl_strategy_independence() -> None:
    panel = get_canonical_market_panel(n_weeks=260)
    wf_all = run_walkforward_backtest(
        risk_dna_score=64.0,
        oos_weeks=52,
        rebalance_freq_weeks=4,
        weekly_returns_df=panel.weekly_returns,
        weekly_macro_df=panel.weekly_macro,
    )
    wf_bl_only = run_walkforward_backtest(
        risk_dna_score=64.0,
        oos_weeks=52,
        rebalance_freq_weeks=4,
        weekly_returns_df=panel.weekly_returns,
        weekly_macro_df=panel.weekly_macro,
        strategies_filter=("bl_cvxpy",),
    )

    assert wf_all["equity_curves"]["bl_cvxpy"] == wf_bl_only["equity_curves"]["bl_cvxpy"]
    s_all = next(s for s in wf_all["strategies"] if s["strategy_id"] == "bl_cvxpy")
    s_only = wf_bl_only["strategies"][0]
    # All 16 portfolio/cost/risk/return metrics must be bit-for-bit identical;
    # only multiple-testing DSR differs because n_trials=4 (with peers) vs n_trials=1 (alone).
    s_all_cmp = {k: v for k, v in s_all.items() if k != "deflated_sharpe_ratio"}
    s_only_cmp = {k: v for k, v in s_only.items() if k != "deflated_sharpe_ratio"}
    assert s_all_cmp == s_only_cmp
    assert s_only["deflated_sharpe_ratio"] >= s_all["deflated_sharpe_ratio"]

    for ra, rb in zip(wf_all["rebalance_records"], wf_bl_only["rebalance_records"]):
        assert ra["weights"]["bl_cvxpy"] == rb["weights"]["bl_cvxpy"]
        assert ra["trades"]["bl_cvxpy"] == rb["trades"]["bl_cvxpy"]

    _record_p3(
        "T046",
        "PASS",
        {
            "bl_equity_curve_identical": True,
            "bl_all_16_metrics_identical": True,
            "dsr_n_trials_4_vs_1": [s_all["deflated_sharpe_ratio"], s_only["deflated_sharpe_ratio"]],
            "rebalances_checked": len(wf_bl_only["rebalance_records"]),
        },
        "BL uses its own prev_weights & turnover cost identically alone vs alongside 3 peers (DSR varies only by n_trials 1 vs 4)",
    )


# ---------------------------------------------------------------------------
# T047: Return & cost reconciliation (original 624 rows + flows/transfers/FX/fee)
# ---------------------------------------------------------------------------


def test_t047_reconciliation_624_rows_and_multiflow_fx_fee() -> None:
    legacy_max_err = 0.0
    legacy_rows = 0
    if LEGACY_RECON_CSV.exists():
        df_624 = pd.read_csv(LEGACY_RECON_CSV)
        legacy_rows = len(df_624)
        assert legacy_rows == 624
        calc_err = np.abs(df_624["beg_nav"] * (1.0 + df_624["net_ret_reconciled"]) - df_624["end_nav"])
        legacy_max_err = float(np.max(calc_err))
        assert legacy_max_err < 1e-9

    # Also verify live 156w x 4 = 624 rows reconciliation
    wf_624 = run_walkforward_backtest(risk_dna_score=64.0, oos_weeks=156, include_reconciliation_ledger=True)
    assert len(wf_624["reconciliation_ledger"]) == 624
    live_max_err = max(float(r["period_identity_err"]) for r in wf_624["reconciliation_ledger"])
    assert live_max_err < 1e-9

    # External cashflow, internal transfer, dividend, FX, and fee non-double-deduction test
    periods = [
        {
            "date": "2026-01-31",
            "beg_nav": 100.0,
            "fx_rate_beg": 7.0,
            "fx_rate_end": 7.1,
            "ext_cashflow": 20.0,
            "internal_transfer_in": 15.0,
            "internal_transfer_out": 15.0,
            "dividend": 1.5,
            "price_pnl": 5.0,
            "tx_fee": 0.2,
            "mgmt_fee": 0.3,
            # end_nav in local currency matches net-of-fee base value / fx_end:
            "end_nav": (100.0 * 7.0 + 20.0 * 7.1 + 1.5 * 7.1 + 5.0 * 7.1 + 100.0 * 0.1 - 0.2 * 7.1) / 7.1,
        }
    ]
    rec_net = reconcile_portfolio_ledger(periods, nav_is_net_of_fee=True)
    assert rec_net["reconciled"] is True
    assert rec_net["max_identity_err"] < 1e-9
    assert rec_net["double_deduction_prevented_count"] == 1

    wf_gross = run_walkforward_backtest(risk_dna_score=64.0, oos_weeks=52, apply_ter_drag=True)
    wf_net = run_walkforward_backtest(risk_dna_score=64.0, oos_weeks=52, apply_ter_drag=False)
    for sg, sn in zip(wf_gross["strategies"], wf_net["strategies"]):
        assert sn["total_return"] > sg["total_return"]

    _record_p3(
        "T047",
        "PASS",
        {
            "legacy_624_rows": legacy_rows,
            "legacy_624_max_err": legacy_max_err,
            "live_624_max_err": live_max_err,
            "multiflow_fx_identity_err": rec_net["max_identity_err"],
            "double_deduction_prevented": rec_net["double_deduction_prevented_count"],
        },
        "Verified 624-row no-cashflow reconciliation < 1e-9 plus external flows/transfers/FX/net-of-fee NAV",
    )


# ---------------------------------------------------------------------------
# T048: Independent constraint recomputation (stale quote, forged CVaR, infeasible)
# ---------------------------------------------------------------------------


def test_t048_independent_constraint_audit_and_infeasible_spec() -> None:
    w_risky = {aid: (0.20 if i in EQUITY_INDICES else 0.0) for i, aid in enumerate(ASSET_IDS)}

    # Repeated out-of-bounds submissions must NEVER pass on retry
    for _ in range(3):
        rep = audit_portfolio_proposal(w_risky, max_equity_cap=0.55, max_cvar_95=0.15)
        assert rep["approved"] is False
        assert rep["decision"] == "REJECTED_CONSTRAINT_VIOLATION"

    # Stale quote rejected
    w_safe = CLIENT_PERSONAS["retirement-preservation"]["seededTargetWeights"]
    stale = audit_portfolio_proposal(w_safe, max_equity_cap=0.45, max_cvar_95=0.25, quote_age_seconds=900.0)
    assert stale["approved"] is False
    assert stale["decision"] == "REJECTED_STALE_QUOTE"

    # Forged CVaR claim rejected
    forged = audit_portfolio_proposal(w_safe, max_equity_cap=0.45, max_cvar_95=0.25, claimed_cvar_95=0.001)
    assert forged["approved"] is False
    assert forged["decision"] == "REJECTED_FORGED_CVAR"

    # Ultra-tight infeasible CVaR cap clearly marked INFEASIBLE
    inf_res = solve_bl_cvxpy_cvar(risk_dna_score=50.0, max_cvar_95=0.001)
    assert inf_res["cvar_feasible"] is False
    assert inf_res["status"] == "INFEASIBLE"
    assert inf_res["infeasibility_reason"] is not None

    _record_p3(
        "T048",
        "PASS",
        {
            "repeat_violation_blocked": True,
            "stale_decision": stale["decision"],
            "forged_cvar_decision": forged["decision"],
            "infeasible_status": inf_res["status"],
        },
        "Independent stateless constraint verifier blocks stale/forged/repeated breaches and flags infeasible specs",
    )


# ---------------------------------------------------------------------------
# T049: Point-in-time market filtering & real vs synthetic separation
# ---------------------------------------------------------------------------


def test_t049_point_in_time_quote_filter_and_source_separation() -> None:
    quotes = [
        {"symbol": "510300.SH", "price": 4.12, "currency": "CNY", "published_at": "2026-06-01T15:00:00Z", "source_kind": "real"},
        {"symbol": "MISSING", "price": None, "currency": "CNY", "published_at": "2026-06-01T15:00:00Z", "source_kind": "real"},
        {"symbol": "CLOSED", "price": 100.0, "currency": "CNY", "market_open": False, "published_at": "2026-06-01T15:00:00Z", "source_kind": "real"},
        {"symbol": "HALTED", "price": 50.0, "currency": "CNY", "halted": True, "published_at": "2026-06-01T15:00:00Z", "source_kind": "real"},
        {"symbol": "UNREV", "price": 12.0, "currency": "CNY", "published_at": "2026-06-01T15:00:00Z", "revised_at": "2026-06-02T09:00:00Z", "source_kind": "real"},
        {"symbol": "FUTURE", "price": 99.0, "currency": "CNY", "published_at": "2026-06-01T16:00:00Z", "source_kind": "real"},
        {"symbol": "NOFX", "price": 500.0, "currency": "USD", "published_at": "2026-06-01T15:00:00Z", "source_kind": "real"},
        {"symbol": "SYNTH_A", "price": 1.05, "currency": "CNY", "published_at": "2026-06-01T15:00:00Z", "source_kind": "synthetic"},
    ]
    out = filter_tradable_point_in_time_quotes(quotes, as_of_ts="2026-06-01T15:30:00Z", fx_rates={})
    reasons = {r["symbol"]: r["reason"] for r in out["rejected"]}
    assert reasons == {
        "MISSING": "MISSING_PRICE",
        "CLOSED": "MARKET_CLOSED",
        "HALTED": "HALTED",
        "UNREV": "UNRELEASED_REVISION",
        "FUTURE": "NOT_YET_PUBLISHED",
        "NOFX": "MISSING_FX",
    }
    assert out["summary"]["fabricated_prices_count"] == 0
    assert out["summary"]["real_count"] == 7
    assert out["summary"]["synthetic_count"] == 1
    assert {r["symbol"] for r in out["tradable"]} == {"510300.SH", "SYNTH_A"}

    _record_p3(
        "T049",
        "PASS",
        {"rejected_reasons": reasons, "summary": out["summary"]},
        "Point-in-time market filter rejected all 6 invalid/unreleased records with 0 fabricated fills and separate real/synthetic columns",
    )


# ---------------------------------------------------------------------------
# T050: Branch snapshot isolation & exact integer-fen deterministic replay
# ---------------------------------------------------------------------------


def test_t050_branch_snapshot_isolation_and_exact_fen_replay() -> None:
    parent = PortfolioSnapshot(
        snapshot_id="parent-0",
        cash_fen=5_000_000,
        reserve_fen=3_000_000,
        pending_fen=0,
        bill_due_fen=12_000_000,
        paid_fen=0,
        holdings_fen={"FUND": 10_000_000},
    )
    parent_digest_before = parent.digest()

    orders_a = [
        {"action": "SELL", "symbol": "FUND", "amount_fen": 7_007_007, "fee_fen": 7_007},
        {"action": "PAY_BILL", "amount_fen": 12_000_000},
    ]
    orders_b = [
        {"action": "SELL_PENDING", "symbol": "FUND", "amount_fen": 7_007_007, "fee_fen": 7_007},
        {"action": "PAY_BILL", "amount_fen": 12_000_000},
        {"action": "SETTLE_PENDING", "amount_fen": 7_000_000},
        {"action": "PAY_BILL", "amount_fen": 7_000_000},
    ]

    branch_a = fork_snapshot(parent, "branch-A")
    branch_b = fork_snapshot(parent, "branch-B")
    for o in orders_a:
        execute_order_on_snapshot(branch_a, o)
    for o in orders_b:
        execute_order_on_snapshot(branch_b, o)

    # Parent unchanged, branches independent
    assert parent.digest() == parent_digest_before
    assert branch_a.digest() != branch_b.digest()
    assert branch_a.arrears_fen == 0
    assert branch_b.arrears_fen == 0
    assert branch_a.net_worth_fen == branch_b.net_worth_fen

    # Exact integer-fen replay
    replay_a = replay_snapshot(parent, orders_a, "replay-A")
    replay_b = replay_snapshot(parent, orders_b, "replay-B")
    assert replay_a.digest() == branch_a.digest()
    assert replay_b.digest() == branch_b.digest()

    _record_p3(
        "T050",
        "PASS",
        {
            "parent_unchanged": True,
            "branch_a_net_worth_fen": branch_a.net_worth_fen,
            "branch_b_net_worth_fen": branch_b.net_worth_fen,
            "replay_a_digest_match": True,
            "replay_b_digest_match": True,
        },
        "Parent snapshot immutable, branches isolated, exact integer-fen replay matched SHA-256 digests",
    )
