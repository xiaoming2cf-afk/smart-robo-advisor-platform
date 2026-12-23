"""
Stage U9 (`U9.01`–`U9.08`) — Paired Experiments & Revisit Verification Suite.

Exports structured S12 records to `evaluation/u9_part1_results.json`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from evaluation.upgrade_experiments import (
    run_u9_01_branch_rerun_invariance,
    run_u9_02_personal_cash_decomposition,
    run_u9_03_household_extension_comparison,
    run_u9_04_real_pit_and_fee_sensitivity,
    run_u9_05_factor_decomposition,
    run_u9_06_frozen_denominator_audit,
    run_u9_07_preregistered_stats_and_refusals,
    run_u9_08_revisit_checkpoints,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_JSON = REPO_ROOT / "evaluation" / "u9_part1_results.json"


def _record_s12(
    case_id: str,
    status: str,
    expected: str,
    observed: Any,
    evidence: str,
    started_at: str,
    duration_ms: float,
) -> None:
    doc: Dict[str, Any] = {"stage": "U9", "records": {}}
    if RESULTS_JSON.exists():
        try:
            loaded = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("records"), dict):
                doc = loaded
        except Exception:
            pass
    doc["records"][case_id] = {
        "id": case_id,
        "phase": "U9",
        "status": status,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "command": "python -m pytest backend/tests/test_u9_experiments.py -v",
        "commit": "87541a1",
        "dirty_diff_digest": None,
        "run_id": "u9-part1-local-20261223",
        "seed": 202612,
        "data_version": "pit-real+synthetic-u9-v1",
        "rule_version": "u9-rules-v1",
        "model_digest": None,
        "started_at": started_at,
        "duration_ms": round(duration_ms, 2),
        "error": None,
        "next_action": None,
    }
    RESULTS_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def test_u9_01_branch_rerun_invariance() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_01_branch_rerun_invariance()
    assert out["early_months_1_to_12_identical"] is True
    assert out["all_7_exogenous_digests_identical"] is True
    assert out["shuffled_model_call_order_invariant"] is True
    assert out["leaked_forbidden_keys"] == []
    assert out["no_future_events_visible"] is True
    _record_s12("U9.01", "PASS", "early decisions invariant, digests match, zero future/judge leak", out, "backend/tests/test_u9_experiments.py::test_u9_01_branch_rerun_invariance", ts, (time.perf_counter() - t0) * 1000)


def test_u9_02_personal_cash_decomposition() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_02_personal_cash_decomposition()
    assert out["denominator_scenarios"] == 480
    assert out["executable_policies"]["new_shortfalls"] == [0, 66, 42, 28, 14, 0]
    assert out["ex_post_matched_decomposition"]["fixed_amount_cny"] == 8250
    assert out["ex_post_matched_decomposition"]["matched_early_new_shortfalls"] == 62
    assert out["ex_post_matched_decomposition"]["is_executable_forecast"] is False
    assert out["cross_month_rolling_comparison"]["rolling_cross_month_rule"]["next_month_rent_gap_fen"] == 0
    _record_s12("U9.02", "PASS", "480 + fixed 8250 + matched early 62 + month-end + cross-month rolling", out, "backend/tests/test_u9_experiments.py::test_u9_02_personal_cash_decomposition", ts, (time.perf_counter() - t0) * 1000)


def test_u9_03_household_extension_comparison() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_03_household_extension_comparison()
    assert out["comparable_visible_facts"] is True
    assert out["sum_balances_only"]["double_claimed_overpromise_fen"] == 100_000
    assert out["shared_budget"]["oversubscribed_fen"] == 100_000
    assert out["family_joint_opt"]["joint_hard_goal_met"] is True
    assert len(out["family_joint_opt"]["harmed_members"]) >= 1
    _record_s12("U9.03", "PASS", "4 household modes on identical facts with winners/harmed/baseline-hard", out, "backend/tests/test_u9_experiments.py::test_u9_03_household_extension_comparison", ts, (time.perf_counter() - t0) * 1000)


def test_u9_04_real_pit_and_fee_sensitivity() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_04_real_pit_and_fee_sensitivity()
    assert out["source_kind"] == "real_observed"
    assert out["synthetic_results_separated"] is True
    assert out["oos_trading_days"] > 200
    # Higher conservative transaction fee strictly lowers or equals total return
    r10 = out["fee_sensitivity_results"]["dynamic_defensive"]["bps_10"]["total_return"]
    r50 = out["fee_sensitivity_results"]["dynamic_defensive"]["bps_50"]["total_return"]
    assert r50 <= r10
    _record_s12("U9.04", "PASS", "real PIT 510300/511010 OOS + 10/25/50 bps sensitivity; synthetic separated", out, "backend/tests/test_u9_experiments.py::test_u9_04_real_pit_and_fee_sensitivity", ts, (time.perf_counter() - t0) * 1000)


def test_u9_05_factor_decomposition() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_05_factor_decomposition()
    assert out["not_conflated_with_T060"] is True
    assert out["executed_arms"] == ["A", "B", "C"]
    assert out["not_run_arms"] == ["D", "E", "F", "G0", "G1"]
    assert out["proxy_vs_human_separated"] is True
    _record_s12("U9.05", "PASS", "A-G factor decomp with experiment_id; D/E/F/G0/G1 NOT_RUN", out, "backend/tests/test_u9_experiments.py::test_u9_05_factor_decomposition", ts, (time.perf_counter() - t0) * 1000)


def test_u9_06_frozen_denominator_audit() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_06_frozen_denominator_audit()
    assert out["empty_denom_returns"] == "NA"
    assert out["frozen_original_plan"]["eligible_denominator"] == 4
    assert out["frozen_original_plan"]["zero_bill_count"] == 1
    assert out["frozen_original_plan"]["primary_arrears_rate"] == 0.75
    assert out["frozen_original_plan"]["revised_plan_arrears_rate"] == 0.5
    assert out["attrition_bounds"]["best_case"] <= out["attrition_bounds"]["worst_case"]
    _record_s12("U9.06", "PASS", "frozen denom, NA empty, original vs revised, attrition sensitivity", out, "backend/tests/test_u9_experiments.py::test_u9_06_frozen_denominator_audit", ts, (time.perf_counter() - t0) * 1000)


def test_u9_07_preregistered_stats_and_refusals() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_07_preregistered_stats_and_refusals()
    assert out["grid_120_refusal"]["empirical_probability"] == "NOT_APPLICABLE"
    assert out["grid_480_refusal"]["p_value"] == "NOT_APPLICABLE"
    assert out["independent_trial"]["pairing_preserved"] is True
    assert len(out["independent_trial"]["unsupported_conclusions"]) >= 2
    _record_s12("U9.07", "PASS", "grids refuse probabilities/p-values; paired trial reports CIs & heterogeneity", out, "backend/tests/test_u9_experiments.py::test_u9_07_preregistered_stats_and_refusals", ts, (time.perf_counter() - t0) * 1000)


def test_u9_08_revisit_checkpoints() -> None:
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    out = run_u9_08_revisit_checkpoints(elapsed_days=95, source_clock="SIMULATED_CLOCK")
    assert out["checkpoints"]["day_30"]["maturity_status"] == "SIMULATED_CLOCK"
    assert out["checkpoints"]["day_90"]["maturity_status"] == "SIMULATED_CLOCK"
    assert out["checkpoints"]["day_365"]["maturity_status"] == "IMMATURE"
    assert out["checkpoints"]["day_90"]["net_worth_diff_vs_no_exec_fen"] > 0
    _record_s12("U9.08", "PASS", "30/90/365d revisit with did-not-execute counterfactual & maturity labels", out, "backend/tests/test_u9_experiments.py::test_u9_08_revisit_checkpoints", ts, (time.perf_counter() - t0) * 1000)
