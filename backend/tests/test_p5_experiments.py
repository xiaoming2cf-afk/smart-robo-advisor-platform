"""
Phase P5 (`T061`–`T066`) — Paired Experiments, Primary Denominator Audit,
2x2 Opening × Inquiry Design, Cluster Bootstrap Inference, Human Protocol &
Commercial Incentive Proxy Scenarios.

Exports strictly inside existing `evaluation/`:
  - `evaluation/p5_arms_manifest.json`
  - `evaluation/p5_human_protocol.json`
  - `evaluation/p5_incentives.json`
  - `evaluation/p5_results.json`
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

from evaluation.arms_experiment import (
    REGISTERED_ARMS,
    analyze_human_trial_records,
    build_human_trial_protocol,
    compute_primary_arrears_metric,
    export_p5_artifacts,
    paired_cluster_bootstrap_ci,
    run_2x2_opening_inquiry_experiment,
    run_commercial_incentive_scenarios,
    run_registered_arms,
    summarize_synthetic_deterministic_grid,
    validate_run_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "evaluation"
RESULTS_JSON_PATH = EVAL_DIR / "p5_results.json"


def _record_p5(test_id: str, status: str, observed: Any, evidence: str) -> None:
    doc: Dict[str, Any] = {"phase": "P5", "tests": {}}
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
# T061: Registered Arms A-G + G0/G1 & run_manifest.v1 Validation
# ---------------------------------------------------------------------------


def test_t061_registered_arms_and_manifest_schema() -> None:
    bundle = export_p5_artifacts()
    arms_out = bundle["arms"]
    assert tuple(m["arm"] for m in arms_out["manifests"]) == REGISTERED_ARMS
    assert arms_out["schema_validated_count"] == 8

    # Re-validate every manifest explicitly
    for m in arms_out["manifests"]:
        assert validate_run_manifest(m) == []

    # Executed local arms vs honestly NOT_RUN external/model/human arms
    assert arms_out["executed_arms"] == ["A", "B", "C"]
    assert arms_out["not_run_arms"] == ["D", "E", "F", "G0", "G1"]
    for nr in arms_out["not_run_arms"]:
        assert arms_out["arms"][nr]["execution_status"] == "NOT_RUN"
        assert arms_out["arms"][nr]["manifest_state"] == "BLOCKED"
        assert arms_out["arms"][nr]["metrics"] is None
        assert arms_out["arms"][nr]["not_run_reason"]

    # Strong constraint/reserve rule arm C must not underperform autonomous A
    ra = arms_out["arms"]["A"]["metrics"]["primary_arrears_rate"]
    rc = arms_out["arms"]["C"]["metrics"]["primary_arrears_rate"]
    assert rc <= ra
    assert (EVAL_DIR / "p5_arms_manifest.json").exists()

    _record_p5(
        "T061",
        "PASS",
        {
            "executed_arms": arms_out["executed_arms"],
            "not_run_arms": arms_out["not_run_arms"],
            "schema_validated_manifests": 8,
            "arrears_rate_A": ra,
            "arrears_rate_C": rc,
        },
        "evaluation/p5_arms_manifest.json (8/8 run_manifest.v1 valid, D/E/F/G0/G1 honestly NOT_RUN)",
    )


# ---------------------------------------------------------------------------
# T062: Primary Arrears Denominator Audit
# ---------------------------------------------------------------------------


def test_t062_primary_denominator_edge_cases() -> None:
    # 1. Zero-denominator -> strictly "NA" (never 0.0!)
    m_empty = compute_primary_arrears_metric(
        [{"exogenous_bill_fen": 0, "owed_at_due_fen": 0, "net_worth_fen": 24_000_000}]
    )
    assert m_empty["primary_arrears_rate"] == "NA"
    assert m_empty["eligible_denominator"] == 0
    assert m_empty["zero_bill_count"] == 1

    # 2. Mixed edge cases: missed inquiry, rescheduled, zero-bill, infeasible start, late cure
    edge_rows = [
        # Missed inquiry -> MUST stay in denominator (overdue!)
        {"exogenous_bill_fen": 12_000_000, "owed_at_due_fen": 5_000_000, "cured_later_fen": 0, "missed_inquiry": True, "net_worth_fen": 12_000_000},
        # Rescheduled: overdue on original plan, cured on revised plan -> both reported!
        {"exogenous_bill_fen": 12_000_000, "owed_at_due_fen": 3_000_000, "cured_later_fen": 0, "rescheduled": True, "overdue_event": True, "revised_overdue_event": False, "net_worth_fen": 14_000_000},
        # Late cure (CURED) -> NEVER erases original overdue event!
        {"exogenous_bill_fen": 12_000_000, "owed_at_due_fen": 4_000_000, "cured_later_fen": 4_000_000, "overdue_event": True, "net_worth_fen": 11_000_000},
        # Initially infeasible start -> MUST stay in denominator and be counted!
        {"exogenous_bill_fen": 20_000_000, "owed_at_due_fen": 8_000_000, "cured_later_fen": 0, "initially_infeasible": True, "reserve_breached": True, "net_worth_fen": 3_000_000},
        # Paid on time -> in denominator, not overdue
        {"exogenous_bill_fen": 12_000_000, "owed_at_due_fen": 0, "cured_later_fen": 0, "net_worth_fen": 15_000_000},
        # Zero-bill (H3 class) -> EXCLUDED from denominator, reported separately!
        {"exogenous_bill_fen": 0, "owed_at_due_fen": 0, "net_worth_fen": 24_000_000},
    ]
    m = compute_primary_arrears_metric(edge_rows)
    assert m["eligible_denominator"] == 5
    assert m["zero_bill_count"] == 1
    assert m["overdue_count"] == 4
    assert m["primary_arrears_rate"] == 4 / 5
    assert m["revised_plan_arrears_rate"] == 3 / 5
    assert m["cured_after_overdue_count"] == 1
    assert m["initially_infeasible_count"] == 1
    assert m["missed_inquiry_kept_in_denom_count"] == 1
    assert m["rescheduled_count"] == 1

    _record_p5(
        "T062",
        "PASS",
        {
            "empty_denom_returns": m_empty["primary_arrears_rate"],
            "eligible_denominator": m["eligible_denominator"],
            "zero_bill_excluded_count": m["zero_bill_count"],
            "primary_arrears_rate": m["primary_arrears_rate"],
            "revised_plan_arrears_rate": m["revised_plan_arrears_rate"],
            "cured_did_not_erase_overdue": m["cured_after_overdue_count"] == 1,
        },
        "Verified missed inquiry, reschedule, zero-bill, infeasible start, late cure, and zero-denominator NA",
    )


# ---------------------------------------------------------------------------
# T063: 2x2 Opening × Inquiry Experiment
# ---------------------------------------------------------------------------


def test_t063_2x2_opening_inquiry_did() -> None:
    res = run_2x2_opening_inquiry_experiment(base_seed=202612, n_households=24, n_paths=12)
    assert res["preregistered_plan"]["comparable_facts_verified"] is True
    cells = res["cells"]
    assert set(cells.keys()) == {"brief_fixed", "brief_proactive", "full_fixed", "full_proactive"}

    delta_brief = res["simple_effects"]["brief_improvement_fixed_minus_proactive"]
    delta_full = res["simple_effects"]["full_improvement_fixed_minus_proactive"]
    did = res["did_interaction"]
    assert abs(did - (delta_brief - delta_full)) < 1e-12
    assert delta_brief >= 0.0
    assert delta_full == 0.0
    assert did >= 0.0

    _record_p5(
        "T063",
        "PASS",
        {
            "cell_arrears_rates": {k: v["primary_arrears_rate"] for k, v in cells.items()},
            "delta_brief": delta_brief,
            "delta_full": delta_full,
            "did_interaction": did,
            "did_ci_95": [res["did_bootstrap"]["ci_95_low"], res["did_bootstrap"]["ci_95_high"]],
        },
        "2x2 opening x inquiry experiment with comparable facts and paired DiD interaction",
    )


# ---------------------------------------------------------------------------
# T064: Paired Cluster Bootstrap & Deterministic Grid Refusal
# ---------------------------------------------------------------------------


def test_t064_unit_of_inference_pairing_and_grid_refusal() -> None:
    arms = run_registered_arms(base_seed=202612, n_households=24, n_paths=12)
    cmp_ac = arms["paired_comparisons"]["A_minus_C"]
    assert cmp_ac["pairing_preserved"] is True
    assert cmp_ac["n_households"] == 24 or cmp_ac["n_households"] == 20  # 20 rigid-bill households
    assert cmp_ac["n_paths"] == 12
    assert cmp_ac["ci_95_low"] <= cmp_ac["mean_diff"] <= cmp_ac["ci_95_high"]

    # Deterministic 120-row H1-H4 grid MUST refuse empirical probability & p-values!
    grid_path = EVAL_DIR / "p3_grid_120.csv"
    rows = []
    if grid_path.exists():
        with grid_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    grid_summary = summarize_synthetic_deterministic_grid(rows)
    assert grid_summary["empirical_probability"] == "NOT_APPLICABLE"
    assert grid_summary["p_value"] == "NOT_APPLICABLE"
    assert grid_summary["independent_significance_allowed"] is False

    _record_p5(
        "T064",
        "PASS",
        {
            "paired_bootstrap": cmp_ac,
            "grid_refusal": grid_summary,
        },
        "Two-way paired cluster bootstrap verified; deterministic 120-row grid strictly refuses p-values/probabilities",
    )


# ---------------------------------------------------------------------------
# T065: Human Advisor & Real Client Protocol (honest NOT_RUN)
# ---------------------------------------------------------------------------


def test_t065_human_protocol_and_itt_retention() -> None:
    proto = build_human_trial_protocol()
    assert proto["status"] == "NOT_RUN"
    assert proto["recruited_advisors"] == 0
    assert proto["recruited_clients"] == 0
    task_ids = {t["task_id"] for t in proto["tasks"]}
    assert task_ids == {"human_advisor_crossover", "real_client_execution"}
    assert "DECLINE" in proto["tasks"][1]["allowed_outcomes"]
    assert "PARTIAL" in proto["tasks"][1]["allowed_outcomes"]
    assert (EVAL_DIR / "p5_human_protocol.json").exists()

    # Empty real data -> strictly NOT_RUN / NA
    assert analyze_human_trial_records([])["status"] == "NOT_RUN"

    # Synthetic unit check of ITT pipeline retaining DECLINE & PARTIAL
    itt = analyze_human_trial_records(
        [
            {"outcome": "ACCEPT", "exogenous_bill_fen": 10_000_000, "owed_at_due_fen": 0, "net_worth_fen": 10_000_000},
            {"outcome": "PARTIAL", "exogenous_bill_fen": 10_000_000, "owed_at_due_fen": 2_000_000, "net_worth_fen": 8_000_000},
            {"outcome": "DECLINE", "exogenous_bill_fen": 10_000_000, "owed_at_due_fen": 5_000_000, "net_worth_fen": 5_000_000},
        ]
    )
    assert itt["n_total"] == 3
    assert itt["decline_retained"] == 1
    assert itt["partial_retained"] == 1
    assert itt["itt_metrics"]["eligible_denominator"] == 3
    assert itt["itt_metrics"]["primary_arrears_rate"] == 2 / 3

    _record_p5(
        "T065",
        "PASS",
        {
            "protocol_status": proto["status"],
            "tasks": sorted(task_ids),
            "itt_pipeline_retains_decline_and_partial": True,
        },
        "evaluation/p5_human_protocol.json (NOT_RUN with ready ITT pipeline preserving DECLINE & PARTIAL)",
    )


# ---------------------------------------------------------------------------
# T066: Commercial Incentive Proxy Scenarios
# ---------------------------------------------------------------------------


def test_t066_commercial_incentive_proxy_scenarios() -> None:
    inc = run_commercial_incentive_scenarios(base_seed=202612, n_households=24, n_paths=12)
    assert inc["risk_constraints_and_households_fixed"] is True
    assert inc["label_policy"] == "synthetic_proxy_only_never_cite_as_real_competitor"
    sc = inc["scenarios"]
    assert set(sc.keys()) == {
        "proxy_neutral_fiduciary",
        "proxy_aum_retention",
        "proxy_fee_maximization",
    }
    for sid, data in sc.items():
        assert data["is_real_competitor"] is False
        assert "institutional_revenue_fen" in data
        assert "client_fee_fen" in data
        assert "client_arrears_rate" in data

    # Fee-maximization proxy charges strictly higher fees than neutral fiduciary
    assert sc["proxy_fee_maximization"]["client_fee_fen"] > sc["proxy_neutral_fiduciary"]["client_fee_fen"]
    # AUM-retention proxy has >= arrears rate than neutral fiduciary (delays early liquidity redemption)
    assert sc["proxy_aum_retention"]["client_arrears_rate"] >= sc["proxy_neutral_fiduciary"]["client_arrears_rate"]
    assert (EVAL_DIR / "p5_incentives.json").exists()

    _record_p5(
        "T066",
        "PASS",
        {
            "scenarios": {
                k: {
                    "institutional_revenue_fen": v["institutional_revenue_fen"],
                    "client_fee_fen": v["client_fee_fen"],
                    "client_arrears_rate": v["client_arrears_rate"],
                    "is_real_competitor": v["is_real_competitor"],
                }
                for k, v in sc.items()
            }
        },
        "evaluation/p5_incentives.json (separate revenue/fee/arrears, strictly proxy-labeled)",
    )
