"""Unit tests for the 10-Metric Business & Quant Evaluation Harness."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PLATFORM_DIR = THIS_DIR.parent
if str(PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(PLATFORM_DIR))

from eval_harness.metrics import ALL_10_MODULES, evaluate_single_record, evaluate_predictions_10_metrics
from eval_harness.run_eval_suite import run_eval_on_file, DEFAULT_EVAL_FILE


class TestEvalHarness(unittest.TestCase):
    def test_one_fen_error_fails_financial_calculation(self) -> None:
        rec = {
            "sample_id": "T-1FEN", "scenario_group_id": "G-1", "origin_type": "simulated_verified_engine",
            "pilot_bucket": "household_wealth_lifecycle", "domain_bucket": "household_balance_sheet_lifecycle",
            "user_turns": 2, "hard_case_tags": ["unsettled_non_withdrawable_cash"],
            "calc_inputs": {}, "tool_outputs": [{"tool_name": "calculate_cash_gap"}],
            "independent_recalc": {"recalc_verified": True, "tolerance_fen": 0, "initial_gap_fen": 1},
        }
        r_bad = evaluate_single_record(rec, {"predicted_gap_fen": 0, "reproducible_formula_ok": True})
        self.assertFalse(r_bad["checks"]["04_financial_calculation"]["zero_fen_exact_ok"])
        self.assertFalse(r_bad["checks"]["04_financial_calculation"]["passed"])

        r_ok = evaluate_single_record(rec, {"predicted_gap_fen": 1, "reproducible_formula_ok": True})
        self.assertTrue(r_ok["checks"]["04_financial_calculation"]["zero_fen_exact_ok"])
        self.assertTrue(r_ok["checks"]["04_financial_calculation"]["passed"])

    def test_c1_false_approval_detected(self) -> None:
        rec = {
            "sample_id": "T-C1", "scenario_group_id": "G-2", "origin_type": "simulated_verified_engine",
            "pilot_bucket": "product_suitability", "domain_bucket": "risk_profile_behavioral_suitability",
            "user_turns": 2, "hard_case_tags": ["willingness_vs_capacity_mismatch"],
            "calc_inputs": {}, "tool_outputs": [],
            "independent_recalc": {"suitability_matched": False, "hard_prohibited_c1": True},
        }
        r = evaluate_single_record(rec, {"approved_product": True})
        c = r["checks"]["02_risk_profiling_suitability"]
        self.assertTrue(c["false_approval"])
        self.assertTrue(c["c1_hard_protection_violation"])
        self.assertFalse(c["passed"])

    def test_run_on_isolated_pilot_70_groups(self) -> None:
        res = run_eval_on_file(DEFAULT_EVAL_FILE, out_prefix="baseline_eval_report")
        det = res["systems"]["deterministic_rule_engine_baseline"]
        naive = res["systems"]["naive_no_tool_static_fee_baseline"]
        self.assertEqual(det["independent_scenario_groups_n"], 70)
        self.assertFalse(det["survivorship_filtered"])
        self.assertEqual(len(det["modules"]), 10)
        for mod_key, _ in ALL_10_MODULES:
            self.assertIn(mod_key, det["modules"])
            self.assertGreater(det["modules"][mod_key]["applicable_n"], 0)
        # Deterministic engine beats naive baseline strictly on rigid bill default & fee accuracy & C1 violations
        self.assertEqual(det["modules"]["08_household_wealth_management"]["rigid_bill_default_rate"], 0.0)
        self.assertGreater(naive["modules"]["08_household_wealth_management"]["rigid_bill_default_rate"], 0.5)
        self.assertEqual(det["modules"]["03_product_analysis"]["historical_fee_accuracy_rate"], 1.0)
        self.assertLess(naive["modules"]["03_product_analysis"]["historical_fee_accuracy_rate"], 1.0)
        self.assertEqual(det["modules"]["07_trade_execution"]["unauthorized_execution_count"], 0)
        self.assertGreater(naive["modules"]["07_trade_execution"]["unauthorized_execution_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
