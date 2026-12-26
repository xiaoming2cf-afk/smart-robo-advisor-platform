"""Self-tests proving our independent 7-Gate verification suite detects deliberate bugs cleanly."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verifier_core import (
    eval_finqa_program,
    eval_tatqa_derivation,
    expected_etf_fee_bps,
    parse_registry_ast,
    recompute_cash_gap_independent,
    recompute_portfolio_constraints_independent,
    recompute_shock_independent,
    strip_numbers_to_template,
    tatqa_values_match,
)
from verify_all_gates import _audit_record_bitemporal, _recompute_record_math, make_result
from collections import Counter


def test_ast_registry_parsing():
    reg = parse_registry_ast()
    assert reg["handlers_equal_allowed"] is True
    assert len(reg["handlers"]) == 10
    assert "calculate_cash_gap" in reg["handlers"]
    assert "review_portfolio_constraints" in reg["handlers"]
    assert "get_instrument_snapshot" in reg["handlers"]


def test_bitemporal_fee_cutoffs():
    # 510300 cutoff 2024-11-22 (announced 2024-11-20)
    assert expected_etf_fee_bps("510300", "2024-01-02")[:2] == (50, 10)
    assert expected_etf_fee_bps("510300", "2024-11-20")[:2] == (50, 10)
    assert expected_etf_fee_bps("510300", "2024-11-21")[:2] == (50, 10)
    assert expected_etf_fee_bps("510300", "2024-11-22")[:2] == (15, 5)
    # 511010 cutoff 2024-08-23
    assert expected_etf_fee_bps("511010", "2024-08-22")[:2] == (30, 10)
    assert expected_etf_fee_bps("511010", "2024-08-23")[:2] == (15, 5)


def test_bitemporal_detector_catches_leaks():
    # 1. Wrong pre-cut fee
    bad_fee_row = {
        "sampleId": "bad_fee_1",
        "asOf": "2024-01-02",
        "messages": [
            {"role": "user", "content": "查510300费率"},
            {"role": "tool", "content": json.dumps({"symbol": "510300", "trade_date": "2024-01-02", "management_fee_pct": 0.15, "custody_fee_pct": 0.05})},
            {"role": "assistant", "content": "2024-01-02 管理费 0.15%，托管费 0.05%。"},
        ],
    }
    res = make_result("test")
    _audit_record_bitemporal(bad_fee_row, "test.jsonl", "@test", res, Counter())
    assert res["status"] == "FAIL"
    assert len(res["defects"]) >= 2

    # 2. SGOV pre-inception leak
    bad_sgov = {
        "sampleId": "bad_sgov_1",
        "asOf": "2020-03-15",
        "messages": [
            {"role": "tool", "content": json.dumps({"symbol": "SGOV", "trade_date": "2020-03-15", "status": "ok", "secondary_close": 100.0})},
            {"role": "assistant", "content": "SGOV 当日收盘 100。"},
        ],
    }
    res2 = make_result("test")
    _audit_record_bitemporal(bad_sgov, "test.jsonl", "@test", res2, Counter())
    assert res2["status"] == "FAIL"

    # 3. data_available_date > as_of_date
    bad_avail = {"sampleId": "bad_av", "as_of_date": "2024-03-01", "data_available_date": "2024-04-01", "messages": []}
    res3 = make_result("test")
    _audit_record_bitemporal(bad_avail, "test.jsonl", "@test", res3, Counter())
    assert res3["status"] == "FAIL"


def test_zero_fen_cash_gap_recomputation():
    args = {
        "cash_fen": 27000000,
        "deposit_fen": 21000000,
        "deposit_maturity_months": 11,
        "deposit_early_withdrawable": False,
        "emergency_reserve_fen": 11000000,
        "reserve_included_in_cash": True,
        "payment_fen": 31000000,
        "payment_months": 10,
    }
    rec = recompute_cash_gap_independent(args)
    assert rec == {
        "status": "ok",
        "available_fen": 27000000,
        "required_fen": 42000000,
        "gap_fen": 15000000,
        "surplus_fen": 0,
        "include_deposit": False,
    }

    # Catch 1-fen error!
    bad_row = {
        "sampleId": "bad_1fen",
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "calculate_cash_gap", "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"available_fen": 27000000, "required_fen": 42000000, "gap_fen": 15000001})},
            {"role": "assistant", "content": "ok"},
        ],
    }
    res = make_result("test")
    _recompute_record_math(bad_row, "test.jsonl", "@test", res, Counter())
    assert res["status"] == "FAIL"


def test_portfolio_and_shock_math():
    p_ok = recompute_portfolio_constraints_independent({
        "weights": {"US_EQ": 0.25, "CN_A": 0.25, "CN_BOND": 0.50},
        "single_asset_cap": 0.50,
        "equity_cap": 0.60,
        "cvar_95_limit": 0.18,
        "cvar_95_est": 0.12,
    })
    assert p_ok["passed"] is True

    p_bad = recompute_portfolio_constraints_independent({
        "weights": {"US_EQ": 0.45, "CN_A": 0.25, "CN_BOND": 0.30},
        "single_asset_cap": 0.35,
        "equity_cap": 0.70,
    })
    assert p_bad["passed"] is False
    assert "single_asset_cap_breach" in p_bad["failed"]

    sh = recompute_shock_independent({
        "portfolio_value_fen": 77000000,
        "equity_weight": 0.75,
        "equity_shock_pct": -0.22,
        "bond_weight": 0.25,
        "bond_shock_pct": 0.02,
        "monthly_expense_fen": 4000000,
        "reserve_months": 18,
    })
    assert sh["pnl_fen"] == -12320000
    assert sh["post_shock_value_fen"] == 64680000
    assert sh["shortfall_fen"] == 7320000


def test_finqa_and_tatqa_evaluators():
    ok, v = eval_finqa_program("subtract(637, 574), divide(#0, 574)")
    assert ok and abs(v - (63 / 574)) < 1e-9

    table = [["Metric", "2019", "2020"], ["Total revenue", "$1,200", "$1,500"]]
    ok2, v2 = eval_finqa_program("table_sum(Total revenue, none)", table)
    assert ok2 and abs(v2 - 2700.0) < 1e-6

    ok3, v3 = eval_tatqa_derivation("(1,500 - 1,200) / 1,200")
    assert ok3 and tatqa_values_match(v3, 25.0, "percent")


def test_template_stripping():
    t1 = strip_numbers_to_template("我手头活期余额27万元，510300在2024-01-02收盘3.45元")
    t2 = strip_numbers_to_template("我手头活期余额88万元，511010在2024-05-09收盘110.20元")
    assert t1 == t2


def test_phase2_holiday_and_lookahead_guards():
    from verify_phase2_ext import (
        check_record_phase2_bitemporal,
        is_cn_2026_holiday,
        is_us_nyse_holiday,
    )
    from verify_all_gates import add_defect

    assert is_cn_2026_holiday("2026-02-17") is True
    assert is_cn_2026_holiday("2026-02-24") is False
    assert is_us_nyse_holiday("2026-07-03") is True
    assert is_us_nyse_holiday("2026-07-06") is False

    # Catch CN 2026 holiday non-trading close price + SEC filed_date lookahead + ALFRED vintage_date lookahead
    bad_row = {
        "sample_id": "bad_p2_1",
        "as_of_date": "2026-02-18",
        "calc_inputs": {"filed_date": "2026-03-01", "vintage_date": "2026-04-01"},
        "messages": [
            {"role": "tool", "content": json.dumps({"status": "ok", "result": {"symbol": "510300", "trade_date": "2026-02-18", "close": 4.10}})},
        ],
    }
    res = make_result("g2")
    st = Counter()
    check_record_phase2_bitemporal(bad_row, "test.jsonl", "@test", res, st, add_defect)
    assert res["status"] == "FAIL"
    assert len(res["defects"]) == 3


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
