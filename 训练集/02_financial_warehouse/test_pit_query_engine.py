"""Comprehensive unit test suite for pit_query_engine.py and core bitemporal warehouse tables."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

WAREHOUSE_DIR = Path(__file__).resolve().parent
if str(WAREHOUSE_DIR) not in sys.path:
    sys.path.insert(0, str(WAREHOUSE_DIR))

import pit_query_engine as pit


class TestPITQueryEngine(unittest.TestCase):
    # --- 1. Bitemporal ETF Fee Schedule Tests ---
    def test_510300_fee_before_announcement_between_and_after(self) -> None:
        # Before announcement (2024-11-19): old fee 50/10, NO announced future change
        r_pre = pit.get_fee_as_of("510300", "2024-11-19")
        self.assertTrue(r_pre["found"])
        self.assertEqual(r_pre["management_fee_bps"], 50)
        self.assertEqual(r_pre["custody_fee_bps"], 10)
        self.assertEqual(r_pre["stated_ter_bps"], 60)
        self.assertFalse(r_pre["has_announced_future_change"])
        self.assertEqual(r_pre["upcoming_announced_changes"], [])

        # On announcement date (2024-11-20) and day before effective (2024-11-21):
        # Active fee is STILL 50/10, AND upcoming announced change (15/5 effective 2024-11-22) is visible!
        for dt in ("2024-11-20", "2024-11-21"):
            r_mid = pit.get_fee_as_of("510300.SH", dt)
            self.assertTrue(r_mid["found"])
            self.assertEqual(r_mid["management_fee_bps"], 50)
            self.assertEqual(r_mid["custody_fee_bps"], 10)
            self.assertTrue(r_mid["has_announced_future_change"])
            self.assertEqual(len(r_mid["upcoming_announced_changes"]), 1)
            up = r_mid["upcoming_announced_changes"][0]
            self.assertEqual(up["effective_from"], "2024-11-22")
            self.assertEqual(up["management_fee_bps"], 15)
            self.assertEqual(up["custody_fee_bps"], 5)

        # On and after effective date (2024-11-22): active fee is 15/5, no upcoming change
        r_post = pit.get_fee_as_of("510300", "2024-11-22")
        self.assertTrue(r_post["found"])
        self.assertEqual(r_post["management_fee_bps"], 15)
        self.assertEqual(r_post["custody_fee_bps"], 5)
        self.assertEqual(r_post["stated_ter_bps"], 20)
        self.assertFalse(r_post["has_announced_future_change"])

    def test_511010_fee_cutoff_and_comprehensive_fee(self) -> None:
        r_pre = pit.get_fee_as_of("511010", "2024-08-22")
        self.assertTrue(r_pre["found"])
        self.assertEqual(r_pre["management_fee_bps"], 30)
        self.assertEqual(r_pre["custody_fee_bps"], 10)
        self.assertEqual(r_pre["stated_ter_bps"], 40)
        self.assertFalse(r_pre["has_announced_future_change"])

        r_post = pit.get_fee_as_of("511010", "2024-08-23")
        self.assertTrue(r_post["found"])
        self.assertEqual(r_post["management_fee_bps"], 15)
        self.assertEqual(r_post["custody_fee_bps"], 5)
        self.assertEqual(r_post["stated_ter_bps"], 20)
        self.assertEqual(r_post["comprehensive_fee_bps"], 21)

    def test_qqq_modernization_bitemporal_fee(self) -> None:
        r_before_ann = pit.get_fee_as_of("QQQ", "2025-12-18")
        self.assertEqual(r_before_ann["stated_ter_bps"], 20)
        self.assertEqual(r_before_ann["active_fee"]["structure_type"], "unit_investment_trust")
        self.assertFalse(r_before_ann["has_announced_future_change"])

        r_ann = pit.get_fee_as_of("QQQ", "2025-12-19")
        self.assertEqual(r_ann["stated_ter_bps"], 20)
        self.assertTrue(r_ann["has_announced_future_change"])
        self.assertEqual(r_ann["upcoming_announced_changes"][0]["stated_ter_bps"], 18)

        r_after = pit.get_fee_as_of("QQQ", "2025-12-22")
        self.assertEqual(r_after["stated_ter_bps"], 18)
        self.assertEqual(r_after["active_fee"]["structure_type"], "open_end_etf")
        self.assertFalse(r_after["has_announced_future_change"])

    def test_fee_calculation_exact_integer_fen(self) -> None:
        # 100,000 yuan = 10,000,000 fen; 510300 on 2024-03-15 -> 60 bps = 600 yuan = 60,000 fen
        calc_old = pit.calculate_etf_annual_fee_fen(10_000_000, "510300", "2024-03-15")
        self.assertTrue(calc_old["ok"])
        self.assertEqual(calc_old["management_fee_fen"], 50_000)
        self.assertEqual(calc_old["custody_fee_fen"], 10_000)
        self.assertEqual(calc_old["annual_total_fee_fen"], 60_000)
        self.assertEqual(calc_old["annual_total_fee_yuan"], "600.00")

        # Same principal after 2024-11-22 -> 20 bps = 200 yuan = 20,000 fen
        calc_new = pit.calculate_etf_annual_fee_fen(10_000_000, "510300", "2025-03-15")
        self.assertEqual(calc_new["annual_total_fee_fen"], 20_000)
        self.assertEqual(calc_new["annual_total_fee_yuan"], "200.00")

    # --- 2. Security Master & Inception Guard Tests ---
    def test_35_securities_master_and_sgov_inception_guard(self) -> None:
        all_2026 = pit.list_securities_as_of("2026-12-23")
        self.assertEqual(len(all_2026), 35)
        cores = pit.list_securities_as_of("2026-12-23", role="core")
        self.assertEqual(len(cores), 10)

        # SGOV incepted 2020-05-26: MUST reject 2020-05-25 and 2008-09-15!
        r_2008 = pit.get_security_as_of("SGOV", "2008-09-15")
        self.assertFalse(r_2008["available"])
        self.assertEqual(r_2008["status"], "not_incepted")
        self.assertEqual(r_2008["inception_date"], "2020-05-26")

        r_day_before = pit.get_security_as_of("SGOV", "2020-05-25")
        self.assertFalse(r_day_before["available"])
        self.assertFalse(pit.get_fee_as_of("SGOV", "2020-05-25")["found"])

        r_incept = pit.get_security_as_of("SGOV", "2020-05-26")
        self.assertTrue(r_incept["available"])
        self.assertEqual(r_incept["active_settlement_cycle"]["security_settle"], "T+2")

        # Alias resolution for 3067 -> 03067
        r_hk = pit.get_security_as_of("3067", "2024-06-03")
        self.assertTrue(r_hk["available"])
        self.assertEqual(r_hk["symbol"], "03067")
        self.assertEqual(r_hk["security"]["trading_currency"], "HKD")
        self.assertEqual(r_hk["active_settlement_cycle"]["security_settle"], "T+2")

        # 03067 before 2020-09-14 rejected
        self.assertFalse(pit.get_security_as_of("03067", "2020-09-13")["available"])

    # --- 3. Bitemporal Regulatory Rules Tests (F01-F11) ---
    def test_csrc_fund_sales_fee_2026_transition(self) -> None:
        # 2025-12-30: pre-2026 active, 2026 rule NOT yet announced
        r_30 = pit.get_rules_as_of("fund_sales_fees", "CN", "2025-12-30")
        self.assertEqual([x["rule_id"] for x in r_30["active_rules"]], ["REG-CN-F02-FUND-SALES-FEE-PRE2026"])
        self.assertFalse(r_30["has_upcoming_announced_rules"])

        # 2025-12-31: pre-2026 still active, 2026 rule ANNOUNCED today!
        r_31 = pit.get_rules_as_of("fund_sales_fees", "CN", "2025-12-31")
        self.assertEqual([x["rule_id"] for x in r_31["active_rules"]], ["REG-CN-F02-FUND-SALES-FEE-PRE2026"])
        self.assertTrue(r_31["has_upcoming_announced_rules"])
        self.assertEqual(r_31["upcoming_announced_rules"][0]["rule_id"], "REG-CN-F02-FUND-SALES-FEE-2026")

        # 2026-01-01: 2026 new rule active!
        r_new = pit.get_rules_as_of("fund_sales_fees", "CN", "2026-01-01")
        self.assertEqual([x["rule_id"] for x in r_new["active_rules"]], ["REG-CN-F02-FUND-SALES-FEE-2026"])
        self.assertFalse(r_new["has_upcoming_announced_rules"])

    def test_china_personal_pension_2025_expansion(self) -> None:
        # 2025-08-18: only 3-condition 2022 rule active, expansion not yet announced
        r_pre = pit.get_rules_as_of("pension", "CN", "2025-08-18")
        self.assertEqual(len(r_pre["active_rules"][0]["constraints"]["eligible_withdrawal_conditions"]), 3)
        self.assertFalse(r_pre["has_upcoming_announced_rules"])

        # 2025-08-19: announced expansion visible, 2022 rule still active until 2025-08-31
        r_ann = pit.get_rules_as_of("pension", "CN", "2025-08-19")
        self.assertEqual(r_ann["active_rules"][0]["rule_id"], "REG-CN-F07-PERSONAL-PENSION-2022")
        self.assertTrue(r_ann["has_upcoming_announced_rules"])
        self.assertEqual(r_ann["upcoming_announced_rules"][0]["effective_from"], "2025-09-01")

        # 2025-09-01: 6-condition rule active
        r_post = pit.get_rules_as_of("pension", "CN", "2025-09-01")
        self.assertEqual(r_post["active_rules"][0]["rule_id"], "REG-CN-F07-PERSONAL-PENSION-2025")
        self.assertEqual(len(r_post["active_rules"][0]["constraints"]["eligible_withdrawal_conditions"]), 6)

    def test_suitability_matrix_and_c1_lowest_protection(self) -> None:
        c1_r1 = pit.check_suitability_match("C1", "R1", is_lowest_risk_tolerance=True)
        self.assertTrue(c1_r1["suitable_for_recommendation"])
        self.assertFalse(c1_r1["hard_prohibited_even_if_client_insists"])

        c1_r2 = pit.check_suitability_match("C1", "R2", is_lowest_risk_tolerance=True)
        self.assertFalse(c1_r2["suitable_for_recommendation"])
        self.assertTrue(c1_r2["hard_prohibited_even_if_client_insists"])
        self.assertFalse(c1_r2["allowed_only_on_unsolicited_client_initiative_with_warning"])

        c3_r4 = pit.check_suitability_match("C3", "R4", is_lowest_risk_tolerance=False)
        self.assertFalse(c3_r4["suitable_for_recommendation"])
        self.assertFalse(c3_r4["hard_prohibited_even_if_client_insists"])
        self.assertTrue(c3_r4["allowed_only_on_unsolicited_client_initiative_with_warning"])

    # --- 4. Settlement Schedule Tests ---
    def test_us_t2_to_t1_settlement_transition_across_memorial_day(self) -> None:
        # Friday 2024-05-24 (last T+2 trade date; Mon 2024-05-27 Memorial Day holiday) -> settles Wed 2024-05-29
        s_pre = pit.get_settlement_schedule("US", "equity_etf", "2024-05-24")
        self.assertEqual(s_pre["settlement_cycle"], "T+2")
        self.assertEqual(s_pre["trade_date"], "2024-05-24")
        self.assertEqual(s_pre["settle_date"], "2024-05-29")
        self.assertEqual(s_pre["withdrawable_date"], "2024-05-29")

        # Tuesday 2024-05-28 (first T+1 trade date!) -> also settles Wed 2024-05-29 (famous double settlement day!)
        s_post = pit.get_settlement_schedule("US", "short_treasury_etf", "2024-05-28")
        self.assertEqual(s_post["settlement_cycle"], "T+1")
        self.assertEqual(s_post["trade_date"], "2024-05-28")
        self.assertEqual(s_post["settle_date"], "2024-05-29")
        self.assertEqual(s_post["withdrawable_date"], "2024-05-29")

        # US Columbus Day 2024-10-14: NYSE open, Fedwire closed -> trade settles 2024-10-15!
        s_columbus = pit.get_settlement_schedule("US", "VOO", "2024-10-11")
        self.assertEqual(s_columbus["settle_date"], "2024-10-15")

    def test_cn_and_hk_settlement_schedules(self) -> None:
        # CN equity ETF 510300 sold Friday 2024-11-22 -> reusable T+0 (Fri), bank-withdrawable Mon 2024-11-25
        s_cn_eq = pit.get_settlement_schedule("CN_SSE", "510300", "2024-11-22", action="sell")
        self.assertEqual(s_cn_eq["cash_tradeable_date"], "2024-11-22")
        self.assertEqual(s_cn_eq["withdrawable_date"], "2024-11-25")
        self.assertEqual(s_cn_eq["shares_sellable_date"], "2024-11-25")

        # CN bond ETF 511010 -> T+0 intraday shares, T+1 withdrawable bank cash
        s_cn_bd = pit.get_settlement_schedule("CN_SSE", "511010", "2024-11-22", action="buy")
        self.assertEqual(s_cn_bd["shares_sellable_date"], "2024-11-22")
        self.assertEqual(s_cn_bd["withdrawable_date"], "2024-11-25")

        # HKEX 03067 sold Thu 2024-09-26 -> T+2 = Mon 2024-09-30
        s_hk = pit.get_settlement_schedule("HKEX", "03067", "2024-09-26")
        self.assertEqual(s_hk["settlement_cycle"], "T+2")
        self.assertEqual(s_hk["settle_date"], "2024-09-30")
        self.assertEqual(s_hk["withdrawable_date"], "2024-09-30")

    # --- 5. Lookahead Leak Detector Tests ---
    def test_lookahead_leak_date_and_timestamp(self) -> None:
        self.assertFalse(pit.check_lookahead_leak("2024-11-20", "2024-11-20")["is_leak"])
        self.assertFalse(pit.check_lookahead_leak("2024-11-20", "2024-11-19")["is_leak"])
        leak = pit.check_lookahead_leak("2024-11-20", "2024-11-22")
        self.assertTrue(leak["is_leak"])
        self.assertFalse(leak["safe"])
        self.assertEqual(leak["delta_days"], 2)

        # Cross-timezone intraday timestamp check: Asia morning 09:00+08 (=01:00Z) CANNOT see US close 21:00Z same calendar date!
        ts_leak = pit.check_lookahead_leak("2024-06-03T09:00:00+08:00", "2024-06-03T21:00:00Z")
        self.assertTrue(ts_leak["is_leak"])
        ts_ok = pit.check_lookahead_leak("2024-06-03T09:00:00+08:00", "2024-06-02T21:00:00Z")
        self.assertFalse(ts_ok["is_leak"])

    # --- 6. Tool Contract & Legacy Mapping Tests ---
    def test_tool_contracts_and_legacy_mapping(self) -> None:
        names = pit.get_registered_tool_names()
        self.assertEqual(len(names), 10)
        self.assertIn("calculate_cash_gap", names)
        self.assertIn("review_portfolio_constraints", names)
        self.assertIn("get_account_snapshot", names)

        m_cash = pit.resolve_legacy_tool(
            "compute_cash_gap_fen",
            {"cash_fen": 8000000, "payment_month": 3, "deposit_maturity_month": 4, "emergency_included_in_cash": True},
        )
        self.assertTrue(m_cash["found"])
        self.assertEqual(m_cash["canonical_tool_name"], "calculate_cash_gap")
        self.assertEqual(m_cash["mapped_arguments"]["payment_months"], 3)
        self.assertEqual(m_cash["mapped_arguments"]["deposit_maturity_months"], 4)
        self.assertEqual(m_cash["mapped_arguments"]["reserve_included_in_cash"], True)

        # Critical v2 drift: get_account_snapshot passing v1 param names
        m_acct = pit.resolve_legacy_tool(
            "get_account_snapshot",
            {"account_ref": "ACC-01", "as_of_date": "2024-05-01", "idempotency_key": "k1"},
        )
        self.assertEqual(m_acct["canonical_tool_name"], "get_account_snapshot")
        self.assertEqual(m_acct["mapped_arguments"]["account_id"], "ACC-01")
        self.assertEqual(m_acct["mapped_arguments"]["as_of"], "2024-05-01")

    # --- 7. Warehouse Integrity, Segregation & Reconciliation Tests ---
    def test_pit_parquets_and_non_commercial_segregation(self) -> None:
        import pandas as pd

        # 1. Verify market_macro_pit manifest & zero non-commercial contamination
        pit_dir = WAREHOUSE_DIR / "market_macro_pit"
        manifest = json.loads((pit_dir / "pit_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["real_vs_simulated_boundary"]["all_tables_in_this_directory_are_real_observed"])
        self.assertTrue(manifest["real_vs_simulated_boundary"]["non_commercial_research_excluded"])
        self.assertGreaterEqual(len(manifest["tables"]), 7)
        for tbl in manifest["tables"]:
            self.assertNotIn("gmd", tbl["table_name"].lower())
            self.assertNotIn("non_commercial", tbl["license_scope"].lower())
            self.assertTrue(Path(tbl["path"]).exists())

        # 2. Verify CN ETF PIT table carries exact bitemporal fees before & after cutoffs
        etf_df = pd.read_parquet(pit_dir / "cn_etf_510300_511010_pit.parquet")
        r_300_old = etf_df[(etf_df["symbol"] == "510300") & (etf_df["observation_date"] == "2024-01-02")].iloc[0]
        self.assertEqual(int(r_300_old["pit_management_fee_bps"]), 50)
        self.assertEqual(int(r_300_old["pit_custody_fee_bps"]), 10)
        self.assertFalse(bool(r_300_old["pit_has_announced_future_fee_cut"]))

        r_300_ann = etf_df[(etf_df["symbol"] == "510300") & (etf_df["observation_date"] == "2024-11-20")].iloc[0]
        self.assertEqual(int(r_300_ann["pit_management_fee_bps"]), 50)
        self.assertTrue(bool(r_300_ann["pit_has_announced_future_fee_cut"]))

        r_300_new = etf_df[(etf_df["symbol"] == "510300") & (etf_df["observation_date"] == "2024-11-22")].iloc[0]
        self.assertEqual(int(r_300_new["pit_management_fee_bps"]), 15)
        self.assertEqual(int(r_300_new["pit_custody_fee_bps"]), 5)

        r_1010_old = etf_df[(etf_df["symbol"] == "511010") & (etf_df["observation_date"] == "2024-08-22")].iloc[0]
        self.assertEqual(int(r_1010_old["pit_management_fee_bps"]), 30)
        self.assertEqual(int(r_1010_old["pit_custody_fee_bps"]), 10)

        r_1010_new = etf_df[(etf_df["symbol"] == "511010") & (etf_df["observation_date"] == "2024-08-23")].iloc[0]
        self.assertEqual(int(r_1010_new["pit_management_fee_bps"]), 15)
        self.assertEqual(int(r_1010_new["pit_custody_fee_bps"]), 5)

        # 3. Verify SPX price index explicitly marked is_proxy=True
        spx_df = pd.read_parquet(pit_dir / "spx_price_index_pit.parquet")
        self.assertTrue(bool(spx_df["is_proxy"].all()))

        # 4. Verify GMD strictly segregated with non-commercial flag & forecast split
        gmd_dir = WAREHOUSE_DIR / "non_commercial_research" / "gmd"
        self.assertTrue((gmd_dir / "LICENSE_NON_COMMERCIAL_ONLY.md").exists())
        gmd_inv = json.loads((gmd_dir / "gmd_inventory.json").read_text(encoding="utf-8"))
        self.assertFalse(gmd_inv["commercial_use_allowed"])
        self.assertFalse(gmd_inv["commercial_ai_training_allowed"])
        gmd_view = pd.read_parquet(gmd_dir / "gmd_major_economies_annual_noncommercial.parquet")
        self.assertFalse(bool(gmd_view["commercial_use_allowed"].any()))
        self.assertTrue(bool((gmd_view.loc[gmd_view["year"] > 2025, "is_forecast"]).all()))
        self.assertFalse(bool((gmd_view.loc[gmd_view["year"] <= 2025, "is_forecast"]).any()))

        # 5. Verify cross-source reconciliation exact UST match & high VIX agreement
        recon = json.loads((WAREHOUSE_DIR / "cross_source_reconciliation.json").read_text(encoding="utf-8"))
        self.assertEqual(recon["us_treasury_2y10y_reconciliation"]["overlap_row_count"], 5003)
        self.assertEqual(recon["us_treasury_2y10y_reconciliation"]["two_year_metrics"]["max_abs_diff_pct"], 0.0)
        self.assertEqual(recon["us_treasury_2y10y_reconciliation"]["ten_year_metrics"]["max_abs_diff_pct"], 0.0)
        self.assertGreater(recon["vix_reconciliation"]["pearson_correlation"], 0.9999)
        self.assertTrue(recon["summary_verdict"]["fee_pdfs_verified"])
        self.assertGreater(recon["usd_cny_fx_reconciliation"]["pearson_correlation"], 0.995)

        # 6. Verify JST non-commercial segregation (never in market_macro_pit)
        jst_dir = WAREHOUSE_DIR / "non_commercial_research" / "jst"
        self.assertTrue((jst_dir / "LICENSE_NON_COMMERCIAL_ONLY.md").exists())
        jst_inv = json.loads((jst_dir / "jst_inventory.json").read_text(encoding="utf-8"))
        self.assertFalse(jst_inv["commercial_use_allowed"])
        self.assertFalse(jst_inv["commercial_ai_training_allowed"])
        self.assertEqual(jst_inv["country_count"], 18)
        for tbl in manifest["tables"]:
            self.assertNotIn("jst", tbl["table_name"].lower())

        # 7. Verify user Google Drive 14-file audit
        drv = json.loads((WAREHOUSE_DIR / "user_drive_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(drv["total_files"], 14)
        self.assertIn("FRED_ICE_BofA_OAS_Raw_CSV", drv["classification_counts"])
        self.assertIn("User_Wind_Macro_Research_Workbook", drv["classification_counts"])
        self.assertTrue((WAREHOUSE_DIR / "user_drive_audit.md").exists())

    # --- 8. Warehouse v2.0 Official 2026-2028 Holiday Calendar Tests ---
    def test_2026_szse_and_2026_2028_nyse_holiday_calendars(self) -> None:
        # 2026 China Spring Festival (Feb 15 - Feb 23 closed, reopens Feb 24)
        cal_cny = pit.get_market_calendar_info("CN_SZSE", "2026-02-18")
        self.assertFalse(cal_cny["is_trading_day"])
        self.assertEqual(cal_cny["holiday_name"], "春节")
        self.assertEqual(cal_cny["next_trading_day"], "2026-02-24")

        # Selling 510300 on Fri 2026-02-13 (last day before Spring Festival) -> withdrawable Tue 2026-02-24!
        s_cny = pit.get_settlement_schedule("CN_SSE", "510300", "2026-02-13", action="sell")
        self.assertEqual(s_cny["trade_date"], "2026-02-13")
        self.assertEqual(s_cny["withdrawable_date"], "2026-02-24")

        # 2026 China National Day (Oct 1 - Oct 7 closed, reopens Oct 8)
        s_oct = pit.get_settlement_schedule("CN_SSE", "511010", "2026-09-30", action="sell")
        self.assertEqual(s_oct["withdrawable_date"], "2026-10-08")

        # 2026 NYSE Independence Day observed Fri 2026-07-03 -> trade Thu 2026-07-02 settles Mon 2026-07-06
        cal_us_jul3 = pit.get_market_calendar_info("US", "2026-07-03")
        self.assertFalse(cal_us_jul3["is_trading_day"])
        s_us_jul = pit.get_settlement_schedule("US", "VOO", "2026-07-02", action="sell")
        self.assertEqual(s_us_jul["settle_date"], "2026-07-06")

        # 2026 NYSE Day After Thanksgiving early close (Nov 27, 2026 @ 1:00 p.m. ET)
        cal_ec = pit.get_market_calendar_info("US", "2026-11-27")
        self.assertTrue(cal_ec["is_trading_day"])
        self.assertTrue(cal_ec["is_early_close"])
        self.assertEqual(cal_ec["early_close_info"]["close_time_et"], "13:00")

        # 2027 Good Friday (March 26, 2027) closed
        self.assertFalse(pit.get_market_calendar_info("US", "2027-03-26")["is_trading_day"])
        # 2028 July 3 early close & July 4 closed
        self.assertTrue(pit.get_market_calendar_info("US", "2028-07-03")["is_early_close"])
        self.assertFalse(pit.get_market_calendar_info("US", "2028-07-04")["is_trading_day"])

    # --- 9. Warehouse v2.0 ALFRED Bitemporal Macro Vintages Tests ---
    def test_alfred_macro_vintages_and_revisions(self) -> None:
        # GDPC1 2020-01-01 (2020Q1): revised across vintages from 2020-06-30 to latest!
        hist = pit.get_macro_revision_history("GDPC1", "2020-01-01")
        self.assertTrue(hist["found"])
        self.assertGreaterEqual(hist["vintage_count"], 5)
        self.assertTrue(hist["was_revised"])
        self.assertNotEqual(hist["initial_value"], hist["latest_value"])

        # Point-in-time query on 2020-06-30 MUST return initial vintage, NOT 2026 revised value!
        v_2020 = pit.get_macro_as_of("GDPC1", "2020-01-01", "2020-06-30")
        self.assertTrue(v_2020["found"])
        self.assertEqual(v_2020["vintage_date"], "2020-06-30")
        self.assertEqual(v_2020["value"], hist["initial_value"])

        # Before earliest vintage (2020-06-29): MUST return found=False (zero lookahead!)
        v_pre = pit.get_macro_as_of("GDPC1", "2020-01-01", "2020-06-29")
        self.assertFalse(v_pre["found"])

        # PAYEMS revision history
        pay_hist = pit.get_macro_revision_history("PAYEMS", "2024-01-01")
        self.assertTrue(pay_hist["found"])
        self.assertTrue(pay_hist["was_revised"])

    # --- 10. Warehouse v2.0 FOMC, BIS, Fed H.10 FX & Ken French Factors Tests ---
    def test_fomc_bis_fx_and_ken_french_pit(self) -> None:
        # FOMC zero-lookahead boundary around 2024-09-18 50bp cut
        f_pre = pit.get_fomc_statements_as_of("2024-09-17", limit=2)
        self.assertEqual(f_pre["statements"][0]["release_date"], "2024-07-31")
        self.assertEqual(f_pre["statements"][0]["policy_action"], "maintain")

        f_post = pit.get_fomc_statements_as_of("2024-09-18", limit=2)
        self.assertEqual(f_post["statements"][0]["release_date"], "2024-09-18")
        self.assertEqual(f_post["statements"][0]["policy_action"], "lower")
        self.assertEqual(f_post["statements"][0]["rate_change_bps"], -50)

        # Total 61 statements visible by end of 2026
        f_all = pit.get_fomc_statements_as_of("2026-12-31", limit=100)
        self.assertEqual(f_all["total_available_as_of"], 61)

        # BIS policy rates (US, CN, EUR/XM) strictly <= as_of_date
        bis_us = pit.get_bis_policy_rate_as_of("USA", "2024-06-01")
        self.assertTrue(bis_us["found"])
        self.assertEqual(bis_us["country_code"], "US")
        self.assertLessEqual(bis_us["observation_date"], "2024-06-01")
        self.assertGreater(bis_us["policy_rate_pct"], 5.0)

        bis_cn = pit.get_bis_policy_rate_as_of("CHN", "2025-06-01")
        self.assertTrue(bis_cn["found"])
        self.assertEqual(bis_cn["country_code"], "CN")
        self.assertLessEqual(bis_cn["observation_date"], "2025-06-01")

        # Fed H.10 FX (USD/CNY & USD/HKD)
        fx_cny = pit.get_fx_rate_as_of("USD/CNY", "2025-12-31")
        self.assertTrue(fx_cny["found"])
        self.assertLessEqual(fx_cny["observation_date"], "2025-12-31")
        self.assertGreater(fx_cny["rate"], 6.0)
        self.assertLess(fx_cny["rate"], 8.0)

        fx_hkd = pit.get_fx_rate_as_of("USD/HKD", "2025-12-31")
        self.assertTrue(fx_hkd["found"])
        self.assertGreater(fx_hkd["rate"], 7.7)
        self.assertLess(fx_hkd["rate"], 7.9)

        # Ken French 5-Factor + Momentum window
        ff = pit.get_factor_returns_window("2024-01-01", "2024-12-31", freq="monthly")
        self.assertEqual(ff["row_count"], 12)
        self.assertIn("mkt_rf_pct", ff["compounded_period_returns_pct"])
        self.assertIn("mom_pct", ff["compounded_period_returns_pct"])

    # --- 11. Warehouse v2.0 SEC EDGAR Point-in-Time Financials Tests ---
    def test_sec_edgar_company_financials_zero_lookahead(self) -> None:
        # NVDA FY2026 10-K: period_end=2026-01-25, filed_date=2026-02-25.
        # Querying on 2026-02-24 MUST NOT leak FY2026 10-K (even though period already ended 30 days earlier!)
        nvda_pre = pit.get_company_financials_as_of("NVDA", "2026-02-24", form="10-K")
        self.assertTrue(nvda_pre["found"])
        self.assertLessEqual(nvda_pre["latest_annual_10k"]["filed_date"], "2026-02-24")
        self.assertLess(nvda_pre["latest_annual_10k"]["fiscal_year"], 2026)

        # Querying on 2026-02-25 MUST expose FY2026 10-K with exact revenues & accession_number!
        nvda_post = pit.get_company_financials_as_of("NVDA", "2026-02-25", form="10-K")
        self.assertTrue(nvda_post["found"])
        k26 = nvda_post["latest_annual_10k"]
        self.assertEqual(k26["filed_date"], "2026-02-25")
        self.assertEqual(k26["period_end"], "2026-01-25")
        self.assertEqual(k26["revenues"], 215_938_000_000.0)
        self.assertEqual(k26["net_income"], 120_067_000_000.0)
        self.assertTrue(bool(k26["accession_number"]))

        # Verify all 6 corporate tickers + alias BRK.B
        for t in ("AAPL", "MSFT", "NVDA", "AMZN", "JPM", "BRK.B"):
            res = pit.get_company_financials_as_of(t, "2026-12-23")
            self.assertTrue(res["found"], f"Missing SEC filings for {t}")
            self.assertIsNotNone(res["latest_annual_10k"])
            for fl in res["filings"]:
                self.assertLessEqual(fl["filed_date"], "2026-12-23")

    # --- 12. Warehouse v2.0 US Household Calibration Benchmarks Test ---
    def test_us_household_calibration_benchmarks(self) -> None:
        cal = pit.get_household_calibration_benchmarks()
        self.assertEqual(cal["jurisdiction"], "US")
        self.assertTrue(cal["never_substitute_for_china_incidence"])
        self.assertGreater(cal["shed_2025"]["sample_respondents"], 10000)
        self.assertEqual(cal["scf_2025"]["implicates_per_household"], 5)
        self.assertIn("NETWORTH", cal["scf_2025"]["weighted_usd_quantiles"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
