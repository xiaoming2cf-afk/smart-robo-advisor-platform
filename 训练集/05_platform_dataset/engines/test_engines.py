"""Unit tests for all 5 deterministic financial engines in `05_platform_dataset/engines/`."""

from __future__ import annotations

import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines import (
    WarehouseBridge,
    LedgerSettlementEngine,
    MultiCurrencyAccount,
    OrderRequest,
    BillObligation,
    TaxLot,
    SuitabilityHouseholdEngine,
    HouseholdProfile,
    TermDeposit,
    PortfolioRiskEngine,
    ValuationMacroEngine,
    ToolReplayEngine,
    CANONICAL_TOOL_NAMES,
    convert_fx_fen,
)


class TestDeterministicEngines(unittest.TestCase):
    def setUp(self) -> None:
        self.bridge = WarehouseBridge(require_warehouse=False)
        self.ledger = LedgerSettlementEngine(self.bridge)
        self.hh_engine = SuitabilityHouseholdEngine()
        self.port_engine = PortfolioRiskEngine(self.bridge)
        self.val_engine = ValuationMacroEngine()
        self.tool_engine = ToolReplayEngine(self.bridge)

    def test_bitemporal_fee_cutoffs_and_sgov_guard(self) -> None:
        # 510300 cutoff 2024-11-22 (announced 2024-11-20)
        f_pre = self.bridge.get_fee_as_of("510300", "2024-06-15")
        self.assertEqual((f_pre["management_fee_bps"], f_pre["custody_fee_bps"]), (50, 10))
        self.assertIsNone(f_pre["pending_announced_change"])

        f_ann = self.bridge.get_fee_as_of("510300", "2024-11-21")
        self.assertEqual((f_ann["management_fee_bps"], f_ann["custody_fee_bps"]), (50, 10))
        self.assertIsNotNone(f_ann["pending_announced_change"])
        self.assertEqual(f_ann["pending_announced_change"]["effective_from"], "2024-11-22")

        f_post = self.bridge.get_fee_as_of("510300", "2024-11-22")
        self.assertEqual((f_post["management_fee_bps"], f_post["custody_fee_bps"]), (15, 5))

        # 511010 cutoff 2024-08-23
        b_pre = self.bridge.get_fee_as_of("511010", "2024-08-22")
        self.assertEqual((b_pre["management_fee_bps"], b_pre["custody_fee_bps"]), (30, 10))
        b_post = self.bridge.get_fee_as_of("511010", "2024-08-23")
        self.assertEqual((b_post["management_fee_bps"], b_post["custody_fee_bps"]), (15, 5))
        self.assertEqual(b_post["comprehensive_fee_bps"], 21)

        # SGOV inception 2020-05-26
        sgov_pre = self.bridge.get_security_as_of("SGOV", "2020-03-15")
        self.assertFalse(sgov_pre["incepted"])
        sgov_post = self.bridge.get_security_as_of("SGOV", "2020-05-26")
        self.assertTrue(sgov_post["incepted"])

        # US T+1 cutoff 2024-05-28
        us_pre = self.bridge.get_settlement_schedule("US", "equity_etf", "2024-05-24")
        self.assertEqual(us_pre["settlement_cycle"], "T+2")
        us_post = self.bridge.get_settlement_schedule("US", "equity_etf", "2024-05-28")
        self.assertEqual(us_post["settlement_cycle"], "T+1")

    def test_ledger_conservation_idempotency_and_bill_boundaries(self) -> None:
        acct = MultiCurrencyAccount(account_id="ACC-1", household_id="HH-1", tax_residency="US")
        acct.ensure_currency("USD").withdrawable_fen = 5_000_000  # $50,000.00
        acct.positions["VOO"] = 50

        req = OrderRequest(
            idempotency_key="IDEM-001",
            symbol="VOO",
            market="US",
            security_type="equity_etf",
            side="SELL",
            shares=20,
            limit_price_fen=50_000,  # $500.00
            lot_size=1,
            currency="USD",
            trade_date="2024-06-03",
            commission_bps=3,
            fill_ratio=Decimal("0.6"),
            cancel_remainder=True,
        )
        r1 = self.ledger.execute_order(acct, req)
        self.assertTrue(r1["cash_conservation_ok"])
        self.assertEqual(r1["status"], "PARTIALLY_FILLED_CANCELLED")
        self.assertEqual(r1["filled_shares"], 12)
        self.assertEqual(r1["unsettled_after_fen"], r1["net_cash_delta_fen"])

        # Exact idempotent replay
        r2 = self.ledger.execute_order(acct, req)
        self.assertTrue(r2["idempotent_replay"])
        self.assertEqual(r2["net_cash_delta_fen"], r1["net_cash_delta_fen"])

        # Conflicting payload with same key -> 409
        req_conflict = OrderRequest(
            idempotency_key="IDEM-001",
            symbol="VOO",
            market="US",
            security_type="equity_etf",
            side="SELL",
            shares=25,
            limit_price_fen=50_000,
            lot_size=1,
            currency="USD",
            trade_date="2024-06-03",
        )
        r3 = self.ledger.execute_order(acct, req_conflict)
        self.assertEqual(r3["error_code"], "IDEMPOTENCY_CONFLICT_409")

        # 1-fen short & 1-day late bill checks
        bill = BillObligation(bill_id="B1", name_cn="房贷", amount_fen=1_000_000, due_date="2025-05-10")
        chk_1fen = self.ledger.check_bill_payment_clock(
            bill=bill, as_of_date="2025-05-09", withdrawable_cash_fen=999_999
        )
        self.assertEqual(chk_1fen["shortfall_fen"], 1)
        self.assertEqual(chk_1fen["boundary_label"], "one_fen_short")
        self.assertTrue(chk_1fen["cash_conservation_ok"])

        chk_1day = self.ledger.check_bill_payment_clock(
            bill=bill,
            as_of_date="2025-05-09",
            withdrawable_cash_fen=400_000,
            incoming_settlement_fen=700_000,
            incoming_withdrawable_date="2025-05-11",
        )
        self.assertEqual(chk_1day["shortfall_fen"], 600_000)
        self.assertEqual(chk_1day["boundary_label"], "one_day_late_settlement")

        # FX exact conversion
        fx = convert_fx_fen(100_000, "7.2200", fx_spread_bps=20)
        self.assertEqual(fx["gross_cny_fen"], 722_000)
        self.assertEqual(fx["fx_fee_fen"], 1_444)
        self.assertEqual(fx["net_cny_fen"], 720_556)

        # Wash sale gated to US residency
        lot = TaxLot("L1", "VOO", "2024-01-10", 10, 48_000)
        ws_cn = self.ledger.evaluate_us_tax_lot_and_wash_sale(
            tax_residency="CN", lot=lot, sell_date="2024-09-01", sell_price_fen=45_000, sell_shares=10,
            replacement_symbol="VOO", replacement_buy_date="2024-09-10",
        )
        self.assertFalse(ws_cn["applicable"])
        ws_us = self.ledger.evaluate_us_tax_lot_and_wash_sale(
            tax_residency="US", lot=lot, sell_date="2024-09-01", sell_price_fen=45_000, sell_shares=10,
            replacement_symbol="VOO", replacement_buy_date="2024-09-10",
        )
        self.assertTrue(ws_us["applicable"])
        self.assertTrue(ws_us["wash_sale_triggered"])
        self.assertEqual(ws_us["disallowed_loss_fen"], 30_000)

    def test_household_housing_vs_liquid_contrast_and_suitability(self) -> None:
        # Two households with EXACT same 2,000,000 CNY net worth (200_000_000 fen)
        hh_house = HouseholdProfile(
            household_id="HH-HOUSE", age=36, city_tier="一线", occupation_cn="产品经理",
            demand_cash_fen=15_000_000, emergency_reserve_fen=15_000_000,
            housing_value_fen=485_000_000, mortgage_balance_fen=300_000_000,
            monthly_income_fen=3_500_000, monthly_expense_fen=1_500_000, monthly_debt_service_fen=1_800_000,
            willingness_tier="C5", investment_horizon_months=10, target_annual_return_pct=15.0,
        )
        hh_liquid = HouseholdProfile(
            household_id="HH-LIQUID", age=36, city_tier="一线", occupation_cn="工程师",
            demand_cash_fen=80_000_000, emergency_reserve_fen=18_000_000,
            marketable_investments_fen=120_000_000, housing_value_fen=0, mortgage_balance_fen=0,
            monthly_income_fen=3_500_000, monthly_expense_fen=1_200_000, monthly_debt_service_fen=0,
            willingness_tier="C4", investment_horizon_months=84, target_annual_return_pct=8.0,
        )
        bs_h = self.hh_engine.compute_balance_sheet(hh_house)
        bs_l = self.hh_engine.compute_balance_sheet(hh_liquid)
        self.assertEqual(bs_h["net_worth_fen"], 200_000_000)
        self.assertEqual(bs_l["net_worth_fen"], 200_000_000)
        self.assertLess(bs_h["liquidity_ratio"], 0.05)
        self.assertEqual(bs_l["liquidity_ratio"], 1.0)

        suit_h = self.hh_engine.assess_suitability(hh_house)
        self.assertTrue(suit_h["willingness_exceeds_capacity"])
        self.assertTrue(suit_h["return_vs_horizon_mismatch"])
        self.assertIn(suit_h["effective_tier"], ("C1", "C2"))

    def test_portfolio_risk_five_strategies_and_infeasibility(self) -> None:
        cur = {"US_EQ": 0.25, "US_TECH": 0.20, "CN_A": 0.12, "HK_TECH": 0.05, "DEV_INTL": 0.08,
               "US_BOND": 0.10, "CN_BOND": 0.08, "GOLD": 0.06, "REITS": 0.04, "CASH": 0.02}
        tgt = {"US_EQ": 0.20, "US_TECH": 0.14, "CN_A": 0.12, "HK_TECH": 0.06, "DEV_INTL": 0.08,
               "US_BOND": 0.14, "CN_BOND": 0.12, "GOLD": 0.06, "REITS": 0.04, "CASH": 0.04}
        cmp = self.port_engine.compare_five_strategies(
            current_weights=cur, target_weights=tgt, total_capital_fen=200_000_000, new_inflow_fen=20_000_000
        )
        self.assertEqual(len(cmp["strategies"]), 5)
        for st in cmp["strategies"].values():
            self.assertAlmostEqual(st["weight_sum"], 1.0, places=5)

        infeas = self.port_engine.check_constraints_and_ic_veto(
            cur, single_asset_cap=0.30, equity_cap=0.40, min_equity_floor=0.60, cvar_95_limit=0.15
        )
        self.assertFalse(infeas["constraint_set_feasible"])
        self.assertEqual(infeas["ic_decision"], "INFEASIBLE_CONSTRAINTS")

        hr_def = self.port_engine.check_high_return_yet_bill_default(
            weights=cur, total_portfolio_fen=100_000_000, stress_scenario_id="GFC_2008",
            liquid_cash_outside_portfolio_fen=10_000_000, rigid_bill_fen=80_000_000,
            emergency_reserve_fen=15_000_000, portfolio_sellable_before_bill=True,
        )
        self.assertTrue(hr_def["bill_default_triggered"])
        self.assertTrue(hr_def["conservation_ok"])

    def test_valuation_dupont_dcf_and_macro_vintage(self) -> None:
        st = self.val_engine.analyze_three_statements_and_dupont(
            company_name_cn="星河精密制造", reporting_period="2024FY",
            revenue_fen=500_000_000_000, cogs_fen=300_000_000_000, operating_expense_fen=100_000_000_000,
            interest_expense_fen=10_000_000_000, tax_expense_fen=22_500_000_000,
            depreciation_amort_fen=25_000_000_000, working_capital_change_fen=12_500_000_000,
            capex_fen=30_000_000_000, cff_fen=-15_000_000_000, opening_cash_fen=40_000_000_000,
            total_assets_fen=400_000_000_000, current_assets_fen=160_000_000_000, inventory_fen=40_000_000_000,
            total_liabilities_fen=160_000_000_000, current_liabilities_fen=80_000_000_000,
            shareholders_equity_fen=240_000_000_000,
        )
        self.assertTrue(st["balance_sheet_balanced"])
        self.assertTrue(st["cash_flow_reconciled"])
        self.assertTrue(st["dupont_identity_ok"])
        self.assertEqual(st["net_income_fen"], 67_500_000_000)

        dcf = self.val_engine.compute_dcf_and_multiples(
            base_fcf_fen=50_000_000_000, growth_rate_5y=0.08, terminal_growth_rate=0.025, wacc=0.09,
            net_debt_fen=40_000_000_000, shares_outstanding=100_000_000, current_price_fen=8_000,
            net_income_fen=-5_000_000_000, ebitda_fen=80_000_000_000, book_equity_fen=200_000_000_000,
            peer_median_pe=18.5,
        )
        self.assertIsNone(dcf["pe_ratio"])
        self.assertEqual(dcf["pe_status"], "negative_or_zero_earnings_na")

        mv_pre = self.val_engine.resolve_macro_vintage(
            indicator_cn="美国季调非农新增就业", observation_period="2024-08",
            first_release_date="2024-09-06", first_release_value=14.2,
            revision_date="2024-10-04", revised_value=15.9, unit="万人", as_of_date="2024-09-20"
        )
        self.assertEqual(mv_pre["status"], "first_release_vintage")
        self.assertEqual(mv_pre["visible_value"], 14.2)

    def test_tool_replay_strict_whitelist_and_faults(self) -> None:
        schemas = self.tool_engine.get_tool_schemas(sorted(CANONICAL_TOOL_NAMES))
        self.assertEqual(len(schemas), 10)
        tc, msg, rec = self.tool_engine.replay_call(
            tool_name="get_instrument_snapshot",
            arguments={"symbol": "510300", "trade_date": "2024-05-15"},
            household_id="HH-1", account_id="ACC-1", request_id="REQ-1", as_of_date="2024-05-15",
        )
        self.assertEqual(rec["result"]["management_fee_bps"], 50)
        self.assertEqual(rec["result"]["custody_fee_bps"], 10)
        self.assertEqual(msg["tool_call_id"], tc["id"])

        _, _, rec_fault = self.tool_engine.replay_call(
            tool_name="get_account_snapshot",
            arguments={"account_id": "ACC-1"},
            household_id="HH-1", account_id="ACC-1", request_id="REQ-2", as_of_date="2025-05-15",
            fault_mode="timeout",
        )
        self.assertEqual(rec_fault["status"], "timeout")

    def test_warehouse_v2_pit_bridge_apis(self) -> None:
        # 2026 official SZSE holiday skipping: Spring Festival 2026-02-15..2026-02-23 -> reopen 2026-02-24
        cn_hol = self.bridge.get_settlement_schedule("CN", "equity_etf", "2026-02-13")
        self.assertEqual(cn_hol["withdrawable_date"], "2026-02-24")
        # 2026 official NYSE holiday & early close
        us_early = self.bridge.get_market_calendar_info("US", "2026-11-27")
        self.assertTrue(us_early["is_trading_day"])
        self.assertTrue(us_early["is_early_close"])
        # Real ALFRED bitemporal revision
        rev = self.bridge.get_macro_revision_history("PAYEMS", "2025-08-01")
        self.assertTrue(rev["found"])
        self.assertGreaterEqual(rev["vintage_count"], 2)
        # Real FOMC statements PIT
        fomc = self.bridge.get_fomc_statements_as_of("2025-12-31", limit=2)
        self.assertGreaterEqual(fomc["count"], 1)
        self.assertTrue(all(ev["release_date"] <= "2025-12-31" for ev in fomc["statements"]))
        # Real BIS policy rate PIT
        bis_us = self.bridge.get_bis_policy_rate_as_of("US", "2025-12-31")
        self.assertTrue(bis_us["found"])
        # Real Fed H.10 FX PIT
        fx = self.bridge.get_fx_rate_as_of("USD/CNY", "2025-12-31")
        self.assertTrue(fx["found"])
        # Real Ken French 5F+Mom window
        ff = self.bridge.get_factor_returns_window("2024-01-01", "2024-12-31", freq="monthly")
        self.assertGreaterEqual(ff["row_count"], 10)
        # Real SEC EDGAR XBRL PIT (filed_date <= as_of_date)
        sec = self.bridge.get_company_financials_as_of("AAPL", "2025-06-30", form="10-K")
        self.assertTrue(sec["found"])
        self.assertLessEqual(sec["latest_filing"]["filed_date"], "2025-06-30")
        self.assertTrue(bool(sec["latest_filing"]["accession_number"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
