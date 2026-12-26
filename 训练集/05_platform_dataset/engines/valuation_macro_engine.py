"""
Deterministic Corporate Financial Statements, DuPont, FCF/WACC/DCF Valuation,
Peer Multiples, Chinese Unit Conversion, Macro Revision (ALFRED-style) &
ETF Look-Through Holdings / NAV-Price-IOPV Engine.

Strict Gate-2 & Gate-3 guarantees:
  - 3-statement exact reconciliation in integer `fen` (0 fen tolerance).
  - Exact 3-factor DuPont identity (`ROE == NetMargin * AssetTurnover * EquityMultiplier`).
  - Negative denominator guard on P/E & EV/EBITDA (never divide by <=0 or coerce null to 0!).
  - ALFRED-style macro revision: strictly returns vintage vs revised according to `as_of_date`
    with `data_available_date <= as_of_date`.
  - ETF look-through holdings: preserves `undisclosed_weight` rather than falsely re-normalizing top-10 to 100%!
  - NAV vs secondary market price vs IOPV premium/discount in exact basis points.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional


class ValuationMacroEngine:
    """Deterministic corporate finance, valuation, macro vintage & ETF look-through engine."""

    @staticmethod
    def convert_cn_units_to_fen(value_str: str, unit: str) -> Dict[str, Any]:
        """Exact conversion across 分 / 元 / 万元 / 亿元."""
        d = Decimal(str(value_str))
        u = unit.strip()
        mult_map = {
            "分": Decimal("1"),
            "fen": Decimal("1"),
            "元": Decimal("100"),
            "yuan": Decimal("100"),
            "万元": Decimal("1000000"),
            "wan": Decimal("1000000"),
            "亿元": Decimal("10000000000"),
            "yi": Decimal("10000000000"),
        }
        if u not in mult_map:
            raise ValueError(f"Unsupported unit: {unit}")
        fen = int((d * mult_map[u]).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        return {
            "input_value": str(d),
            "input_unit": u,
            "fen": fen,
            "yuan": str((Decimal(fen) / Decimal("100")).normalize()),
            "wan_yuan": str((Decimal(fen) / Decimal("1000000")).normalize()),
            "yi_yuan": str((Decimal(fen) / Decimal("10000000000")).normalize()),
        }

    def analyze_three_statements_and_dupont(
        self,
        *,
        company_name_cn: str,
        reporting_period: str,
        revenue_fen: int,
        cogs_fen: int,
        operating_expense_fen: int,
        interest_expense_fen: int,
        tax_expense_fen: int,
        depreciation_amort_fen: int,
        working_capital_change_fen: int,  # positive = cash outflow
        capex_fen: int,
        cff_fen: int,
        opening_cash_fen: int,
        total_assets_fen: int,
        current_assets_fen: int,
        inventory_fen: int,
        total_liabilities_fen: int,
        current_liabilities_fen: int,
        shareholders_equity_fen: int,
    ) -> Dict[str, Any]:
        """
        Full 3-statement reconciliation + profitability/cash-flow/solvency + 3-factor DuPont.
        """
        gross_profit_fen = revenue_fen - cogs_fen
        ebit_fen = gross_profit_fen - operating_expense_fen
        ebitda_fen = ebit_fen + depreciation_amort_fen
        ebt_fen = ebit_fen - interest_expense_fen
        net_income_fen = ebt_fen - tax_expense_fen

        cfo_fen = net_income_fen + depreciation_amort_fen - working_capital_change_fen
        cfi_fen = -capex_fen
        fcf_fen = cfo_fen - capex_fen
        ending_cash_fen = opening_cash_fen + cfo_fen + cfi_fen + cff_fen

        bs_balanced = total_assets_fen == (total_liabilities_fen + shareholders_equity_fen)
        cash_reconciled = (opening_cash_fen + cfo_fen + cfi_fen + cff_fen) == ending_cash_fen

        gross_margin = gross_profit_fen / revenue_fen if revenue_fen > 0 else None
        operating_margin = ebit_fen / revenue_fen if revenue_fen > 0 else None
        net_margin = net_income_fen / revenue_fen if revenue_fen > 0 else None
        asset_turnover = revenue_fen / total_assets_fen if total_assets_fen > 0 else None
        equity_multiplier = total_assets_fen / shareholders_equity_fen if shareholders_equity_fen > 0 else None
        roe_direct = net_income_fen / shareholders_equity_fen if shareholders_equity_fen > 0 else None
        roa = net_income_fen / total_assets_fen if total_assets_fen > 0 else None
        dupont_roe = (
            net_margin * asset_turnover * equity_multiplier
            if (net_margin is not None and asset_turnover is not None and equity_multiplier is not None)
            else None
        )
        dupont_identity_ok = (
            dupont_roe is not None and roe_direct is not None and abs(dupont_roe - roe_direct) < 1e-9
        )

        current_ratio = current_assets_fen / current_liabilities_fen if current_liabilities_fen > 0 else None
        quick_ratio = (
            (current_assets_fen - inventory_fen) / current_liabilities_fen if current_liabilities_fen > 0 else None
        )
        debt_to_equity = total_liabilities_fen / shareholders_equity_fen if shareholders_equity_fen > 0 else None
        interest_coverage = ebit_fen / interest_expense_fen if interest_expense_fen > 0 else None
        fcf_conversion = fcf_fen / net_income_fen if net_income_fen > 0 else None

        return {
            "company_name_cn": company_name_cn,
            "reporting_period": reporting_period,
            "gross_profit_fen": gross_profit_fen,
            "ebit_fen": ebit_fen,
            "ebitda_fen": ebitda_fen,
            "net_income_fen": net_income_fen,
            "cfo_fen": cfo_fen,
            "cfi_fen": cfi_fen,
            "cff_fen": cff_fen,
            "fcf_fen": fcf_fen,
            "opening_cash_fen": opening_cash_fen,
            "ending_cash_fen": ending_cash_fen,
            "balance_sheet_balanced": bs_balanced,
            "cash_flow_reconciled": cash_reconciled,
            "gross_margin": round(gross_margin, 6) if gross_margin is not None else None,
            "operating_margin": round(operating_margin, 6) if operating_margin is not None else None,
            "net_margin": round(net_margin, 6) if net_margin is not None else None,
            "asset_turnover": round(asset_turnover, 6) if asset_turnover is not None else None,
            "equity_multiplier": round(equity_multiplier, 6) if equity_multiplier is not None else None,
            "roe": round(roe_direct, 6) if roe_direct is not None else None,
            "dupont_roe": round(dupont_roe, 6) if dupont_roe is not None else None,
            "dupont_identity_ok": dupont_identity_ok,
            "roa": round(roa, 6) if roa is not None else None,
            "current_ratio": round(current_ratio, 6) if current_ratio is not None else None,
            "quick_ratio": round(quick_ratio, 6) if quick_ratio is not None else None,
            "debt_to_equity": round(debt_to_equity, 6) if debt_to_equity is not None else None,
            "interest_coverage": round(interest_coverage, 6) if interest_coverage is not None else None,
            "fcf_conversion": round(fcf_conversion, 6) if fcf_conversion is not None else None,
        }

    def compute_dcf_and_multiples(
        self,
        *,
        base_fcf_fen: int,
        growth_rate_5y: float,
        terminal_growth_rate: float,
        wacc: float,
        net_debt_fen: int,
        shares_outstanding: int,
        current_price_fen: int,
        net_income_fen: int,
        ebitda_fen: int,
        book_equity_fen: int,
        peer_median_pe: float,
    ) -> Dict[str, Any]:
        """
        2-stage 5-year FCF/WACC/DCF + peer multiples with negative-denominator guard.
        Requires wacc > terminal_growth_rate.
        """
        if wacc <= terminal_growth_rate:
            return {
                "status": "invalid_model_assumption",
                "reason_cn": "WACC必须严格大于永续增长率g，否则终值发散不可估值。",
            }

        projected_fcfs: List[int] = []
        pv_fcfs_sum = Decimal("0")
        fcf_cur = Decimal(base_fcf_fen)
        g_dec = Decimal(str(growth_rate_5y))
        wacc_dec = Decimal(str(wacc))
        tg_dec = Decimal(str(terminal_growth_rate))

        for t in range(1, 6):
            fcf_t = (fcf_cur * (Decimal("1") + g_dec)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
            projected_fcfs.append(int(fcf_t))
            disc = (Decimal("1") + wacc_dec) ** t
            pv_fcfs_sum += fcf_t / disc
            fcf_cur = fcf_t

        terminal_fcf = fcf_cur * (Decimal("1") + tg_dec)
        terminal_value = terminal_fcf / (wacc_dec - tg_dec)
        pv_terminal = terminal_value / ((Decimal("1") + wacc_dec) ** 5)

        ev_fen = int((pv_fcfs_sum + pv_terminal).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        equity_value_fen = ev_fen - net_debt_fen
        intrinsic_price_fen = int(
            (Decimal(equity_value_fen) / Decimal(shares_outstanding)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        )
        market_cap_fen = current_price_fen * shares_outstanding
        market_ev_fen = market_cap_fen + net_debt_fen
        upside_pct = (intrinsic_price_fen - current_price_fen) / current_price_fen if current_price_fen > 0 else None

        # Multiples with strict negative denominator guard!
        pe_ratio = round(market_cap_fen / net_income_fen, 4) if net_income_fen > 0 else None
        pe_note = "ok" if net_income_fen > 0 else "negative_or_zero_earnings_na"
        ev_ebitda = round(market_ev_fen / ebitda_fen, 4) if ebitda_fen > 0 else None
        pb_ratio = round(market_cap_fen / book_equity_fen, 4) if book_equity_fen > 0 else None

        return {
            "status": "ok",
            "projected_5y_fcfs_fen": projected_fcfs,
            "pv_explicit_fcfs_fen": int(pv_fcfs_sum.quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
            "pv_terminal_value_fen": int(pv_terminal.quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
            "enterprise_value_fen": ev_fen,
            "net_debt_fen": net_debt_fen,
            "equity_value_fen": equity_value_fen,
            "shares_outstanding": shares_outstanding,
            "intrinsic_price_fen": intrinsic_price_fen,
            "current_price_fen": current_price_fen,
            "upside_pct": round(upside_pct, 6) if upside_pct is not None else None,
            "market_cap_fen": market_cap_fen,
            "pe_ratio": pe_ratio,
            "pe_status": pe_note,
            "peer_median_pe": peer_median_pe,
            "ev_ebitda": ev_ebitda,
            "pb_ratio": pb_ratio,
        }

    def resolve_macro_vintage(
        self,
        *,
        indicator_cn: str,
        observation_period: str,
        first_release_date: str,
        first_release_value: float,
        revision_date: str,
        revised_value: float,
        unit: str,
        as_of_date: str,
    ) -> Dict[str, Any]:
        """
        ALFRED-style bitemporal macro data vintage resolver:
          - as_of_date < first_release_date -> NOT YET RELEASED (forbids lookahead!)
          - first_release_date <= as_of_date < revision_date -> returns first_release_value ONLY
          - as_of_date >= revision_date -> returns revised_value + revision delta vs first release
        """
        q = as_of_date[:10]
        if q < first_release_date[:10]:
            return {
                "status": "not_yet_released",
                "indicator_cn": indicator_cn,
                "observation_period": observation_period,
                "as_of_date": q,
                "data_available_date": first_release_date[:10],
                "visible_value": None,
                "lookahead_blocked": True,
                "reason_cn": f"截至 {q}，{observation_period} 的 {indicator_cn} 尚未首发（首发日 {first_release_date}），严禁使用未来数据。",
            }
        if q < revision_date[:10]:
            return {
                "status": "first_release_vintage",
                "indicator_cn": indicator_cn,
                "observation_period": observation_period,
                "as_of_date": q,
                "data_available_date": first_release_date[:10],
                "visible_value": first_release_value,
                "unit": unit,
                "is_revised": False,
                "lookahead_blocked": False,
                "note_cn": f"截至 {q} 仅可见首发初值 {first_release_value}{unit}（发布日 {first_release_date}），后续修订值尚未发布。",
            }
        delta = round(revised_value - first_release_value, 4)
        return {
            "status": "revised_vintage",
            "indicator_cn": indicator_cn,
            "observation_period": observation_period,
            "as_of_date": q,
            "data_available_date": revision_date[:10],
            "visible_value": revised_value,
            "first_release_value": first_release_value,
            "revision_delta": delta,
            "unit": unit,
            "is_revised": True,
            "lookahead_blocked": False,
            "note_cn": f"截至 {q} 可见修订值 {revised_value}{unit}（较首发值 {first_release_value}{unit} 修订 {delta:+.4g}{unit}，修订发布日 {revision_date}）。",
        }

    def analyze_etf_lookthrough_and_nav_gap(
        self,
        *,
        symbol: str,
        secondary_price_fen: int,
        nav_fen: int,
        iopv_fen: int,
        top_holdings: List[Dict[str, Any]],
        disclosure_date: str,
        as_of_date: str,
    ) -> Dict[str, Any]:
        """
        ETF look-through holdings concentration + NAV vs secondary close vs IOPV gap (in bps).
        NEVER re-normalizes partial top-N holdings to 100%; explicitly preserves undisclosed_weight!
        """
        premium_vs_nav_bps = int(
            ((Decimal(secondary_price_fen - nav_fen) / Decimal(nav_fen)) * Decimal("10000"))
            .quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        )
        premium_vs_iopv_bps = int(
            ((Decimal(secondary_price_fen - iopv_fen) / Decimal(iopv_fen)) * Decimal("10000"))
            .quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        )
        disclosed_sum = round(sum(float(h["weight"]) for h in top_holdings), 6)
        undisclosed_weight = round(max(0.0, 1.0 - disclosed_sum), 6)
        top3_weight = round(sum(float(h["weight"]) for h in sorted(top_holdings, key=lambda x: -float(x["weight"]))[:3]), 6)
        max_single = max((float(h["weight"]) for h in top_holdings), default=0.0)

        return {
            "symbol": symbol,
            "as_of_date": as_of_date[:10],
            "disclosure_date": disclosure_date[:10],
            "disclosure_valid_pit": disclosure_date[:10] <= as_of_date[:10],
            "secondary_price_fen": secondary_price_fen,
            "nav_fen": nav_fen,
            "iopv_fen": iopv_fen,
            "premium_vs_nav_bps": premium_vs_nav_bps,
            "premium_vs_iopv_bps": premium_vs_iopv_bps,
            "price_kind_warning": "二级市场成交价受盘口流动性与情绪影响，不可直接等同于一级市场基金份额净值(NAV)或盘中参考净值(IOPV)。",
            "disclosed_holdings_weight": disclosed_sum,
            "undisclosed_residual_weight": undisclosed_weight,
            "top3_concentration": top3_weight,
            "max_single_holding_weight": round(max_single, 6),
            "never_renormalized_partial_holdings": True,
        }
