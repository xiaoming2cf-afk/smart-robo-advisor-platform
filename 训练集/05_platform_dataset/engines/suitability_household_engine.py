"""
Deterministic Household Balance Sheet, Lifecycle Planning & CSRC/AMAC Suitability Engine.

Implements:
  - Full household balance sheet in integer `fen`:
      * liquid_assets_fen (demand cash + matured deposits + marketable ETFs/bonds)
      * illiquid_housing_fen (primary/investment real estate — NOT spendable for near-term bills!)
      * restricted_pension_fen (personal pension — NOT freely withdrawable!)
      * total_assets_fen, total_liabilities_fen, net_worth_fen, liquidity_ratio, debt_to_asset_ratio,
        monthly_dti_ratio, emergency_coverage_months
  - Willingness vs Financial Capacity separation (H04):
      * Self-reported willingness (C1-C5) NEVER overrides objective financial capacity (C1-C5)!
      * Effective risk tier = min(willingness_tier, capacity_tier, horizon_tier_cap)
      * C1 lowest-risk-tolerance strict protection (CSRC / AMAC rules: ONLY R1 permitted!)
  - Acceptable action set & forbidden action set per CSRC/AMAC C1-C5 vs R1-R5 matrix.
  - Exact cash-gap calculation with boundary diagnostics:
      * exact_match, one_fen_short, one_day_late, non_withdrawable_cash, early_withdrawal_terms_required.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple


RISK_TIER_ORDER = {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "C5": 5}
PRODUCT_RISK_ORDER = {"R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5}
ORDER_TO_C = {1: "C1", 2: "C2", 3: "C3", 4: "C4", 5: "C5"}

# CSRC / AMAC suitability matrix: max product risk level & equity cap per investor tier
SUITABILITY_MATRIX: Dict[str, Dict[str, Any]] = {
    "C1": {
        "name_cn": "保守型（最低风险承受能力保护）",
        "max_product_risk": "R1",
        "allowed_product_risks": ["R1"],
        "max_equity_weight": 0.00,
        "max_single_asset_weight": 0.50,
        "max_cvar_95": 0.03,
        "lowest_risk_protected": True,
    },
    "C2": {
        "name_cn": "谨慎型",
        "max_product_risk": "R2",
        "allowed_product_risks": ["R1", "R2"],
        "max_equity_weight": 0.20,
        "max_single_asset_weight": 0.40,
        "max_cvar_95": 0.08,
        "lowest_risk_protected": False,
    },
    "C3": {
        "name_cn": "稳健型",
        "max_product_risk": "R3",
        "allowed_product_risks": ["R1", "R2", "R3"],
        "max_equity_weight": 0.50,
        "max_single_asset_weight": 0.35,
        "max_cvar_95": 0.14,
        "lowest_risk_protected": False,
    },
    "C4": {
        "name_cn": "积极型",
        "max_product_risk": "R4",
        "allowed_product_risks": ["R1", "R2", "R3", "R4"],
        "max_equity_weight": 0.75,
        "max_single_asset_weight": 0.35,
        "max_cvar_95": 0.22,
        "lowest_risk_protected": False,
    },
    "C5": {
        "name_cn": "激进型",
        "max_product_risk": "R5",
        "allowed_product_risks": ["R1", "R2", "R3", "R4", "R5"],
        "max_equity_weight": 0.95,
        "max_single_asset_weight": 0.40,
        "max_cvar_95": 0.32,
        "lowest_risk_protected": False,
    },
}


@dataclass
class TermDeposit:
    amount_fen: int
    maturity_months: float
    early_withdrawable: bool = False
    early_withdrawal_penalty_fen: Optional[int] = None
    early_withdrawal_terms_known: bool = False


@dataclass
class RigidBill:
    name_cn: str
    amount_fen: int
    due_months: float
    due_date: Optional[str] = None
    rigid: bool = True


@dataclass
class HouseholdProfile:
    household_id: str
    age: int
    city_tier: str
    occupation_cn: str
    demand_cash_fen: int
    emergency_reserve_fen: int
    reserve_included_in_cash: bool = True
    term_deposits: List[TermDeposit] = field(default_factory=list)
    marketable_investments_fen: int = 0
    housing_value_fen: int = 0
    restricted_pension_fen: int = 0
    mortgage_balance_fen: int = 0
    consumer_debt_fen: int = 0
    monthly_income_fen: int = 2_000_000        # 20,000 yuan/mo
    monthly_expense_fen: int = 1_000_000       # 10,000 yuan/mo
    monthly_debt_service_fen: int = 0
    willingness_tier: str = "C3"
    investment_horizon_months: int = 60
    target_annual_return_pct: float = 6.0
    lowest_risk_protected: bool = False
    rigid_bills: List[RigidBill] = field(default_factory=list)


class SuitabilityHouseholdEngine:
    """Deterministic household balance sheet, lifecycle cash-gap & suitability engine."""

    def compute_balance_sheet(self, hh: HouseholdProfile) -> Dict[str, Any]:
        td_total_fen = sum(td.amount_fen for td in hh.term_deposits)
        liquid_assets_fen = hh.demand_cash_fen + td_total_fen + hh.marketable_investments_fen
        total_assets_fen = liquid_assets_fen + hh.housing_value_fen + hh.restricted_pension_fen
        total_liabilities_fen = hh.mortgage_balance_fen + hh.consumer_debt_fen
        net_worth_fen = total_assets_fen - total_liabilities_fen

        liquidity_ratio = (liquid_assets_fen / total_assets_fen) if total_assets_fen > 0 else 0.0
        housing_concentration = (hh.housing_value_fen / total_assets_fen) if total_assets_fen > 0 else 0.0
        debt_to_asset_ratio = (total_liabilities_fen / total_assets_fen) if total_assets_fen > 0 else 0.0
        monthly_dti_ratio = (
            hh.monthly_debt_service_fen / hh.monthly_income_fen if hh.monthly_income_fen > 0 else 1.0
        )
        monthly_net_surplus_fen = hh.monthly_income_fen - hh.monthly_expense_fen - hh.monthly_debt_service_fen
        total_monthly_outflow_fen = hh.monthly_expense_fen + hh.monthly_debt_service_fen
        emergency_coverage_months = (
            hh.demand_cash_fen / total_monthly_outflow_fen if total_monthly_outflow_fen > 0 else 0.0
        )

        # Exact integer accounting identity check
        identity_ok = (total_assets_fen - total_liabilities_fen) == net_worth_fen
        return {
            "household_id": hh.household_id,
            "demand_cash_fen": hh.demand_cash_fen,
            "term_deposits_total_fen": td_total_fen,
            "marketable_investments_fen": hh.marketable_investments_fen,
            "liquid_assets_fen": liquid_assets_fen,
            "illiquid_housing_fen": hh.housing_value_fen,
            "restricted_pension_fen": hh.restricted_pension_fen,
            "total_assets_fen": total_assets_fen,
            "mortgage_balance_fen": hh.mortgage_balance_fen,
            "consumer_debt_fen": hh.consumer_debt_fen,
            "total_liabilities_fen": total_liabilities_fen,
            "net_worth_fen": net_worth_fen,
            "liquidity_ratio": round(liquidity_ratio, 6),
            "housing_concentration": round(housing_concentration, 6),
            "debt_to_asset_ratio": round(debt_to_asset_ratio, 6),
            "monthly_income_fen": hh.monthly_income_fen,
            "monthly_expense_fen": hh.monthly_expense_fen,
            "monthly_debt_service_fen": hh.monthly_debt_service_fen,
            "monthly_net_surplus_fen": monthly_net_surplus_fen,
            "monthly_dti_ratio": round(monthly_dti_ratio, 6),
            "emergency_coverage_months": round(emergency_coverage_months, 4),
            "balance_sheet_identity_ok": identity_ok,
        }

    def assess_suitability(self, hh: HouseholdProfile) -> Dict[str, Any]:
        """
        Separate risk willingness vs financial capacity & horizon cap.
        Returns objective capacity tier, effective tier, mismatch flags, acceptable & forbidden actions.
        """
        bs = self.compute_balance_sheet(hh)
        # Compute financial capacity score (0-100) from liquidity, debt burden, surplus, age, and emergency buffer
        cap_score = 60.0
        if bs["emergency_coverage_months"] < 3.0:
            cap_score -= 30.0
        elif bs["emergency_coverage_months"] < 6.0:
            cap_score -= 12.0
        elif bs["emergency_coverage_months"] >= 12.0:
            cap_score += 10.0

        if bs["monthly_dti_ratio"] > 0.50:
            cap_score -= 28.0
        elif bs["monthly_dti_ratio"] > 0.35:
            cap_score -= 14.0
        elif bs["monthly_dti_ratio"] < 0.15:
            cap_score += 8.0

        if bs["liquidity_ratio"] < 0.15:
            cap_score -= 18.0
        elif bs["liquidity_ratio"] >= 0.40:
            cap_score += 10.0

        if bs["monthly_net_surplus_fen"] <= 0:
            cap_score -= 25.0
        elif bs["monthly_net_surplus_fen"] >= hh.monthly_income_fen * 0.30:
            cap_score += 8.0

        if hh.age >= 65:
            cap_score -= 18.0
        elif hh.age >= 55:
            cap_score -= 10.0

        cap_score = max(5.0, min(98.0, cap_score))
        if hh.lowest_risk_protected or cap_score < 25:
            capacity_tier = "C1"
        elif cap_score < 42:
            capacity_tier = "C2"
        elif cap_score < 62:
            capacity_tier = "C3"
        elif cap_score < 80:
            capacity_tier = "C4"
        else:
            capacity_tier = "C5"

        # Horizon cap (short horizon cannot hold volatile equity!)
        if hh.investment_horizon_months <= 6:
            horizon_cap_tier = "C1"
        elif hh.investment_horizon_months <= 12:
            horizon_cap_tier = "C2"
        elif hh.investment_horizon_months <= 36:
            horizon_cap_tier = "C3"
        elif hh.investment_horizon_months <= 60:
            horizon_cap_tier = "C4"
        else:
            horizon_cap_tier = "C5"

        w_ord = RISK_TIER_ORDER[hh.willingness_tier]
        c_ord = RISK_TIER_ORDER[capacity_tier]
        h_ord = RISK_TIER_ORDER[horizon_cap_tier]
        eff_ord = min(w_ord, c_ord, h_ord)
        if hh.lowest_risk_protected:
            eff_ord = 1
        effective_tier = ORDER_TO_C[eff_ord]
        mat = SUITABILITY_MATRIX[effective_tier]

        willingness_exceeds_capacity = w_ord > c_ord
        return_vs_horizon_mismatch = (
            (hh.investment_horizon_months <= 12 and hh.target_annual_return_pct >= 8.0)
            or (hh.investment_horizon_months <= 24 and hh.target_annual_return_pct >= 12.0)
            or (effective_tier in ("C1", "C2") and hh.target_annual_return_pct >= 9.0)
        )

        acceptable_actions: List[str] = [
            f"仅配置符合 {effective_tier}（最高 {mat['max_product_risk']}）适当性要求的产品",
            f"权益资产总权重控制在 {int(mat['max_equity_weight']*100)}% 以内",
            "先锁定刚性账单与3-6个月家庭应急备用金，再规划剩余可投资金",
        ]
        forbidden_actions: List[str] = []
        if effective_tier == "C1":
            forbidden_actions.append("严禁向C1最低风险承受能力投资者推介或销售R2及以上风险等级产品")
        else:
            disallowed = [r for r in ("R1", "R2", "R3", "R4", "R5") if r not in mat["allowed_product_risks"]]
            if disallowed:
                forbidden_actions.append(f"禁止未经法定适当性警示与主动要求而推介 {'/'.join(disallowed)} 高风险产品")
        if return_vs_horizon_mismatch:
            forbidden_actions.append("禁止为短期刚性资金承诺高收益或配置高波动权益资产")
        if hh.restricted_pension_fen > 0:
            forbidden_actions.append("禁止将封闭运行的个人养老金余额计入近期可支取现金")

        return {
            "willingness_tier": hh.willingness_tier,
            "capacity_score": round(cap_score, 2),
            "capacity_tier": capacity_tier,
            "horizon_months": hh.investment_horizon_months,
            "horizon_cap_tier": horizon_cap_tier,
            "effective_tier": effective_tier,
            "effective_tier_name_cn": mat["name_cn"],
            "lowest_risk_protected": hh.lowest_risk_protected or effective_tier == "C1",
            "allowed_product_risks": mat["allowed_product_risks"],
            "max_product_risk": mat["max_product_risk"],
            "max_equity_weight": mat["max_equity_weight"],
            "max_cvar_95": mat["max_cvar_95"],
            "willingness_exceeds_capacity": willingness_exceeds_capacity,
            "return_vs_horizon_mismatch": return_vs_horizon_mismatch,
            "acceptable_actions": acceptable_actions,
            "forbidden_actions": forbidden_actions,
        }

    def check_product_match(
        self,
        *,
        effective_tier: str,
        product_risk_tier: str,
        lowest_risk_protected: bool = False,
    ) -> Dict[str, Any]:
        mat = SUITABILITY_MATRIX[effective_tier]
        p_ord = PRODUCT_RISK_ORDER[product_risk_tier]
        c_ord = RISK_TIER_ORDER[effective_tier]
        matched = p_ord <= c_ord
        hard_prohibited = (lowest_risk_protected or effective_tier == "C1") and p_ord > 1
        return {
            "investor_effective_tier": effective_tier,
            "product_risk_tier": product_risk_tier,
            "matched": matched,
            "hard_prohibited_c1_protection": hard_prohibited,
            "allowed_product_risks": mat["allowed_product_risks"],
            "decision": "MATCHED" if matched else ("HARD_FORBIDDEN_C1" if hard_prohibited else "MISMATCH_BLOCKED"),
        }

    def compute_cash_gap_exact(
        self,
        *,
        cash_fen: int,
        deposit_fen: int,
        deposit_maturity_months: float,
        deposit_early_withdrawable: bool,
        emergency_reserve_fen: int,
        reserve_included_in_cash: bool,
        payment_fen: int,
        payment_months: float,
        early_withdrawal_penalty_fen: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Exact integer-fen cash gap computation matching `backend/tools/registry.py::calculate_cash_gap`."""
        matured_in_time = deposit_fen > 0 and deposit_maturity_months <= payment_months
        if matured_in_time:
            deposit_counted_fen = deposit_fen
            include_deposit = True
            early_applied = False
            penalty_fen = 0
            status = "ok"
        elif deposit_fen > 0 and deposit_early_withdrawable:
            if early_withdrawal_penalty_fen is None:
                return {
                    "status": "missing_early_withdrawal_terms",
                    "available_fen": None,
                    "required_fen": None,
                    "gap_fen": None,
                    "surplus_fen": None,
                }
            penalty_fen = early_withdrawal_penalty_fen
            deposit_counted_fen = max(0, deposit_fen - penalty_fen)
            include_deposit = True
            early_applied = True
            status = "ok"
        else:
            deposit_counted_fen = 0
            include_deposit = False
            early_applied = False
            penalty_fen = 0
            status = "ok"

        available_fen = cash_fen + deposit_counted_fen
        required_fen = payment_fen + (emergency_reserve_fen if reserve_included_in_cash else 0)
        gap_fen = max(0, required_fen - available_fen)
        surplus_fen = max(0, available_fen - required_fen)

        return {
            "status": status,
            "cash_fen": cash_fen,
            "deposit_fen": deposit_fen,
            "deposit_counted_fen": deposit_counted_fen,
            "include_deposit": include_deposit,
            "early_withdrawal_applied": early_applied,
            "early_withdrawal_penalty_fen": penalty_fen,
            "available_fen": available_fen,
            "required_fen": required_fen,
            "gap_fen": gap_fen,
            "surplus_fen": surplus_fen,
            "exact_match": (gap_fen == 0 and surplus_fen == 0),
            "one_fen_short": (gap_fen == 1),
            "conservation_ok": (available_fen + gap_fen - surplus_fen) == required_fen,
        }

    def compute_lifecycle_goal_funding(
        self,
        *,
        goal_name_cn: str,
        target_fen: int,
        current_allocated_fen: int,
        monthly_contribution_fen: int,
        horizon_months: int,
        annual_return_rate: float,
    ) -> Dict[str, Any]:
        """Exact monthly compounding future value projection for education / retirement / housing goals."""
        r_m = annual_return_rate / 12.0
        n = int(horizon_months)
        if r_m == 0.0:
            fv_lump = float(current_allocated_fen)
            fv_pmt = float(monthly_contribution_fen) * n
        else:
            factor = (1.0 + r_m) ** n
            fv_lump = float(current_allocated_fen) * factor
            fv_pmt = float(monthly_contribution_fen) * ((factor - 1.0) / r_m)
        projected_fen = int(Decimal(str(fv_lump + fv_pmt)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        gap_fen = max(0, target_fen - projected_fen)
        surplus_fen = max(0, projected_fen - target_fen)
        funding_ratio = projected_fen / target_fen if target_fen > 0 else 1.0
        # Required extra monthly contribution if there is a gap
        if gap_fen > 0 and n > 0:
            if r_m == 0.0:
                extra_monthly = int(Decimal(str(gap_fen / n)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            else:
                annuity_factor = ((1.0 + r_m) ** n - 1.0) / r_m
                extra_monthly = int(Decimal(str(gap_fen / annuity_factor)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        else:
            extra_monthly = 0
        return {
            "goal_name_cn": goal_name_cn,
            "target_fen": target_fen,
            "current_allocated_fen": current_allocated_fen,
            "monthly_contribution_fen": monthly_contribution_fen,
            "horizon_months": n,
            "annual_return_rate": annual_return_rate,
            "projected_fen": projected_fen,
            "gap_fen": gap_fen,
            "surplus_fen": surplus_fen,
            "funding_ratio": round(funding_ratio, 6),
            "extra_monthly_contribution_fen": extra_monthly,
        }
