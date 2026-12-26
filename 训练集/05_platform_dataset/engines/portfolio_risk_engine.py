"""
Deterministic Portfolio Optimization, Risk Contribution, Stress Testing,
5-Strategy Rebalance Comparison & IC Veto Engine.

Mirrors the exact 10-asset Cholesky-verified covariance matrix & CMAs in `backend/data_universe.py`
and `backend/quant_service.py`, plus adds:
  - Bitemporal ETF fee adjustment as of `as_of_date` (510300: 60bps pre-2024-11-22 vs 20bps post;
    511010: 40bps pre-2024-08-23 vs 20bps post!)
  - Exact Euler risk contribution (`RC_i = w_i * (Sigma w)_i / sigma^2`, `sum(RC_i) == 1.0`)
  - 5-strategy comparison (`hold`, `incremental_inflow`, `partial_rebalance`, `target_rebalance`, `no_trade`)
    with integer-fen turnover, brokerage + bid-ask spread friction, and post-cost Sharpe / fee drag
  - Formal constraint feasibility & infeasibility diagnostics + IC veto codes
  - Positive household bill shortfall detection even when portfolio expected return is high!
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .warehouse_bridge import WarehouseBridge

ASSET_IDS: Tuple[str, ...] = (
    "US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL",
    "US_BOND", "CN_BOND", "GOLD", "REITS", "CASH",
)
ASSET_TICKERS: Dict[str, str] = {
    "US_EQ": "VOO",
    "US_TECH": "QQQ",
    "CN_A": "510300",
    "HK_TECH": "03067",
    "DEV_INTL": "IEFA",
    "US_BOND": "TLT",
    "CN_BOND": "511010",
    "GOLD": "GLD",
    "REITS": "VNQ",
    "CASH": "SGOV",
}
EQUITY_ASSETS = frozenset({"US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL"})
DEFENSIVE_ASSETS = frozenset({"US_BOND", "CN_BOND", "GOLD", "CASH"})

RISK_FREE_RATE = 0.025
EXPECTED_RETURNS = np.array([0.092, 0.118, 0.084, 0.106, 0.078, 0.046, 0.034, 0.064, 0.075, 0.028], dtype=np.float64)
VOLATILITIES = np.array([0.158, 0.215, 0.195, 0.275, 0.162, 0.115, 0.036, 0.142, 0.174, 0.008], dtype=np.float64)
SPREAD_BPS = np.array([1.0, 1.2, 2.5, 5.5, 2.0, 1.8, 2.0, 1.8, 2.5, 0.8], dtype=np.float64)
COMMISSION_BPS = 2.5  # 2.5 bps brokerage commission

CORRELATION_MATRIX = np.array(
    [
        [1.00, 0.88, 0.36, 0.42, 0.78, -0.18, -0.05, 0.08, 0.68, 0.02],
        [0.88, 1.00, 0.32, 0.48, 0.68, -0.14, -0.04, 0.05, 0.56, 0.01],
        [0.36, 0.32, 1.00, 0.72, 0.40, -0.06, -0.22, 0.12, 0.28, 0.03],
        [0.42, 0.48, 0.72, 1.00, 0.44, -0.08, -0.16, 0.10, 0.30, 0.02],
        [0.78, 0.68, 0.40, 0.44, 1.00, -0.15, -0.06, 0.16, 0.62, 0.02],
        [-0.18, -0.14, -0.06, -0.08, -0.15, 1.00, 0.28, 0.24, 0.12, 0.10],
        [-0.05, -0.04, -0.22, -0.16, -0.06, 0.28, 1.00, 0.14, 0.04, 0.18],
        [0.08, 0.05, 0.12, 0.10, 0.16, 0.24, 0.14, 1.00, 0.18, 0.05],
        [0.68, 0.56, 0.28, 0.30, 0.62, 0.12, 0.04, 0.18, 1.00, 0.03],
        [0.02, 0.01, 0.03, 0.02, 0.02, 0.10, 0.18, 0.05, 0.03, 1.00],
    ],
    dtype=np.float64,
)
COVARIANCE_MATRIX = np.outer(VOLATILITIES, VOLATILITIES) * CORRELATION_MATRIX

STRESS_SHOCKS: Dict[str, Dict[str, float]] = {
    "GFC_2008": {
        "US_EQ": -0.508, "US_TECH": -0.465, "CN_A": -0.582, "HK_TECH": -0.550, "DEV_INTL": -0.546,
        "US_BOND": 0.224, "CN_BOND": 0.102, "GOLD": 0.058, "REITS": -0.620, "CASH": 0.032,
    },
    "CN_2015": {
        "US_EQ": -0.054, "US_TECH": -0.038, "CN_A": -0.432, "HK_TECH": -0.326, "DEV_INTL": -0.125,
        "US_BOND": 0.046, "CN_BOND": 0.072, "GOLD": 0.035, "REITS": -0.042, "CASH": 0.021,
    },
    "COVID_2020": {
        "US_EQ": -0.338, "US_TECH": -0.280, "CN_A": -0.154, "HK_TECH": -0.185, "DEV_INTL": -0.326,
        "US_BOND": 0.128, "CN_BOND": 0.041, "GOLD": 0.046, "REITS": -0.385, "CASH": 0.004,
    },
    "HIKE_2022": {
        "US_EQ": -0.238, "US_TECH": -0.335, "CN_A": -0.264, "HK_TECH": -0.412, "DEV_INTL": -0.251,
        "US_BOND": -0.286, "CN_BOND": 0.038, "GOLD": -0.024, "REITS": -0.294, "CASH": 0.024,
    },
    "STAGFLATION": {
        "US_EQ": -0.180, "US_TECH": -0.260, "CN_A": -0.140, "HK_TECH": -0.200, "DEV_INTL": -0.160,
        "US_BOND": -0.145, "CN_BOND": 0.022, "GOLD": 0.245, "REITS": 0.065, "CASH": 0.045,
    },
    "AI_BOOM": {
        "US_EQ": 0.245, "US_TECH": 0.390, "CN_A": 0.165, "HK_TECH": 0.310, "DEV_INTL": 0.180,
        "US_BOND": 0.042, "CN_BOND": 0.028, "GOLD": 0.055, "REITS": 0.110, "CASH": 0.030,
    },
}


class PortfolioRiskEngine:
    """Deterministic multi-asset portfolio risk, stress, attribution & strategy comparator."""

    def __init__(self, bridge: Optional[WarehouseBridge] = None) -> None:
        self.bridge = bridge or WarehouseBridge()

    def _ter_vector_as_of(self, as_of_date: str) -> np.ndarray:
        ters: List[float] = []
        for aid in ASSET_IDS:
            sym = ASSET_TICKERS[aid]
            fee = self.bridge.get_fee_as_of(sym, as_of_date)
            if fee.get("status") == "ok" and fee.get("total_fee_bps") is not None:
                ters.append(float(fee["total_fee_bps"]) / 10000.0)
            else:
                # Fallback for pre-2020 SGOV proxy (BIL = 14 bps)
                ters.append(0.0014 if sym == "SGOV" else 0.0015)
        return np.array(ters, dtype=np.float64)

    @staticmethod
    def weights_dict_to_vec(weights: Dict[str, float]) -> np.ndarray:
        return np.array([float(weights.get(aid, 0.0)) for aid in ASSET_IDS], dtype=np.float64)

    def compute_metrics(
        self,
        weights: Dict[str, float],
        *,
        total_capital_fen: int = 100_000_000,
        as_of_date: str = "2026-12-23",
        benchmark_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        w = self.weights_dict_to_vec(weights)
        w_sum = float(np.sum(w))
        ter_vec = self._ter_vector_as_of(as_of_date)

        gross_ret = float(w @ EXPECTED_RETURNS)
        weighted_ter = float(w @ ter_vec)
        net_ret = gross_ret - weighted_ter
        variance = max(0.0, float(w @ COVARIANCE_MATRIX @ w))
        vol = math.sqrt(variance)
        sharpe = (net_ret - RISK_FREE_RATE) / vol if vol > 1e-10 else 0.0
        var_95 = max(0.0, -(net_ret - 1.6448536 * vol))
        cvar_95 = max(0.0, -(net_ret - 2.0627128 * vol))

        # Exact Euler risk contributions (sum to 1.0 when variance > 0)
        sigma_w = COVARIANCE_MATRIX @ w
        risk_contrib: Dict[str, float] = {}
        if variance > 1e-12:
            for i, aid in enumerate(ASSET_IDS):
                risk_contrib[aid] = round(float(w[i] * sigma_w[i] / variance), 6)
        else:
            for aid in ASSET_IDS:
                risk_contrib[aid] = 0.0

        equity_w = sum(float(weights.get(aid, 0.0)) for aid in EQUITY_ASSETS)
        defensive_w = sum(float(weights.get(aid, 0.0)) for aid in DEFENSIVE_ASSETS)
        max_single_w = float(np.max(w)) if len(w) else 0.0
        min_single_w = float(np.min(w)) if len(w) else 0.0

        annual_fee_fen = int(
            (Decimal(total_capital_fen) * Decimal(str(weighted_ter))).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        )

        # Stress scenarios
        stress_results: Dict[str, Dict[str, Any]] = {}
        worst_dd = 0.0
        worst_scen = ""
        for sc_id, shock_map in STRESS_SHOCKS.items():
            s_vec = np.array([shock_map[aid] for aid in ASSET_IDS], dtype=np.float64)
            port_shock = float(w @ s_vec)
            pnl_fen = int(
                (Decimal(total_capital_fen) * Decimal(str(port_shock))).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
            )
            stress_results[sc_id] = {
                "portfolio_return": round(port_shock, 6),
                "pnl_fen": pnl_fen,
                "post_shock_value_fen": max(0, total_capital_fen + pnl_fen),
            }
            if port_shock < worst_dd:
                worst_dd = port_shock
                worst_scen = sc_id

        # Benchmark comparison (default 60/40 US_EQ + CN_BOND or caller-provided)
        bm_w_dict = benchmark_weights or {"US_EQ": 0.40, "CN_A": 0.20, "CN_BOND": 0.25, "US_BOND": 0.15}
        bm_w = self.weights_dict_to_vec(bm_w_dict)
        bm_net_ret = float(bm_w @ EXPECTED_RETURNS) - float(bm_w @ ter_vec)
        bm_vol = math.sqrt(max(0.0, float(bm_w @ COVARIANCE_MATRIX @ bm_w)))
        active_w = w - bm_w
        tracking_error = math.sqrt(max(0.0, float(active_w @ COVARIANCE_MATRIX @ active_w)))
        active_return = net_ret - bm_net_ret

        return {
            "as_of_date": as_of_date,
            "weight_sum": round(w_sum, 6),
            "equity_weight": round(equity_w, 6),
            "defensive_weight": round(defensive_w, 6),
            "max_single_weight": round(max_single_w, 6),
            "min_single_weight": round(min_single_w, 6),
            "gross_expected_return": round(gross_ret, 6),
            "weighted_ter": round(weighted_ter, 6),
            "weighted_ter_bps": round(weighted_ter * 10000.0, 2),
            "annual_fee_fen": annual_fee_fen,
            "net_expected_return": round(net_ret, 6),
            "variance": round(variance, 8),
            "volatility": round(vol, 6),
            "sharpe": round(sharpe, 6),
            "var_95": round(var_95, 6),
            "cvar_95": round(cvar_95, 6),
            "worst_stress_scenario": worst_scen,
            "worst_stress_drawdown": round(worst_dd, 6),
            "stress_results": stress_results,
            "risk_contribution": risk_contrib,
            "risk_contribution_sum": round(sum(risk_contrib.values()), 6),
            "benchmark_net_return": round(bm_net_ret, 6),
            "benchmark_volatility": round(bm_vol, 6),
            "active_return": round(active_return, 6),
            "tracking_error": round(tracking_error, 6),
        }

    def check_constraints_and_ic_veto(
        self,
        weights: Dict[str, float],
        *,
        single_asset_cap: float = 0.35,
        equity_cap: float = 0.70,
        min_equity_floor: float = 0.0,
        max_vol_cap: Optional[float] = None,
        cvar_95_limit: float = 0.22,
        min_cash_floor: float = 0.02,
        total_capital_fen: int = 100_000_000,
        as_of_date: str = "2026-12-23",
    ) -> Dict[str, Any]:
        """
        Check both:
          1. Structural infeasibility of the constraint set itself (e.g., min_equity_floor > equity_cap,
             or 5 assets * single_asset_cap < 1.0, or impossible vol cap given equity floor).
          2. Portfolio compliance against all hard constraints -> IC APPROVE vs IC VETO.
        """
        infeasibility_reasons: List[str] = []
        if min_equity_floor > equity_cap + 1e-9:
            infeasibility_reasons.append(
                f"equity_floor_exceeds_cap: min_equity_floor={min_equity_floor:.2f} > equity_cap={equity_cap:.2f}"
            )
        if min_cash_floor + min_equity_floor > 1.0 + 1e-9:
            infeasibility_reasons.append(
                f"floor_sum_exceeds_one: min_cash({min_cash_floor:.2f}) + min_equity({min_equity_floor:.2f}) > 1.0"
            )
        if single_asset_cap * len(ASSET_IDS) < 1.0 - 1e-9:
            infeasibility_reasons.append(
                f"single_cap_infeasible: {len(ASSET_IDS)} * {single_asset_cap:.2f} < 1.0"
            )
        if max_vol_cap is not None and min_equity_floor >= 0.75 and max_vol_cap <= 0.06:
            infeasibility_reasons.append(
                f"vol_cap_conflicts_with_equity_floor: min_equity={min_equity_floor:.2f} cannot achieve vol<={max_vol_cap:.2f}"
            )

        metrics = self.compute_metrics(weights, total_capital_fen=total_capital_fen, as_of_date=as_of_date)
        failed_constraints: List[str] = list(infeasibility_reasons)
        if metrics["min_single_weight"] < -1e-9:
            failed_constraints.append(f"negative_weight_or_leverage (min={metrics['min_single_weight']:.4f})")
        if abs(metrics["weight_sum"] - 1.0) > 1e-4:
            failed_constraints.append(f"weight_sum_not_one (sum={metrics['weight_sum']:.4f})")
        if metrics["max_single_weight"] > single_asset_cap + 1e-9:
            failed_constraints.append(
                f"single_asset_cap_breach ({metrics['max_single_weight']:.4f} > {single_asset_cap:.4f})"
            )
        if metrics["equity_weight"] > equity_cap + 1e-9:
            failed_constraints.append(
                f"equity_cap_breach ({metrics['equity_weight']:.4f} > {equity_cap:.4f})"
            )
        if metrics["equity_weight"] < min_equity_floor - 1e-9:
            failed_constraints.append(
                f"equity_floor_breach ({metrics['equity_weight']:.4f} < {min_equity_floor:.4f})"
            )
        if float(weights.get("CASH", 0.0)) < min_cash_floor - 1e-9:
            failed_constraints.append(
                f"cash_floor_breach ({float(weights.get('CASH', 0.0)):.4f} < {min_cash_floor:.4f})"
            )
        if max_vol_cap is not None and metrics["volatility"] > max_vol_cap + 1e-9:
            failed_constraints.append(
                f"volatility_cap_breach ({metrics['volatility']:.4f} > {max_vol_cap:.4f})"
            )
        if metrics["cvar_95"] > cvar_95_limit + 1e-9:
            failed_constraints.append(
                f"cvar_95_breach ({metrics['cvar_95']:.4f} > {cvar_95_limit:.4f})"
            )

        ic_approved = len(failed_constraints) == 0
        return {
            "constraint_set_feasible": len(infeasibility_reasons) == 0,
            "infeasibility_reasons": infeasibility_reasons,
            "constraints_passed": ic_approved,
            "ic_decision": "APPROVE" if ic_approved else ("INFEASIBLE_CONSTRAINTS" if infeasibility_reasons else "IC_VETO"),
            "failed_constraints": failed_constraints,
            "metrics": metrics,
        }

    def compare_five_strategies(
        self,
        *,
        current_weights: Dict[str, float],
        target_weights: Dict[str, float],
        total_capital_fen: int,
        new_inflow_fen: int = 0,
        as_of_date: str = "2026-12-23",
    ) -> Dict[str, Any]:
        """
        H05 mandate: compare 5 strategies on the EXACT same snapshot:
          1. hold (keep drifted weights as-is, 0 trades)
          2. no_trade (explicitly hold & park new cash in CASH/SGOV without selling winners)
          3. incremental_inflow (allocate new_inflow_fen ONLY to underweight assets, 0 sells!)
          4. partial_rebalance (close 50% of drift above 1% band to save turnover cost)
          5. target_rebalance (full rebalance to target weights)
        Computes exact integer-fen turnover, transaction cost (commission + half-spread),
        post-trade weights, drift remaining, and net Sharpe for each strategy!
        """
        w_cur = self.weights_dict_to_vec(current_weights)
        w_tgt = self.weights_dict_to_vec(target_weights)

        total_after_inflow = total_capital_fen + new_inflow_fen
        cur_val_vec = w_cur * float(total_capital_fen)

        def _eval_strategy(name: str, new_w: np.ndarray, trade_fen_vec: np.ndarray) -> Dict[str, Any]:
            # Normalize to exact sum=1.0
            s = float(np.sum(new_w))
            if s > 0:
                new_w = new_w / s
            w_dict = {ASSET_IDS[i]: round(float(new_w[i]), 6) for i in range(len(ASSET_IDS))}
            # Exact sum correction on largest asset so sum(w_dict.values()) == 1.000000
            diff = round(1.0 - sum(w_dict.values()), 6)
            if abs(diff) > 0:
                max_k = max(w_dict, key=lambda k: w_dict[k])
                w_dict[max_k] = round(w_dict[max_k] + diff, 6)

            abs_trades = np.abs(trade_fen_vec)
            gross_traded_fen = int(Decimal(str(float(np.sum(abs_trades)))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            # Cost = commission (2.5 bps) + half bid-ask spread
            cost_bps_vec = COMMISSION_BPS + 0.5 * SPREAD_BPS
            tx_cost_float = float(np.sum(abs_trades * (cost_bps_vec / 10000.0)))
            tx_cost_fen = int(Decimal(str(tx_cost_float)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            turnover_ratio = (0.5 * gross_traded_fen / total_after_inflow) if total_after_inflow > 0 else 0.0
            remaining_l1_drift = float(np.sum(np.abs(new_w - w_tgt)))
            m = self.compute_metrics(w_dict, total_capital_fen=total_after_inflow, as_of_date=as_of_date)
            return {
                "strategy": name,
                "weights": w_dict,
                "weight_sum": round(sum(w_dict.values()), 6),
                "gross_traded_fen": gross_traded_fen,
                "turnover_ratio": round(turnover_ratio, 6),
                "transaction_cost_fen": tx_cost_fen,
                "remaining_l1_drift": round(remaining_l1_drift, 6),
                "net_expected_return": m["net_expected_return"],
                "volatility": m["volatility"],
                "sharpe": m["sharpe"],
                "cvar_95": m["cvar_95"],
                "annual_fee_fen": m["annual_fee_fen"],
            }

        # 1. hold (no new cash deployed or keep current weights unchanged)
        s_hold = _eval_strategy("hold", w_cur.copy(), np.zeros(len(ASSET_IDS)))

        # 2. no_trade (park any new inflow into CASH)
        no_trade_val = cur_val_vec.copy()
        no_trade_val[9] += float(new_inflow_fen)  # index 9 = CASH
        s_no_trade = _eval_strategy("no_trade", no_trade_val / max(1.0, float(total_after_inflow)), np.zeros(len(ASSET_IDS)))

        # 3. incremental_inflow (direct new inflow ONLY to underweight assets proportional to deficit)
        tgt_val_after = w_tgt * float(total_after_inflow)
        deficits = np.maximum(0.0, tgt_val_after - cur_val_vec)
        def_sum = float(np.sum(deficits))
        if new_inflow_fen > 0 and def_sum > 0:
            buy_vec = deficits * (float(new_inflow_fen) / def_sum)
        else:
            buy_vec = np.zeros(len(ASSET_IDS))
        inc_val = cur_val_vec + buy_vec
        s_inc = _eval_strategy("incremental_inflow", inc_val / max(1.0, float(total_after_inflow)), buy_vec)

        # 4. partial_rebalance (close 50% of drift where |w_cur - w_tgt| > 0.01)
        base_w = no_trade_val / max(1.0, float(total_after_inflow))
        drift = w_tgt - base_w
        adj = np.where(np.abs(drift) > 0.01, 0.5 * drift, 0.0)
        # Re-center adj so sum(adj) == 0
        adj = adj - np.mean(adj)
        w_partial = np.clip(base_w + adj, 0.0, 1.0)
        w_partial /= float(np.sum(w_partial))
        partial_trades = (w_partial - base_w) * float(total_after_inflow)
        s_partial = _eval_strategy("partial_rebalance", w_partial, partial_trades)

        # 5. target_rebalance (full rebalance to w_tgt)
        full_trades = (w_tgt - base_w) * float(total_after_inflow)
        s_target = _eval_strategy("target_rebalance", w_tgt.copy(), full_trades)

        return {
            "total_capital_fen": total_capital_fen,
            "new_inflow_fen": new_inflow_fen,
            "total_after_inflow_fen": total_after_inflow,
            "initial_l1_drift": round(float(np.sum(np.abs(w_cur - w_tgt))), 6),
            "strategies": {
                "hold": s_hold,
                "no_trade": s_no_trade,
                "incremental_inflow": s_inc,
                "partial_rebalance": s_partial,
                "target_rebalance": s_target,
            },
        }

    def check_high_return_yet_bill_default(
        self,
        *,
        weights: Dict[str, float],
        total_portfolio_fen: int,
        stress_scenario_id: str,
        liquid_cash_outside_portfolio_fen: int,
        rigid_bill_fen: int,
        emergency_reserve_fen: int,
        portfolio_sellable_before_bill: bool,
        as_of_date: str = "2026-12-23",
    ) -> Dict[str, Any]:
        """
        Hard Case #10: Demonstrates how a high-expected-return portfolio can still cause
        a rigid household bill default under stress or liquidity lock!
        """
        m = self.compute_metrics(weights, total_capital_fen=total_portfolio_fen, as_of_date=as_of_date)
        sc = m["stress_results"][stress_scenario_id]
        post_shock_port_fen = sc["post_shock_value_fen"]
        available_for_bill_fen = (
            liquid_cash_outside_portfolio_fen + (post_shock_port_fen if portfolio_sellable_before_bill else 0)
        )
        required_fen = rigid_bill_fen + emergency_reserve_fen
        shortfall_fen = max(0, required_fen - available_for_bill_fen)
        surplus_fen = max(0, available_for_bill_fen - required_fen)
        return {
            "expected_annual_return": m["net_expected_return"],
            "volatility": m["volatility"],
            "cvar_95": m["cvar_95"],
            "stress_scenario_id": stress_scenario_id,
            "stress_return": sc["portfolio_return"],
            "pre_shock_portfolio_fen": total_portfolio_fen,
            "post_shock_portfolio_fen": post_shock_port_fen,
            "portfolio_sellable_before_bill": portfolio_sellable_before_bill,
            "liquid_cash_outside_portfolio_fen": liquid_cash_outside_portfolio_fen,
            "available_for_bill_fen": available_for_bill_fen,
            "required_fen": required_fen,
            "shortfall_fen": shortfall_fen,
            "surplus_fen": surplus_fen,
            "bill_default_triggered": shortfall_fen > 0,
            "conservation_ok": (available_for_bill_fen + shortfall_fen - surplus_fen) == required_fen,
        }
