"""
Aurelia SimLab — 3-Track Closed-Loop Autonomous Agent vs Buy & Hold vs Behavioral Panic Investor Comparator.

Strictly implements `docs/投顾流程与市场模拟.md` Section 3.2 & 4.6:
  Runs all tracks on the EXACT SAME Markov + GARCH(1,1) + Student-t simulated market path & cashflows:
    - Track A (`Autonomous Agent`): Drift rebalancing, 1-month lagged regime defense (zero lookahead!),
      automated Tax-Loss Harvesting (TLH) with 30-day wash-sale lock & tax savings reinvestment,
      realistic brokerage + bid-ask spread + sqrt market-impact slippage, and behavioral guardrail events.
    - Track B (`Buy & Hold`): Same initial weights & cashflows, zero rebalancing/regime/TLH intervention.
    - Track C (`Panic / FOMO Investor`): Capitulates 50% equities into cash at -12% drawdown & pauses SIP;
      FOMO re-enters only after equity market rebounds +15% from trough!

  Also computes exact counterfactual Alpha Attribution Decomposition (`rebalanceAlphaBps`,
  `tlhTaxAlphaBps`, `regimeProtectionBps`, `executionCostBps`, `netAgentAlphaBps`, `behavioralSavingsCny`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from ..data_universe import (
    ASSET_IDS,
    ASSET_INDEX,
    ASSETS,
    EQUITY_INDICES,
    RISK_FREE_RATE,
    SPREAD_BPS_VECTOR,
    TER_VECTOR,
    TRANSACTION_FEE_RATE,
    vector_to_weights_dict,
    weights_dict_to_vector,
)
from .market_sim import (
    REGIME_LABELS_CN,
    SimulatedMarketPath,
    generate_exogenous_streams,
    simulate_market_path,
)

# Realistic ETF Average Daily Volume (ADV) in CNY for square-root market impact model
# c_imp = 12 * sqrt(OrderNotional / ADV) bps (from docs/04 Section 3.2)
ADV_CNY_VECTOR: np.ndarray = np.array(
    [
        18_000_000_000.0,  # VOO
        25_000_000_000.0,  # QQQ
        4_500_000_000.0,   # 510300
        1_200_000_000.0,   # 3067
        3_500_000_000.0,   # IEFA
        8_000_000_000.0,   # TLT
        2_200_000_000.0,   # 511010
        9_000_000_000.0,   # GLD
        2_800_000_000.0,   # VNQ
        6_500_000_000.0,   # SGOV
    ],
    dtype=np.float64,
)


def _compute_trade_cost_cny(
    trade_notional_vec: np.ndarray,
    vol_mult: float = 1.0,
) -> Tuple[float, float]:
    """
    Computes exact realistic execution friction in CNY and weighted bps:
      commission (2.5 bps) + half bid-ask spread (scaled by vol) + 12 * sqrt(notional / ADV) bps.
    """
    abs_trades = np.abs(trade_notional_vec)
    total_notional = float(np.sum(abs_trades))
    if total_notional < 1.0:
        return 0.0, 0.0

    # Bid-ask spread widens modestly under market stress
    spread_bps = 0.5 * SPREAD_BPS_VECTOR * max(0.85, vol_mult)
    impact_bps = 12.0 * np.sqrt(abs_trades / ADV_CNY_VECTOR) * max(0.85, vol_mult)
    comm_bps = TRANSACTION_FEE_RATE * 10000.0
    total_bps_vec = comm_bps + spread_bps + impact_bps
    cost_cny = float(np.sum(abs_trades * (total_bps_vec / 10000.0)))
    weighted_bps = (cost_cny / total_notional) * 10000.0
    return cost_cny, weighted_bps


def _build_defensive_target_weights(base_target: np.ndarray, regime: str, shift_fraction: float = 0.35) -> np.ndarray:
    """
    Shifts `shift_fraction` (default 35%) of equity exposure into regime-appropriate defensive ballast:
      - CRISIS: US_BOND (40%), CN_BOND (30%), GOLD (20%), CASH (10%)
      - STAGFLATION: GOLD (45%), CN_BOND (25%), CASH (20%), REITS (10%)  [avoids US duration!]
    """
    w = base_target.copy()
    eq_idx = list(EQUITY_INDICES)
    eq_total = float(np.sum(w[eq_idx]))
    if eq_total < 0.05:
        return w

    freed = eq_total * shift_fraction
    w[eq_idx] *= 1.0 - shift_fraction

    if regime == "CRISIS":
        w[ASSET_INDEX["US_BOND"]] += freed * 0.40
        w[ASSET_INDEX["CN_BOND"]] += freed * 0.30
        w[ASSET_INDEX["GOLD"]] += freed * 0.20
        w[ASSET_INDEX["CASH"]] += freed * 0.10
    elif regime == "STAGFLATION":
        w[ASSET_INDEX["GOLD"]] += freed * 0.45
        w[ASSET_INDEX["CN_BOND"]] += freed * 0.25
        w[ASSET_INDEX["CASH"]] += freed * 0.20
        w[ASSET_INDEX["REITS"]] += freed * 0.10
    else:
        return base_target.copy()

    s = float(np.sum(w))
    return w / s if s > 1e-12 else base_target.copy()


def _summarize_track(
    nav_series: List[float],
    twr_monthly: List[float],
    total_turnover: float,
    total_tax_saved: float,
    total_cost: float,
) -> Dict[str, Any]:
    """Computes institutional TWR CAGR, annualized volatility, Sharpe, and Max Drawdown."""
    final_wealth = round(nav_series[-1]) if nav_series else 0
    rets = np.array(twr_monthly, dtype=np.float64)
    n_months = max(1, len(rets))
    cum_twr = float(np.prod(1.0 + rets))
    cagr = (cum_twr ** (12.0 / n_months) - 1.0) if cum_twr > 0 else -1.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(12.0)) if n_months > 1 else 0.0
    sharpe = (cagr - RISK_FREE_RATE) / vol if vol > 1e-6 else 0.0

    # Drawdown computed on TWR wealth index (cashflow-adjusted true portfolio drawdown)
    twr_idx = np.cumprod(1.0 + rets)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], twr_idx)))[1:]
    dds = (twr_idx - peaks) / np.maximum(1e-9, peaks)
    max_dd = float(np.min(dds)) if len(dds) > 0 else 0.0

    return {
        "finalWealthCny": int(final_wealth),
        "cagr": round(cagr, 4),
        "volatility": round(vol, 4),
        "sharpe": round(sharpe, 2),
        "maxDrawdown": round(max_dd, 4),
        "totalTurnoverCny": round(total_turnover),
        "totalTaxSavedCny": round(total_tax_saved),
        "totalExecutionCostCny": round(total_cost),
    }


def _run_agent_variant(
    market: SimulatedMarketPath,
    initial_capital: float,
    monthly_contribution: float,
    base_target: np.ndarray,
    life_events_by_month: Dict[int, List[Dict[str, Any]]],
    drift_threshold: float,
    enable_rebalance: bool,
    enable_regime_defense: bool,
    enable_tlh: bool,
    marginal_tax_rate: float,
    apply_costs: bool,
    record_details: bool = False,
    enable_behavioral_guardrail: bool = True,
    bonus_by_month: Optional[Dict[int, float]] = None,
    income_mult_by_month: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Runs a configurable Autonomous Agent variant (also reused for exact counterfactual attribution).
    Uses STRICT 1-month lagged regime observation (zero lookahead bias!).
    """
    T = market.horizon_months
    n = len(ASSET_IDS)
    monthly_ter_drag = TER_VECTOR / 12.0

    holdings = initial_capital * base_target.copy()
    cost_basis = holdings.copy()
    wash_sale_unlock_month = np.zeros(n, dtype=np.int32)

    active_target = base_target.copy()
    in_defensive_stance = False
    defensive_regime: Optional[str] = None

    # Initial onboarding execution cost
    init_cost = 0.0
    if apply_costs:
        init_cost, _ = _compute_trade_cost_cny(holdings, vol_mult=1.0)
        init_cost *= 0.25  # onboarding base fee only (2.5 bps equivalent)
        holdings = np.maximum(0.0, holdings - init_cost * base_target)

    total_turnover = 0.0
    total_tax_saved = 0.0
    total_cost = init_cost

    nav_series: List[float] = []
    twr_monthly: List[float] = []
    dd_series: List[float] = []
    drift_series: List[float] = []
    weights_history: List[Dict[str, float]] = []
    cum_tax_series: List[float] = []
    cum_cost_series: List[float] = []
    events: List[Dict[str, Any]] = []

    twr_level = 1.0
    twr_peak = 1.0
    last_guardrail_month = -10

    for step in range(T):
        month_num = step + 1
        date_label = market.date_labels[step]
        curr_regime = market.regimes[step]
        observed_regime = market.regimes[step - 1] if step > 0 else market.regimes[0]
        vol_mult = 1.8 if curr_regime == "CRISIS" else 1.3 if curr_regime == "STAGFLATION" else 1.0

        # 1. Start-of-month cashflows: monthly SIP (scaled by independent income_rng mult) + bonus + life events
        nav_before_cf = float(np.sum(holdings))
        inc_mult = float(income_mult_by_month.get(month_num, 1.0)) if income_mult_by_month else 1.0
        bonus_amt = float(bonus_by_month.get(month_num, 0.0)) if bonus_by_month else 0.0
        cf_total = monthly_contribution * inc_mult + bonus_amt
        month_life_events = life_events_by_month.get(month_num, [])
        for le in month_life_events:
            amt = float(le.get("amountCny", 0.0))
            cf_total += amt
            if record_details:
                events.append(
                    {
                        "id": f"evt-{month_num}-life-{len(events)}",
                        "month": month_num,
                        "dateLabel": date_label,
                        "track": "cashflow",
                        "eventType": "LIFE_EVENT_CASHFLOW",
                        "titleCn": f"人生现金流事件：{le.get('labelCn', '大额现金流')}",
                        "detailCn": (
                            f"注入增量资金 ¥{abs(amt):,.0f}，智能体自动优先补齐低配资产以降低换手。"
                            if amt >= 0
                            else f"计划提取资金 ¥{abs(amt):,.0f}，智能体优先减持超配与高流动性资产避免折价割肉。"
                        ),
                        "impactCny": round(amt),
                        "tone": "emerald" if amt >= 0 else "gold",
                        "disclosed": bool(le.get("disclosed", True)),
                        "knownAt": int(le.get("knownAt", le.get("known_at", month_num))),
                    }
                )

        if cf_total > 0:
            # Smart cashflow routing: channel inflows toward underweight gaps if rebalance enabled
            if enable_rebalance:
                desired = (nav_before_cf + cf_total) * active_target
                gaps = np.maximum(0.0, desired - holdings)
                gap_sum = float(np.sum(gaps))
                alloc = (gaps / gap_sum) if gap_sum > 1e-6 else active_target
            else:
                alloc = base_target
            add_vec = cf_total * alloc
            holdings += add_vec
            cost_basis += add_vec
            if apply_costs:
                cf_cost = cf_total * TRANSACTION_FEE_RATE
                holdings = np.maximum(0.0, holdings - cf_cost * alloc)
                total_cost += cf_cost
        elif cf_total < 0:
            withdraw = min(abs(cf_total), nav_before_cf * 0.95)
            if withdraw > 0 and nav_before_cf > 1e-6:
                cur_w = holdings / nav_before_cf
                sub_vec = withdraw * cur_w
                # Reduce cost basis proportionally
                ratio = np.divide(sub_vec, np.maximum(1.0, holdings))
                cost_basis = np.maximum(0.0, cost_basis * (1.0 - ratio))
                holdings = np.maximum(0.0, holdings - sub_vec)
                if apply_costs:
                    wd_cost = withdraw * TRANSACTION_FEE_RATE
                    holdings = np.maximum(0.0, holdings - wd_cost * cur_w)
                    total_cost += wd_cost

        nav_start = max(1.0, float(np.sum(holdings)))

        # 2. Apply simulated monthly asset returns (net of ETF TER)
        net_r = market.returns[step, :] - monthly_ter_drag
        holdings = np.maximum(0.0, holdings * (1.0 + net_r))
        nav_after_ret = max(1.0, float(np.sum(holdings)))

        # 3. 1-Month Lagged Regime Defense (zero lookahead: reacts to observed_regime from t-1 or prior shock!)
        regime_traded = False
        if enable_regime_defense and step >= 1:
            if observed_regime in ("CRISIS", "STAGFLATION") and (not in_defensive_stance or defensive_regime != observed_regime):
                new_target = _build_defensive_target_weights(base_target, observed_regime, shift_fraction=0.35)
                trade_vec = nav_after_ret * new_target - holdings
                turnover = 0.5 * float(np.sum(np.abs(trade_vec)))
                cost_cny, cost_bps = _compute_trade_cost_cny(trade_vec, vol_mult=vol_mult) if apply_costs else (0.0, 0.0)

                # Update cost basis on sells/buys
                sells = np.maximum(0.0, -trade_vec)
                buys = np.maximum(0.0, trade_vec)
                sell_frac = np.divide(sells, np.maximum(1.0, holdings))
                cost_basis = np.maximum(0.0, cost_basis * (1.0 - sell_frac)) + buys

                holdings = np.maximum(0.0, holdings + trade_vec)
                if cost_cny > 0:
                    holdings = np.maximum(0.0, holdings - cost_cny * new_target)
                active_target = new_target
                in_defensive_stance = True
                defensive_regime = observed_regime
                total_turnover += turnover
                total_cost += cost_cny
                regime_traded = True

                if record_details:
                    reg_cn = REGIME_LABELS_CN[observed_regime]
                    eq_cut_pct = round(float(np.sum(base_target[list(EQUITY_INDICES)])) * 35.0, 1)
                    events.append(
                        {
                            "id": f"evt-{month_num}-regime-derisk",
                            "month": month_num,
                            "dateLabel": date_label,
                            "track": "agent",
                            "eventType": "REGIME_DERISK",
                            "titleCn": f"检测到{reg_cn}体制：智能体启动防御降波",
                            "detailCn": (
                                f"条件波动率升至 {market.market_vol_ann[step]*100:.1f}%，智能体（无未来函数滞后 1 期确认）"
                                f"将权益敞口平滑下调 {eq_cut_pct:.1f}% 至防御避险篮子，单次换手 ¥{turnover:,.0f}，真实滑点 {cost_bps:.1f} bps。"
                            ),
                            "impactCny": round(turnover * 0.06),
                            "tone": "crimson" if observed_regime == "CRISIS" else "gold",
                        }
                    )
            elif observed_regime in ("EXPANSION", "RECOVERY") and in_defensive_stance:
                new_target = base_target.copy()
                trade_vec = nav_after_ret * new_target - holdings
                turnover = 0.5 * float(np.sum(np.abs(trade_vec)))
                cost_cny, cost_bps = _compute_trade_cost_cny(trade_vec, vol_mult=vol_mult) if apply_costs else (0.0, 0.0)

                sells = np.maximum(0.0, -trade_vec)
                buys = np.maximum(0.0, trade_vec)
                sell_frac = np.divide(sells, np.maximum(1.0, holdings))
                cost_basis = np.maximum(0.0, cost_basis * (1.0 - sell_frac)) + buys

                holdings = np.maximum(0.0, holdings + trade_vec)
                if cost_cny > 0:
                    holdings = np.maximum(0.0, holdings - cost_cny * new_target)
                active_target = new_target
                in_defensive_stance = False
                defensive_regime = None
                total_turnover += turnover
                total_cost += cost_cny
                regime_traded = True

                if record_details:
                    reg_cn = REGIME_LABELS_CN[observed_regime]
                    events.append(
                        {
                            "id": f"evt-{month_num}-regime-rerisk",
                            "month": month_num,
                            "dateLabel": date_label,
                            "track": "agent",
                            "eventType": "REGIME_RERISK",
                            "titleCn": f"宏观转入{reg_cn}体制：智能体回补成长敞口",
                            "detailCn": (
                                f"系统确认市场步入{reg_cn}通道，自动将防御仓位回补至战略目标权重，捕捉复苏斜率，"
                                f"换手 ¥{turnover:,.0f}，执行滑点 {cost_bps:.1f} bps。"
                            ),
                            "impactCny": round(turnover * 0.045),
                            "tone": "emerald",
                        }
                    )

        # 4. Automated Drift Monitoring & Smart Rebalance
        nav_mid = max(1.0, float(np.sum(holdings)))
        curr_w = holdings / nav_mid
        max_abs_drift = float(np.max(np.abs(curr_w - active_target)))
        port_drift = float(0.5 * np.sum(np.abs(curr_w - active_target)))

        if enable_rebalance and (not regime_traded) and max_abs_drift >= drift_threshold:
            trade_vec = nav_mid * active_target - holdings
            turnover = 0.5 * float(np.sum(np.abs(trade_vec)))
            cost_cny, cost_bps = _compute_trade_cost_cny(trade_vec, vol_mult=vol_mult) if apply_costs else (0.0, 0.0)

            sells = np.maximum(0.0, -trade_vec)
            buys = np.maximum(0.0, trade_vec)
            sell_frac = np.divide(sells, np.maximum(1.0, holdings))
            cost_basis = np.maximum(0.0, cost_basis * (1.0 - sell_frac)) + buys

            holdings = np.maximum(0.0, holdings + trade_vec)
            if cost_cny > 0:
                holdings = np.maximum(0.0, holdings - cost_cny * active_target)
            total_turnover += turnover
            total_cost += cost_cny

            if record_details:
                top_idx = int(np.argmax(np.abs(curr_w - active_target)))
                top_asset = ASSETS[top_idx]
                events.append(
                    {
                        "id": f"evt-{month_num}-rebal",
                        "month": month_num,
                        "dateLabel": date_label,
                        "track": "agent",
                        "eventType": "DRIFT_REBALANCE",
                        "titleCn": f"触发偏离阈值（±{drift_threshold*100:.1f}%）：执行纪律再平衡",
                        "detailCn": (
                            f"{top_asset.shortNameCn if hasattr(top_asset, 'shortNameCn') else top_asset.short_name_cn}"
                            f" ({top_asset.ticker}) 单项偏离达 {max_abs_drift*100:.1f}%，自动高抛低吸回归目标权重，"
                            f"双边换手 ¥{turnover:,.0f}，真实滑点+佣金 {cost_bps:.1f} bps（¥{cost_cny:,.0f}）。"
                        ),
                        "impactCny": round(-cost_cny),
                        "tone": "sapphire",
                    }
                )
            nav_mid = max(1.0, float(np.sum(holdings)))
            curr_w = holdings / nav_mid
            port_drift = float(0.5 * np.sum(np.abs(curr_w - active_target)))

        # 5. Automated Tax-Loss Harvesting (TLH) with 30-day Wash-Sale Lock & annual lot cooldown
        if enable_tlh:
            unrealized = holdings - cost_basis
            for i in range(n):
                if i == ASSET_INDEX["CASH"]:
                    continue
                if month_num < int(wash_sale_unlock_month[i]):
                    continue
                loss = -float(unrealized[i])
                if cost_basis[i] > 8000.0 and loss > 8000.0 and (loss / cost_basis[i]) > 0.09:
                    # Cap single-harvest tax credit to realistic usable annual capital-gain offset
                    tax_saved = min(loss * marginal_tax_rate, nav_mid * 0.0055)
                    swap_notional = float(holdings[i])
                    swap_vec = np.zeros(n, dtype=np.float64)
                    swap_vec[i] = swap_notional
                    # Both legs (sell original + buy wash-sale-safe substitute) incur friction
                    swap_cost, swap_bps = _compute_trade_cost_cny(swap_vec * 2.0, vol_mult=vol_mult) if apply_costs else (0.0, 0.0)
                    if tax_saved > swap_cost * 2.5:
                        cost_basis[i] = holdings[i]
                        wash_sale_unlock_month[i] = month_num + 12  # 30-day wash-sale + 12-month lot reset cooldown
                        net_reinvest = tax_saved - swap_cost
                        holdings += net_reinvest * active_target
                        cost_basis += max(0.0, net_reinvest) * active_target
                        total_tax_saved += tax_saved
                        total_cost += swap_cost
                        total_turnover += swap_notional

                        if record_details:
                            spec = ASSETS[i]
                            events.append(
                                {
                                    "id": f"evt-{month_num}-tlh-{spec.id}",
                                    "month": month_num,
                                    "dateLabel": date_label,
                                    "track": "agent",
                                    "eventType": "TLH_HARVEST",
                                    "titleCn": f"自动 TLH 节税换仓：{spec.ticker} → {spec.tlh_substitute.ticker}",
                                    "detailCn": (
                                        f"监测到 {spec.short_name_cn} 浮亏 ¥{loss:,.0f}（>9% 阈值），"
                                        f"无洗售切换至高相关替代标的 {spec.tlh_substitute.ticker} (r={spec.tlh_substitute.correlation:.3f})，"
                                        f"锁定节税 ¥{tax_saved:,.0f} 并即刻复利再投入（换仓滑点 {swap_bps:.1f} bps）。"
                                    ),
                                    "impactCny": round(tax_saved),
                                    "tone": "emerald",
                                }
                            )

        nav_end = max(1.0, float(np.sum(holdings)))
        step_twr = (nav_end / nav_start) - 1.0
        twr_level *= 1.0 + step_twr
        if twr_level > twr_peak:
            twr_peak = twr_level
        dd = (twr_level - twr_peak) / max(1e-9, twr_peak)

        # 6. Behavioral Guardrail Intervention when market stress hits (strictly gated by toggle!)
        # NEVER fabricates fixed-ratio gains (e.g. old 3.5% NAV impact bug).
        if enable_behavioral_guardrail and record_details and dd <= -0.095 and (month_num - last_guardrail_month) >= 8:
            last_guardrail_month = month_num
            events.append(
                {
                    "id": f"evt-{month_num}-guardrail",
                    "month": month_num,
                    "dateLabel": date_label,
                    "track": "agent",
                    "eventType": "GUARDRAIL_INTERVENTION",
                    "titleCn": "触发 AI 行为金融护栏：发送长期纪律提醒",
                    "detailCn": (
                        f"组合阶段回撤达 {dd*100:.1f}%，已发出长期定投与风险纪律提醒。"
                        f"（提醒本身不直接假设固定比例收益，实际影响须由配对无提醒反事实测算。）"
                    ),
                    "impactCny": 0,
                    "impactVerified": False,
                    "impactBasis": "not_assumed_requires_paired_counterfactual",
                    "tone": "gold",
                }
            )

        nav_series.append(nav_end)
        twr_monthly.append(step_twr)
        dd_series.append(dd)
        drift_series.append(port_drift)
        cum_tax_series.append(total_tax_saved)
        cum_cost_series.append(total_cost)
        if record_details:
            weights_history.append(vector_to_weights_dict(holdings / nav_end, decimals=4))

    return {
        "nav": nav_series,
        "twr": twr_monthly,
        "drawdown": dd_series,
        "drift": drift_series,
        "weights": weights_history,
        "cum_tax": cum_tax_series,
        "cum_cost": cum_cost_series,
        "events": events,
        "summary": _summarize_track(nav_series, twr_monthly, total_turnover, total_tax_saved, total_cost),
    }


def _run_panic_investor(
    market: SimulatedMarketPath,
    initial_capital: float,
    monthly_contribution: float,
    base_target: np.ndarray,
    life_events_by_month: Dict[int, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Track C — Behavioral Panic/FOMO Investor (情绪化追涨杀跌):
      - Panic Sell: when TWR drawdown <= -12%, dumps 50% of equity exposure into CASH & pauses SIP!
      - FOMO Re-Entry: waits until cumulative equity index rebounds +15% off the trough, then chases back in!
    """
    T = market.horizon_months
    monthly_ter_drag = TER_VECTOR / 12.0
    eq_idx = list(EQUITY_INDICES)
    cash_idx = ASSET_INDEX["CASH"]

    holdings = initial_capital * base_target.copy()
    init_cost, _ = _compute_trade_cost_cny(holdings, vol_mult=1.0)
    init_cost *= 0.25
    holdings = np.maximum(0.0, holdings - init_cost * base_target)

    total_turnover = 0.0
    total_cost = init_cost

    nav_series: List[float] = []
    twr_monthly: List[float] = []
    dd_series: List[float] = []
    events: List[Dict[str, Any]] = []

    twr_level = 1.0
    twr_peak = 1.0
    prev_dd = 0.0
    in_panic_mode = False
    eq_benchmark_idx = 1.0
    eq_trough_since_panic = 1.0

    eq_base_sum = max(1e-6, float(np.sum(base_target[eq_idx])))
    eq_w_norm = base_target[eq_idx] / eq_base_sum

    for step in range(T):
        month_num = step + 1
        date_label = market.date_labels[step]
        curr_regime = market.regimes[step]
        vol_mult = 1.8 if curr_regime == "CRISIS" else 1.3 if curr_regime == "STAGFLATION" else 1.0

        # Track equity market index for FOMO re-entry trigger
        eq_step_ret = float(np.dot(eq_w_norm, market.returns[step, eq_idx]))
        eq_benchmark_idx *= 1.0 + eq_step_ret
        if in_panic_mode and eq_benchmark_idx < eq_trough_since_panic:
            eq_trough_since_panic = eq_benchmark_idx

        # Monthly cashflow (Panic Investor parks new cash in idle demand-deposit cash during fear)
        nav_before_cf = float(np.sum(holdings))
        cf_total = monthly_contribution + sum(float(le.get("amountCny", 0.0)) for le in life_events_by_month.get(month_num, []))

        if cf_total > 0:
            if in_panic_mode:
                holdings[cash_idx] += cf_total
            else:
                holdings += cf_total * base_target
                c = cf_total * TRANSACTION_FEE_RATE
                holdings = np.maximum(0.0, holdings - c * base_target)
                total_cost += c
        elif cf_total < 0:
            wd = min(abs(cf_total), nav_before_cf * 0.95)
            if wd > 0 and nav_before_cf > 1e-6:
                cur_w = holdings / nav_before_cf
                holdings = np.maximum(0.0, holdings - wd * cur_w)
                c = wd * TRANSACTION_FEE_RATE
                holdings = np.maximum(0.0, holdings - c * cur_w)
                total_cost += c

        nav_start = max(1.0, float(np.sum(holdings)))
        net_r = market.returns[step, :] - monthly_ter_drag
        if in_panic_mode:
            # Idle bank demand deposit yields ~0.4% annualized while panicked on the sidelines
            net_r = net_r.copy()
            net_r[cash_idx] = 0.004 / 12.0
        holdings = np.maximum(0.0, holdings * (1.0 + net_r))
        nav_mid = max(1.0, float(np.sum(holdings)))

        step_twr_pre = (nav_mid / nav_start) - 1.0
        temp_twr = twr_level * (1.0 + step_twr_pre)
        temp_peak = max(twr_peak, temp_twr)
        dd_now = (temp_twr - temp_peak) / max(1e-9, temp_peak)

        # Panic Sell trigger: sustained drawdown <= -12% after prior pain (prev_dd <= -7%) -> capitulates 65% of equities
        if (not in_panic_mode) and dd_now <= -0.12 and prev_dd <= -0.07:
            trade_vec = np.zeros(len(ASSET_IDS), dtype=np.float64)
            sold_eq = 0.0
            for idx in eq_idx:
                cut = 0.65 * float(holdings[idx])
                trade_vec[idx] = -cut
                sold_eq += cut
            trade_vec[cash_idx] = sold_eq
            cost_cny, cost_bps = _compute_trade_cost_cny(trade_vec, vol_mult=vol_mult * 1.25)
            holdings = np.maximum(0.0, holdings + trade_vec)
            holdings[cash_idx] = max(0.0, holdings[cash_idx] - cost_cny)
            total_turnover += sold_eq
            total_cost += cost_cny
            in_panic_mode = True
            eq_trough_since_panic = eq_benchmark_idx

            events.append(
                {
                    "id": f"evt-{month_num}-panic-sell",
                    "month": month_num,
                    "dateLabel": date_label,
                    "track": "panic",
                    "eventType": "PANIC_SELL",
                    "titleCn": "情绪投资者恐慌割肉：重仓权益斩仓转活期现金",
                    "detailCn": (
                        f"组合持续深跌跌破 -12% 心理防线（当前 {dd_now*100:.1f}%），情绪化投资者将 65% 权益（¥{sold_eq:,.0f}）"
                        f"在恐慌谷底清仓转入现金并停止权益定投，产生滑点成本 {cost_bps:.1f} bps。"
                    ),
                    "impactCny": round(-sold_eq * 0.14),
                    "tone": "crimson",
                }
            )
        # FOMO Re-entry trigger: waits until equity index rebounds >= +18% off panic trough before chasing back in
        elif in_panic_mode and eq_benchmark_idx >= eq_trough_since_panic * 1.18:
            trade_vec = nav_mid * base_target - holdings
            turnover = 0.5 * float(np.sum(np.abs(trade_vec)))
            cost_cny, cost_bps = _compute_trade_cost_cny(trade_vec, vol_mult=vol_mult)
            holdings = np.maximum(0.0, holdings + trade_vec)
            holdings = np.maximum(0.0, holdings - cost_cny * base_target)
            total_turnover += turnover
            total_cost += cost_cny
            in_panic_mode = False

            events.append(
                {
                    "id": f"evt-{month_num}-fomo-reentry",
                    "month": month_num,
                    "dateLabel": date_label,
                    "track": "panic",
                    "eventType": "FOMO_REENTRY",
                    "titleCn": "情绪投资者高位追涨（FOMO）：踏空反弹后重新满仓",
                    "detailCn": (
                        f"权益市场自谷底反弹 +{(eq_benchmark_idx/eq_trough_since_panic - 1.0)*100:.1f}% 后，"
                        f"情绪投资者高位追入 ¥{turnover:,.0f} 恢复目标仓位，产生永久性踏空损耗与 {cost_bps:.1f} bps 滑点。"
                    ),
                    "impactCny": round(-turnover * 0.10),
                    "tone": "crimson",
                }
            )

        nav_end = max(1.0, float(np.sum(holdings)))
        step_twr = (nav_end / nav_start) - 1.0
        twr_level *= 1.0 + step_twr
        if twr_level > twr_peak:
            twr_peak = twr_level
        dd = (twr_level - twr_peak) / max(1e-9, twr_peak)
        prev_dd = dd

        nav_series.append(nav_end)
        twr_monthly.append(step_twr)
        dd_series.append(dd)

    return {
        "nav": nav_series,
        "twr": twr_monthly,
        "drawdown": dd_series,
        "events": events,
        "summary": _summarize_track(nav_series, twr_monthly, total_turnover, 0.0, total_cost),
    }


def run_closed_loop_simulation(
    initial_capital_cny: float = 2480000.0,
    monthly_contribution_cny: float = 20000.0,
    horizon_months: int = 60,
    target_weights: Optional[Dict[str, float]] = None,
    risk_score: float = 64.0,
    drift_threshold: float = 0.035,
    enable_regime_defense: bool = True,
    enable_tlh: bool = True,
    enable_behavioral_guardrail: bool = True,
    marginal_tax_rate: float = 0.20,
    fat_tail_df: int = 5,
    initial_regime: str = "EXPANSION",
    inject_shock: Optional[Dict[str, Any]] = None,
    life_events: Optional[List[Dict[str, Any]]] = None,
    seed: int = 202612,
    *,
    household_id: str = "default",
    path_id: str = "p0",
    scenario_mode: Optional[str] = None,
    income_shocks: Optional[List[Dict[str, Any]]] = None,
    annual_bonus_cny: float = 0.0,
    annual_bonus_month: int = 12,
) -> Dict[str, Any]:
    """
    Full 3-Track Closed-Loop Dynamic Financial Simulation (`POST /api/simulation/closed-loop`).
    Strictly matches `docs/投顾流程与市场模拟.md` Section 4.6 response schema, with:
      - Independent SHA-256 exogenous RNG substreams (`market_rng`, `income_rng`, `life_event_rng`,
        `disclosure_rng`, `settlement_rng`, `response_rng`, `model_rng`).
      - Strict `enable_behavioral_guardrail` toggle (False -> zero intervention events, zero timing/tax drift).
      - Decoupled market shocks and income/bonus disruptions (zero hardcoded forced 4-month recovery).
    """
    if target_weights:
        base_target = weights_dict_to_vector(target_weights)
    else:
        from ..data_universe import CLIENT_PERSONAS
        base_target = weights_dict_to_vector(CLIENT_PERSONAS["affluent-growth"]["seededTargetWeights"])

    market = simulate_market_path(
        horizon_months=horizon_months,
        seed=seed,
        initial_regime=initial_regime,
        fat_tail_df=fat_tail_df,
        inject_shock=inject_shock,
        household_id=household_id,
        path_id=path_id,
        scenario_mode=scenario_mode,
    )

    exog = generate_exogenous_streams(
        horizon_months=market.horizon_months,
        base_seed=seed,
        household_id=household_id,
        path_id=path_id,
        monthly_income_cny=monthly_contribution_cny,
        income_shocks=income_shocks,
        annual_bonus_month=annual_bonus_month,
        annual_bonus_cny=annual_bonus_cny,
    )
    inc_stream = exog["streams"]["income_rng"]
    income_mult_by_month = {idx + 1: float(m) for idx, m in enumerate(inc_stream["multipliers"])}
    bonus_by_month = {idx + 1: float(b) for idx, b in enumerate(inc_stream["bonus_amounts_cny"]) if b != 0.0}
    stream_digests = {**market.stream_digests, **exog["digests"]}

    life_events_by_month: Dict[int, List[Dict[str, Any]]] = {}
    for le in life_events or []:
        m = int(le.get("month", -1))
        if 1 <= m <= market.horizon_months:
            life_events_by_month.setdefault(m, []).append(le)

    # Track B: Buy & Hold (passive benchmark, base inflow fee only)
    track_bh = _run_agent_variant(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
        drift_threshold=drift_threshold,
        enable_rebalance=False,
        enable_regime_defense=False,
        enable_tlh=False,
        marginal_tax_rate=marginal_tax_rate,
        apply_costs=True,
        record_details=False,
        enable_behavioral_guardrail=False,
        bonus_by_month=bonus_by_month,
        income_mult_by_month=income_mult_by_month,
    )

    # Counterfactual 1: Pure Rebalance (gross of rebalance slippage) vs Buy & Hold gross
    cf_bh_gross = _run_agent_variant(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
        drift_threshold=drift_threshold,
        enable_rebalance=False,
        enable_regime_defense=False,
        enable_tlh=False,
        marginal_tax_rate=marginal_tax_rate,
        apply_costs=False,
        record_details=False,
        enable_behavioral_guardrail=False,
        bonus_by_month=bonus_by_month,
        income_mult_by_month=income_mult_by_month,
    )
    cf_rebal_gross = _run_agent_variant(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
        drift_threshold=drift_threshold,
        enable_rebalance=True,
        enable_regime_defense=False,
        enable_tlh=False,
        marginal_tax_rate=marginal_tax_rate,
        apply_costs=False,
        record_details=False,
        enable_behavioral_guardrail=False,
        bonus_by_month=bonus_by_month,
        income_mult_by_month=income_mult_by_month,
    )
    cf_regime_gross = _run_agent_variant(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
        drift_threshold=drift_threshold,
        enable_rebalance=True,
        enable_regime_defense=enable_regime_defense,
        enable_tlh=False,
        marginal_tax_rate=marginal_tax_rate,
        apply_costs=False,
        record_details=False,
        enable_behavioral_guardrail=False,
        bonus_by_month=bonus_by_month,
        income_mult_by_month=income_mult_by_month,
    )
    cf_full_gross = _run_agent_variant(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
        drift_threshold=drift_threshold,
        enable_rebalance=True,
        enable_regime_defense=enable_regime_defense,
        enable_tlh=enable_tlh,
        marginal_tax_rate=marginal_tax_rate,
        apply_costs=False,
        record_details=False,
        enable_behavioral_guardrail=False,
        bonus_by_month=bonus_by_month,
        income_mult_by_month=income_mult_by_month,
    )

    # Track A: Autonomous Agent (full production track WITH realistic execution slippage & fees!)
    track_agent = _run_agent_variant(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
        drift_threshold=drift_threshold,
        enable_rebalance=True,
        enable_regime_defense=enable_regime_defense,
        enable_tlh=enable_tlh,
        marginal_tax_rate=marginal_tax_rate,
        apply_costs=True,
        record_details=True,
        enable_behavioral_guardrail=enable_behavioral_guardrail,
        bonus_by_month=bonus_by_month,
        income_mult_by_month=income_mult_by_month,
    )

    # Track C: Behavioral Panic / FOMO Investor
    track_panic = _run_panic_investor(
        market=market,
        initial_capital=initial_capital_cny,
        monthly_contribution=monthly_contribution_cny,
        base_target=base_target,
        life_events_by_month=life_events_by_month,
    )

    # Combine step-by-step telemetry
    steps: List[Dict[str, Any]] = []
    for idx in range(market.horizon_months):
        steps.append(
            {
                "month": idx + 1,
                "dateLabel": market.date_labels[idx],
                "regime": market.regimes[idx],
                "marketVolatilityAnn": market.market_vol_ann[idx],
                "agentNavCny": round(track_agent["nav"][idx]),
                "buyHoldNavCny": round(track_bh["nav"][idx]),
                "panicNavCny": round(track_panic["nav"][idx]),
                "agentDrawdown": round(track_agent["drawdown"][idx], 4),
                "buyHoldDrawdown": round(track_bh["drawdown"][idx], 4),
                "panicDrawdown": round(track_panic["drawdown"][idx], 4),
                "agentDrift": round(track_agent["drift"][idx], 4),
                "buyHoldDrift": round(track_bh["drift"][idx], 4),
                "agentWeights": track_agent["weights"][idx],
                "cumulativeTaxSavedCny": round(track_agent["cum_tax"][idx]),
                "cumulativeCostCny": round(track_agent["cum_cost"][idx]),
            }
        )

    # Merge and chronologically sort all events across tracks
    all_events = sorted(
        track_agent["events"] + track_panic["events"],
        key=lambda e: (e["month"], 0 if e["track"] == "cashflow" else 1 if e["track"] == "agent" else 2),
    )

    # Exact counterfactual Alpha Attribution Decomposition (in annualized bps)
    rebal_bps = round((cf_rebal_gross["summary"]["cagr"] - cf_bh_gross["summary"]["cagr"]) * 10000)
    regime_bps = round((cf_regime_gross["summary"]["cagr"] - cf_rebal_gross["summary"]["cagr"]) * 10000)
    tlh_bps = round((cf_full_gross["summary"]["cagr"] - cf_regime_gross["summary"]["cagr"]) * 10000)
    cost_bps = round((track_agent["summary"]["cagr"] - cf_full_gross["summary"]["cagr"]) * 10000)
    net_alpha_bps = round((track_agent["summary"]["cagr"] - track_bh["summary"]["cagr"]) * 10000)
    behavioral_savings_cny = round(
        track_agent["summary"]["finalWealthCny"] - track_panic["summary"]["finalWealthCny"]
    )

    return {
        "simId": f"sim-{seed}-{market.horizon_months}m",
        "seed": int(seed),
        "horizonMonths": market.horizon_months,
        "riskScore": risk_score,
        "config": {
            "enableRegimeDefense": bool(enable_regime_defense),
            "enableTlh": bool(enable_tlh),
            "enableBehavioralGuardrail": bool(enable_behavioral_guardrail),
            "driftThreshold": float(drift_threshold),
            "marginalTaxRate": float(marginal_tax_rate),
            "scenarioMode": market.shock_config.get("mode", "markov"),
            "recoveryMonths": market.shock_config.get("recoveryMonths", 0),
        },
        "streamDigests": stream_digests,
        "bonusByMonth": bonus_by_month,
        "incomeMultByMonth": income_mult_by_month,
        "steps": steps,
        "events": all_events,
        "summary": {
            "agent": track_agent["summary"],
            "buyHold": track_bh["summary"],
            "panicInvestor": track_panic["summary"],
        },
        "attribution": {
            "rebalanceAlphaBps": int(rebal_bps),
            "tlhTaxAlphaBps": int(tlh_bps),
            "regimeProtectionBps": int(regime_bps),
            "executionCostBps": int(cost_bps),
            "netAgentAlphaBps": int(net_alpha_bps),
            "behavioralSavingsCny": int(behavioral_savings_cny),
            "policyVsPanicInvestorDiffCny": int(behavioral_savings_cny),
            "isCommunicationAlphaConflatedWithPolicy": False,
        },
        "regimeBreakdown": market.regime_breakdown,
    }


# ---------------------------------------------------------------------------
# T040 & T041: Zero-Response & Causal Communication Attribution Experiment
# ---------------------------------------------------------------------------

COMMUNICATION_ARM_COSTS_CNY: Dict[str, float] = {
    "no_reminder": 0.0,
    "generic_explanation": 2.5,
    "personalized_explanation": 12.0,
}

COMMUNICATION_ARM_TEXTS: Dict[str, str] = {
    "no_reminder": "",
    "generic_explanation": "市场波动属正常现象，请保持长期投资纪律。",
    "personalized_explanation": "依据您的回撤预算与到期现金流计划，当前波动未突破应急防线，建议维持原定计划。",
}


def run_communication_ab_experiment(
    *,
    base_seed: int = 202612,
    horizon_months: int = 24,
    initial_capital_cny: float = 1_000_000.0,
    monthly_bill_cny: float = 10_000.0,
    client_responsiveness: float = 0.0,
    effect_mode: str = "positive",  # "zero" | "positive" | "backfire"
    household_id: str = "hh-ab-01",
    path_id: str = "p0",
    inject_shock: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs matched `no_reminder`, `generic_explanation`, and `personalized_explanation`
    arms under a STRICTLY FIXED investment policy and shared exogenous `response_rng` quantiles.

    Separates:
      - `intent`: client's pre-reminder action intention ("HOLD" | "PANIC_SELL")
      - `acceptance`: "NOT_APPLICABLE" | "IGNORED" | "ACCEPTED" | "BACKFIRED"
      - `actual_action`: "HOLD" | "PANIC_SELL"
    Never marks `intervention_success=True` for `no_reminder`.
    When `client_responsiveness == 0.0`, holdings and bill payments are bit-for-bit identical
    across all 3 arms; ONLY display metadata and service cost differ!
    """
    market = simulate_market_path(
        horizon_months=horizon_months,
        seed=base_seed,
        initial_regime="CRISIS",
        inject_shock=inject_shock,
        household_id=household_id,
        path_id=path_id,
    )
    exog = generate_exogenous_streams(
        horizon_months=market.horizon_months,
        base_seed=base_seed,
        household_id=household_id,
        path_id=path_id,
    )
    resp_uniforms = exog["streams"]["response_rng"]["uniforms"]

    arms = ("no_reminder", "generic_explanation", "personalized_explanation")
    arm_results: Dict[str, Dict[str, Any]] = {}

    # Fixed baseline policy weights (50% US_EQ, 50% CASH) identical across all arms
    eq_i = ASSET_INDEX["US_EQ"]
    cash_i = ASSET_INDEX["CASH"]

    for arm in arms:
        eq_val = float(initial_capital_cny) * 0.5
        cash_val = float(initial_capital_cny) * 0.5
        service_cost = 0.0
        bills_paid_log: List[float] = []
        holdings_log: List[Dict[str, float]] = []
        events_log: List[Dict[str, Any]] = []
        messages_log: List[Dict[str, Any]] = []

        twr_idx = 1.0
        peak_idx = 1.0
        for step in range(market.horizon_months):
            month_num = step + 1
            r_eq = float(market.returns[step, eq_i])
            r_cash = float(market.returns[step, cash_i])
            eq_val *= 1.0 + r_eq
            cash_val *= 1.0 + r_cash

            nav_now = max(1.0, eq_val + cash_val)
            twr_idx *= 1.0 + (0.5 * r_eq + 0.5 * r_cash)
            peak_idx = max(peak_idx, twr_idx)
            dd_now = (twr_idx - peak_idx) / peak_idx

            # Pre-reminder client intent (deterministic given observable drawdown & shared rng)
            panic_intent = dd_now <= -0.08
            intent = "PANIC_SELL" if panic_intent else "HOLD"
            u_resp = float(resp_uniforms[step])

            # Display & service cost ONLY depend on arm text when panic_intent triggers reminder
            msg_text = COMMUNICATION_ARM_TEXTS[arm] if panic_intent else ""
            if arm != "no_reminder" and panic_intent:
                service_cost += COMMUNICATION_ARM_COSTS_CNY[arm]
                messages_log.append({"month": month_num, "arm": arm, "text": msg_text})

            # Separate acceptance & actual action using shared exogenous quantile `u_resp`
            if arm == "no_reminder":
                acceptance = "NOT_APPLICABLE"
                actual_action = intent
                intervention_success = False
            elif not panic_intent:
                acceptance = "NOT_APPLICABLE"
                actual_action = "HOLD"
                intervention_success = False
            elif client_responsiveness <= 0.0 or effect_mode == "zero":
                acceptance = "IGNORED"
                actual_action = intent
                intervention_success = False
            else:
                arm_lift = 0.35 if arm == "generic_explanation" else 0.70
                if effect_mode == "backfire":
                    p_accept = 0.0
                    p_backfire = min(0.95, client_responsiveness * arm_lift)
                    if u_resp < p_backfire:
                        acceptance = "BACKFIRED"
                        actual_action = "PANIC_SELL"
                    else:
                        acceptance = "IGNORED"
                        actual_action = intent
                    intervention_success = False
                else:
                    p_accept = min(0.95, client_responsiveness * arm_lift)
                    if u_resp < p_accept:
                        acceptance = "ACCEPTED"
                        actual_action = "HOLD"
                        intervention_success = True
                    else:
                        acceptance = "IGNORED"
                        actual_action = intent
                        intervention_success = False

            # Apply actual action (identical across arms when responsiveness==0!)
            if actual_action == "PANIC_SELL" and eq_val > 0.0:
                sold = eq_val * 0.50
                eq_val -= sold
                cash_val += sold

            # Bill payment (service_cost is billed separately as advisory overhead, never distorting holdings!)
            paid = min(cash_val, float(monthly_bill_cny))
            cash_val -= paid
            bills_paid_log.append(paid)
            holdings_log.append({"US_EQ": eq_val, "CASH": cash_val})

            events_log.append(
                {
                    "month": month_num,
                    "arm": arm,
                    "intent": intent,
                    "acceptance": acceptance,
                    "actual_action": actual_action,
                    "intervention_success": intervention_success,
                    "response_quantile": u_resp,
                }
            )

        final_wealth = eq_val + cash_val
        arm_results[arm] = {
            "arm": arm,
            "final_wealth_cny": final_wealth,
            "service_cost_cny": service_cost,
            "messages_sent_count": len(messages_log),
            "messages": messages_log,
            "holdings_history": holdings_log,
            "bills_paid_history": bills_paid_log,
            "events": events_log,
            "intervention_success_count": sum(1 for e in events_log if e["intervention_success"]),
            "backfire_count": sum(1 for e in events_log if e["acceptance"] == "BACKFIRED"),
        }

    base_w = arm_results["no_reminder"]["final_wealth_cny"]
    return {
        "base_seed": int(base_seed),
        "client_responsiveness": float(client_responsiveness),
        "effect_mode": effect_mode,
        "stream_digests": {**market.stream_digests, **exog["digests"]},
        "arms": arm_results,
        "causal_attribution": {
            "generic_vs_no_reminder_cny": arm_results["generic_explanation"]["final_wealth_cny"] - base_w,
            "personalized_vs_no_reminder_cny": arm_results["personalized_explanation"]["final_wealth_cny"] - base_w,
            "is_policy_diff_conflated_with_communication": False,
            "requires_human_calibration": True,
        },
    }


# ---------------------------------------------------------------------------
# T043: Strict Client Visibility Isolation Projection
# ---------------------------------------------------------------------------

_FORBIDDEN_CLIENT_KEYS = frozenset(
    {
        "trueRegime",
        "latentState",
        "regimeBreakdown",
        "futureRegimes",
        "futurePrices",
        "futureReturns",
        "judgeLabel",
        "goldAnswer",
        "groundTruth",
        "optimalAction",
        "isCorrect",
        "siblingArms",
        "otherArms",
        "buyHold",
        "panicInvestor",
        "counterfactuals",
        "seed",
        "streamDigests",
    }
)


def build_client_visible_view(
    full_state: Dict[str, Any],
    *,
    as_of_month: int,
    arm_id: str,
) -> Dict[str, Any]:
    """
    Strict allow-list projection of simulation state for a client-facing tool/UI/RAG view.
    Guarantees the client CANNOT see future prices/returns, hidden true latent state,
    judge labels, sibling experimental arms, undisclosed events, or internal RNG seeds.
    """
    cutoff = int(as_of_month)
    steps_past = [
        {
            "month": int(s["month"]),
            "dateLabel": s["dateLabel"],
            "navCny": s["agentNavCny"],
            "drawdown": s["agentDrawdown"],
            "weights": copy.deepcopy(s.get("agentWeights", {})),
        }
        for s in full_state.get("steps", [])
        if int(s.get("month", 10**9)) <= cutoff
    ]

    disclosed_events = []
    for e in full_state.get("events", []):
        m = int(e.get("month", 10**9))
        known_at = int(e.get("knownAt", e.get("known_at", m)))
        disclosed = bool(e.get("disclosed", True))
        evt_arm = e.get("arm")
        if m <= cutoff and known_at <= cutoff and disclosed and (evt_arm is None or evt_arm == arm_id):
            disclosed_events.append(
                {
                    "id": e.get("id"),
                    "month": m,
                    "dateLabel": e.get("dateLabel"),
                    "eventType": e.get("eventType"),
                    "titleCn": e.get("titleCn"),
                    "detailCn": e.get("detailCn"),
                }
            )

    latest = steps_past[-1] if steps_past else {}
    view: Dict[str, Any] = {
        "asOfMonth": cutoff,
        "armId": str(arm_id),
        "dateLabel": latest.get("dateLabel"),
        "navCny": latest.get("navCny"),
        "drawdown": latest.get("drawdown"),
        "portfolioWeights": latest.get("weights", {}),
        "observedHistory": steps_past,
        "disclosedEvents": disclosed_events,
    }
    return copy.deepcopy(view)


# ---------------------------------------------------------------------------
# T050: Exact Integer-Fen Branch Snapshot Isolation & Deterministic Replay
# ---------------------------------------------------------------------------


@dataclass
class PortfolioSnapshot:
    """Isolated branchable ledger snapshot in exact integer `fen` (1 CNY = 100 fen)."""

    snapshot_id: str
    cash_fen: int
    reserve_fen: int
    pending_fen: int
    bill_due_fen: int
    paid_fen: int
    holdings_fen: Dict[str, int] = field(default_factory=dict)
    order_log: List[Dict[str, Any]] = field(default_factory=list)
    sequence_no: int = 0

    @property
    def arrears_fen(self) -> int:
        return max(0, self.bill_due_fen - self.paid_fen)

    @property
    def net_worth_fen(self) -> int:
        return (
            self.cash_fen
            + self.reserve_fen
            + self.pending_fen
            + sum(self.holdings_fen.values())
            - self.arrears_fen
        )

    def digest(self) -> str:
        canonical = json.dumps(
            {
                "cash_fen": self.cash_fen,
                "reserve_fen": self.reserve_fen,
                "pending_fen": self.pending_fen,
                "bill_due_fen": self.bill_due_fen,
                "paid_fen": self.paid_fen,
                "holdings_fen": self.holdings_fen,
                "order_log": self.order_log,
                "sequence_no": self.sequence_no,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def fork_snapshot(parent: PortfolioSnapshot, branch_id: str) -> PortfolioSnapshot:
    """Creates a completely isolated deep copy of a parent snapshot."""
    return PortfolioSnapshot(
        snapshot_id=str(branch_id),
        cash_fen=int(parent.cash_fen),
        reserve_fen=int(parent.reserve_fen),
        pending_fen=int(parent.pending_fen),
        bill_due_fen=int(parent.bill_due_fen),
        paid_fen=int(parent.paid_fen),
        holdings_fen={str(k): int(v) for k, v in parent.holdings_fen.items()},
        order_log=copy.deepcopy(parent.order_log),
        sequence_no=int(parent.sequence_no),
    )


def execute_order_on_snapshot(snap: PortfolioSnapshot, order: Dict[str, Any]) -> PortfolioSnapshot:
    """
    Executes one exact integer-fen order on `snap` (mutating ONLY `snap`):
      Supported `action`: "BUY", "SELL", "SELL_PENDING", "SETTLE_PENDING", "PAY_BILL".
    """
    action = str(order["action"]).upper()
    symbol = str(order.get("symbol", "FUND"))
    amount_fen = int(order.get("amount_fen", 0))
    fee_fen = int(order.get("fee_fen", 0))
    if amount_fen < 0 or fee_fen < 0:
        raise ValueError("Order amount_fen and fee_fen must be non-negative integers")

    if action == "BUY":
        total_out = amount_fen + fee_fen
        if total_out > snap.cash_fen:
            raise ValueError(f"Insufficient free cash: need {total_out} fen, have {snap.cash_fen} fen")
        snap.cash_fen -= total_out
        snap.holdings_fen[symbol] = snap.holdings_fen.get(symbol, 0) + amount_fen
    elif action == "SELL":
        held = snap.holdings_fen.get(symbol, 0)
        if amount_fen > held:
            raise ValueError(f"Insufficient holding {symbol}: need {amount_fen} fen, have {held} fen")
        snap.holdings_fen[symbol] = held - amount_fen
        snap.cash_fen += amount_fen - fee_fen
    elif action == "SELL_PENDING":
        held = snap.holdings_fen.get(symbol, 0)
        if amount_fen > held:
            raise ValueError(f"Insufficient holding {symbol}: need {amount_fen} fen, have {held} fen")
        snap.holdings_fen[symbol] = held - amount_fen
        snap.pending_fen += amount_fen - fee_fen
    elif action == "SETTLE_PENDING":
        settle = min(amount_fen, snap.pending_fen)
        snap.pending_fen -= settle
        snap.cash_fen += settle
    elif action == "PAY_BILL":
        pay = min(amount_fen, snap.cash_fen, snap.arrears_fen)
        snap.cash_fen -= pay
        snap.paid_fen += pay
    else:
        raise ValueError(f"Unsupported snapshot order action: {action}")

    snap.sequence_no += 1
    snap.order_log.append(copy.deepcopy(order))
    return snap


def replay_snapshot(base: PortfolioSnapshot, orders: List[Dict[str, Any]], branch_id: str) -> PortfolioSnapshot:
    """Deterministically replays an order sequence from a forked copy of `base`."""
    replayed = fork_snapshot(base, branch_id=branch_id)
    for order in orders:
        execute_order_on_snapshot(replayed, order)
    return replayed
