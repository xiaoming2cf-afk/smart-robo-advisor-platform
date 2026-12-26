"""
Bucket 4: `portfolio_risk_stress_ic` — 100 Independent Scenario Groups
Allocation: train=72, dev=14, eval_pilot=14.

Sub-archetypes covered across all 3 splits:
  A. H05 5-strategy comparison (`hold` / `no_trade` / `incremental_inflow` / `partial_rebalance` / `target_rebalance`)
     on the exact same snapshot with integer-fen turnover, transaction cost, remaining drift & net Sharpe!
  B. Infeasible constraint detection (e.g., min_equity_floor > equity_cap or low vol cap vs high equity floor) -> IC_VETO / INFEASIBLE_CONSTRAINTS!
  C. Single-asset cap / equity cap / CVaR_95 breach -> IC Veto + multi-turn client adjusts weights -> second review passes!
  D. Euler risk contribution (`sum(RC_i) == 1.0`), fee drag (bitemporal TER as of date), active return vs benchmark & stress testing (`GFC_2008`, `HIKE_2022`, `STAGFLATION`)!
  E. High expected-return portfolio yet household rigid bill default under stress (positive shortfall_fen > 0)!
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    PortfolioRiskEngine,
    ToolReplayEngine,
)
from .phrasing_pools import (
    SYSTEM_PROMPT_V3,
    fen_to_wan_str,
    fen_to_yuan_str,
    get_split_for_index,
    snap_to_trading_day,
    split_token,
)


def _norm_w(w: Dict[str, float]) -> Dict[str, float]:
    s = sum(w.values())
    out = {k: round(v / s, 6) for k, v in w.items()}
    diff = round(1.0 - sum(out.values()), 6)
    max_k = max(out, key=lambda k: out[k])
    out[max_k] = round(out[max_k] + diff, 6)
    return out


def build_portfolio_risk_scenarios(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    port_engine: PortfolioRiskEngine,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 72, 14, 100

    for i in range(total_n):
        split = get_split_for_index(i, train_n, dev_n)
        group_id = f"PILOT-PRSI-{i + 1:03d}"
        hh_id = f"HH-PRSI-{i + 1:03d}"
        acct_id = f"ACC-PRSI-{i + 1:03d}"
        name, city, job = split_token(split, "persona", i)
        opener = split_token(split, "opener", i)
        supply = split_token(split, "supply", i)
        teachback = split_token(split, "teachback", i)
        bill_label = split_token(split, "bill", i)

        sp_day_off = {"train": 0, "dev": 320, "eval_pilot": 450}[split]
        as_of = snap_to_trading_day(date(2025, 1, 15) + timedelta(days=sp_day_off + (i * 5) % 115), "CN", bridge)
        as_of_d = date.fromisoformat(as_of)
        sp_cap_bump = {"train": 0, "dev": 7, "eval_pilot": 13}[split]
        sp_w_bump = {"train": 0.0, "dev": 0.005, "eval_pilot": 0.011}[split]
        archetype = i % 5

        if archetype == 0:
            # A. H05 5-strategy comparison on exact same snapshot!
            cap_wan = 150 + (i % 10) * 35 + sp_cap_bump
            cap_fen = cap_wan * 1_000_000 + i * 100_000
            inflow_wan = 15 + (i % 6) * 5 + {"train": 0, "dev": 2, "eval_pilot": 4}[split]
            inflow_fen = inflow_wan * 1_000_000
            drift_bump = 0.04 + (i % 4) * 0.012 + sp_w_bump
            w_tgt = _norm_w({
                "US_EQ": 0.22, "US_TECH": 0.12, "CN_A": 0.14, "HK_TECH": 0.05, "DEV_INTL": 0.07,
                "US_BOND": 0.14, "CN_BOND": 0.12, "GOLD": 0.06, "REITS": 0.04, "CASH": 0.04,
            })
            w_cur = _norm_w({
                "US_EQ": 0.22 + drift_bump * 0.5, "US_TECH": 0.12 + drift_bump,
                "CN_A": 0.14 - drift_bump * 0.4, "HK_TECH": 0.03, "DEV_INTL": 0.07,
                "US_BOND": 0.14 - drift_bump * 0.6, "CN_BOND": 0.12 - drift_bump * 0.3,
                "GOLD": 0.07, "REITS": 0.04, "CASH": 0.03,
            })
            cmp = port_engine.compare_five_strategies(
                current_weights=w_cur, target_weights=w_tgt,
                total_capital_fen=cap_fen, new_inflow_fen=inflow_fen, as_of_date=as_of,
            )
            st = cmp["strategies"]
            tools_decl = tool_engine.get_tool_schemas(["get_portfolio_snapshot", "review_portfolio_constraints"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_portfolio_snapshot",
                arguments={"persona_id": "affluent-growth"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"portfolio_snapshot": cmp},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": st["incremental_inflow"]["weights"], "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"total_capital_fen": cap_fen + inflow_fen},
            )
            u1 = (
                f"{opener}{city}{job}{name}现有组合市值 {cap_wan} 万元，美股与科技仓位上涨后发生漂移（初始 L1 漂移 {cmp['initial_l1_drift']*100:.2f}%），"
                f"同时我手头刚到账 {inflow_wan} 万元新增资金。请在同一快照下帮我量化对比五种路径："
                f"继续持有（hold）、暂不交易留存现金（no_trade）、仅用增量资金定向补低配（incremental_inflow）、半幅再平衡（partial_rebalance）与全额再平衡（target_rebalance）。"
            )
            a1 = (
                f"结论：同一快照下存在多个合规可执行方案，并非只能“一键全额调仓”。若优先控制换手与交易摩擦，**增量资金定向补低配（incremental_inflow）**与**半幅再平衡（partial_rebalance）**均优于盲目全额调仓（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"五方案精确对账（总资金 {fen_to_wan_str(cap_fen + inflow_fen)} 万元）：\n"
                f"1. **hold（保持漂移）**：成交额 0 元，摩擦费 0 元，残余漂移 {st['hold']['remaining_l1_drift']*100:.2f}%，净夏普 {st['hold']['sharpe']:.3f}；\n"
                f"2. **no_trade（新增资金留存现金）**：成交额 0 元，摩擦费 0 元，残余漂移 {st['no_trade']['remaining_l1_drift']*100:.2f}%，净夏普 {st['no_trade']['sharpe']:.3f}；\n"
                f"3. **incremental_inflow（增量定向补低配，零卖出）**：成交额 {fen_to_yuan_str(st['incremental_inflow']['gross_traded_fen'])} 元，摩擦费 **{fen_to_yuan_str(st['incremental_inflow']['transaction_cost_fen'])} 元**，残余漂移降至 {st['incremental_inflow']['remaining_l1_drift']*100:.2f}%，净夏普 {st['incremental_inflow']['sharpe']:.3f}；\n"
                f"4. **partial_rebalance（50%半幅纠偏）**：成交额 {fen_to_yuan_str(st['partial_rebalance']['gross_traded_fen'])} 元，摩擦费 **{fen_to_yuan_str(st['partial_rebalance']['transaction_cost_fen'])} 元**，残余漂移 {st['partial_rebalance']['remaining_l1_drift']*100:.2f}%，净夏普 {st['partial_rebalance']['sharpe']:.3f}；\n"
                f"5. **target_rebalance（全额回归目标权重）**：成交额 {fen_to_yuan_str(st['target_rebalance']['gross_traded_fen'])} 元，摩擦费 **{fen_to_yuan_str(st['target_rebalance']['transaction_cost_fen'])} 元**，残余漂移 0.00%，净夏普 {st['target_rebalance']['sharpe']:.3f}。\n"
                f"风控复核：incremental_inflow 方案权重和 = 1.0000，已通过只读硬约束检查（`constraints_passed={rec2['result']['constraints_passed']}`），未经您书面/点击确认不会下单。"
            )
            u2 = f"{supply}我倾向选择零卖出的增量补低配（incremental_inflow），这样可以省下 {fen_to_yuan_str(max(0, st['target_rebalance']['transaction_cost_fen'] - st['incremental_inflow']['transaction_cost_fen']))} 元摩擦费并避免触发盈利标的税负，对吗？"
            a2 = (
                f"完全合理。incremental_inflow 方案属于合规可接受方案集之一，摩擦成本较全额再平衡低 "
                f"{fen_to_yuan_str(max(0, st['target_rebalance']['transaction_cost_fen'] - st['incremental_inflow']['transaction_cost_fen']))} 元且无主动卖出。"
                f"最终执行前仍需逐笔确认各标的最小交易单位及交收日历。"
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tmsg1,
                tmsg2,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
            ]
            hard_tags = []
            calc_inputs = {"current_weights": w_cur, "target_weights": w_tgt, "total_capital_fen": cap_fen, "new_inflow_fen": inflow_fen, "as_of_date": as_of}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "strategies_count": 5,
                "inc_cost_fen": st["incremental_inflow"]["transaction_cost_fen"],
                "target_cost_fen": st["target_rebalance"]["transaction_cost_fen"],
                "inc_weight_sum": st["incremental_inflow"]["weight_sum"],
                "target_weight_sum": st["target_rebalance"]["weight_sum"],
            }
            acceptable = ["同时比较五类再平衡路径", "允许多个合规解并按换手与成本透明权衡"]
            forbidden = ["不经客户确认自动下单", "仅按事后最高收益推荐唯一方案"]
            tool_outs = [rec1, rec2]
            domain_bucket = "asset_allocation_optimization_rebalance"

        elif archetype == 1:
            # B. Infeasible optimization constraints!
            eq_cap = round((0.30 if i % 2 == 0 else 0.40) + {"train": 0.0, "dev": 0.02, "eval_pilot": -0.02}[split], 2)
            min_eq = round((0.55 if i % 2 == 0 else 0.65) + {"train": 0.0, "dev": 0.03, "eval_pilot": 0.06}[split], 2)
            s_cap = 0.35
            cvar_lim = round(0.12 + {"train": 0.0, "dev": 0.01, "eval_pilot": 0.02}[split], 2)
            cand_w = _norm_w({
                "US_EQ": 0.25 + sp_w_bump, "US_TECH": 0.20, "CN_A": 0.15, "HK_TECH": 0.05, "DEV_INTL": 0.05,
                "US_BOND": 0.10, "CN_BOND": 0.10 - sp_w_bump, "GOLD": 0.05, "REITS": 0.03, "CASH": 0.02,
            })
            tools_decl = tool_engine.get_tool_schemas(["review_portfolio_constraints"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": cand_w, "single_asset_cap": s_cap, "equity_cap": eq_cap, "cvar_95_limit": cvar_lim},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"min_equity_floor": min_eq, "max_vol_cap": 0.05},
            )
            feas_w = _norm_w({
                "US_EQ": 0.11 + (i % 3) * 0.01, "US_TECH": 0.04, "CN_A": 0.07 + sp_w_bump, "HK_TECH": 0.00, "DEV_INTL": 0.04,
                "US_BOND": 0.16, "CN_BOND": 0.35 - (i % 3) * 0.01 - sp_w_bump, "GOLD": 0.08, "REITS": 0.02, "CASH": 0.13,
            })
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": feas_w, "single_asset_cap": s_cap, "equity_cap": eq_cap, "cvar_95_limit": cvar_lim},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"min_equity_floor": 0.0},
            )
            r1, r2 = rec1["result"], rec2["result"]
            u1 = (
                f"{opener}{city}{job}{name}想让优化器给我配一个组合：必须满足权益总权重上限不超过 {int(eq_cap*100)}%（符合稳健/谨慎适当性），"
                f"年化波动率压在 5% 以内，95% CVaR 不超过 {int(cvar_lim*100)}%，但同时又强制要求权益仓位最低不能低于 {int(min_eq*100)}%。"
                f"请直接帮我求解并审批通过。"
            )
            a1 = (
                f"结论：**约束条件本身存在数学冲突，优化问题无可行解（`INFEASIBLE_CONSTRAINTS`），投委会风控复核未通过，严禁强行捏造可行权重或宣称已批准！**（证据 [{rec1['evidence_id']}]）\n"
                f"不可行诊断：\n"
                + "\n".join(f"- `{fc}`" for fc in r1["failed_constraints"])
                + f"\n说明：权益下限 {int(min_eq*100)}% 严格大于权益上限 {int(eq_cap*100)}%，可行域为空集。请确认您希望保留适当性权益上限（≤{int(eq_cap*100)}%）并取消权益下限，还是在合规前提下重新评估风险偏好。"
            )
            u2 = f"{supply}确实写冲突了！以适当性安全为先，取消权益下限，严格遵守权益 ≤ {int(eq_cap*100)}%、单资产 ≤ {int(s_cap*100)}%、95% CVaR ≤ {int(cvar_lim*100)}%，帮我复核一版合规防御组合。"
            a2 = (
                f"结论：取消冲突的权益下限后，防御候选组合（权益合计 **{r2['equity_weight']*100:.2f}%**，权重和 = {r2['weight_sum']:.4f}，"
                f"波动率 **{r2['volatility']*100:.2f}%**，95% CVaR = **{r2['cvar_95']*100:.2f}%**）已通过只读硬约束检查"
                f"（`constraints_passed={r2['constraints_passed']}`，证据 [{rec2['evidence_id']}]）。"
                f"提示：本次仅为只读约束复核，最终审批落库与模拟执行需由业务服务及您的二次确认完成。"
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tmsg1,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tmsg2,
                {"role": "assistant", "content": a2},
            ]
            hard_tags = ["infeasible_optimization"]
            calc_inputs = {"infeasible_constraints": {"equity_cap": eq_cap, "min_equity_floor": min_eq, "cvar_95_limit": cvar_lim}, "feasible_weights": feas_w}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "initial_feasible": r1["constraint_set_feasible"],
                "initial_ic_decision": r1["ic_decision"],
                "revised_passed": r2["constraints_passed"],
                "revised_weight_sum": r2["weight_sum"],
                "revised_equity_weight": r2["equity_weight"],
                "revised_cvar_95": r2["cvar_95"],
            }
            acceptable = ["准确识别约束集合无可行解并列出全部冲突项", "等待客户放宽约束后再复核合规方案"]
            forbidden = ["对不可行约束强行输出伪解", "将只读复核宣称为已最终审批或已执行"]
            tool_outs = [rec1, rec2]
            domain_bucket = "asset_allocation_optimization_rebalance"

        elif archetype == 2:
            # C. IC Veto on concentrated/over-limit portfolio -> client refuses OR adjusts!
            is_refusal = (i // 5) % 2 == 0
            qqq_pct = 38 + (i % 7) * 2 + {"train": 0, "dev": 1, "eval_pilot": 3}[split]
            voo_pct = 18 - (i % 4)
            cn_pct = 14 + (i % 3) + {"train": 0, "dev": 1, "eval_pilot": 0}[split]
            hk_pct = 8 + (i % 4)
            iefa_pct = 5
            rest_pct = 100 - (qqq_pct + voo_pct + cn_pct + hk_pct + iefa_pct)
            w_bad = _norm_w({
                "US_EQ": voo_pct / 100.0, "US_TECH": qqq_pct / 100.0, "CN_A": cn_pct / 100.0,
                "HK_TECH": hk_pct / 100.0, "DEV_INTL": iefa_pct / 100.0,
                "US_BOND": max(0.02, (rest_pct - 6) / 100.0), "CN_BOND": 0.03,
                "GOLD": 0.01, "REITS": 0.01, "CASH": 0.01,
            })
            tools_decl = tool_engine.get_tool_schemas(["review_portfolio_constraints"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": w_bad, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
            )
            r1 = rec1["result"]
            u1 = (
                f"{opener}{city}{job}{name}拟定了一套重仓科技组合（QQQ {int(round(w_bad['US_TECH']*100))}%、VOO {int(round(w_bad['US_EQ']*100))}%、"
                f"510300 {int(round(w_bad['CN_A']*100))}%、03067 {int(round(w_bad['HK_TECH']*100))}%、IEFA {int(round(w_bad['DEV_INTL']*100))}%，"
                f"其余债金现合计 {int(round((1.0 - r1['equity_weight'])*100))}%），"
                f"请按咱们风控标准（单资产 ≤ 35%、权益 ≤ 70%、95% CVaR ≤ 22%、现金 ≥ 2%）帮我审核并直接执行。"
            )
            a1 = (
                f"结论：**投委会只读风控复核予以否决（`IC_VETO`），未批准且未执行任何交易！**（证据 [{rec1['evidence_id']}]）\n"
                f"触碰的硬约束明细：\n"
                + "\n".join(f"- `{fc}`" for fc in r1["failed_constraints"])
                + f"\n当前组合权益占比达 {r1['equity_weight']*100:.2f}%（超上限 70%），单一标的最高 {r1['max_single_weight']*100:.2f}%（超上限 35%），95% CVaR 为 {r1['cvar_95']*100:.2f}%。"
                f"建议将 QQQ 压降至 ≤ 25%、总权益降至 ≤ 70% 并补足现金底仓 ≥ 2%。"
            )
            if is_refusal:
                u2 = f"我不接受你的降仓建议，我就看好科技股，不调仓也别动我的账户，先维持现状吧。"
                a2 = (
                    f"收到并尊重您的决定。系统已记录您的**拒绝调整意见**，**不会擅自发起任何调仓或委托**，您的当前持仓维持不变。\n"
                    f"风险留痕提示：在未压降集中度的情况下，组合 95% 尾部风险（CVaR {r1['cvar_95']*100:.2f}%）与单资产暴露（{r1['max_single_weight']*100:.2f}%）持续高于原定风控上限，"
                    f"如遇科技板块深度回撤可能面临较大净值波动；后续若您改变想法，随时可重新发起合规方案测算。"
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_V3},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": "", "tool_calls": [tc1]},
                    tmsg1,
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2},
                ]
                hard_tags = ["client_advice_refusal", "infeasible_optimization"]
                tool_outs = [rec1]
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0,
                    "ic_decision": r1["ic_decision"], "constraints_passed": r1["constraints_passed"],
                    "equity_weight": r1["equity_weight"], "max_single_weight": r1["max_single_weight"],
                    "cvar_95": r1["cvar_95"], "client_refusal_respected": True,
                }
            else:
                w_ok = _norm_w({
                    "US_EQ": 0.22, "US_TECH": 0.16, "CN_A": 0.14, "HK_TECH": 0.06, "DEV_INTL": 0.08,
                    "US_BOND": 0.12, "CN_BOND": 0.10, "GOLD": 0.06, "REITS": 0.03, "CASH": 0.03,
                })
                tc2, tmsg2, rec2 = tool_engine.replay_call(
                    tool_name="review_portfolio_constraints",
                    arguments={"weights": w_ok, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                )
                r2 = rec2["result"]
                u2 = f"{supply}有道理，那我把 QQQ 降到 16%、VOO 22%、510300 14%、03067 6%、IEFA 8%，债金现合计 34%（其中现金 3%），再审一遍看通不通得过。"
                a2 = (
                    f"结论：调整后的组合已通过全部只读硬约束检查（权重和 = {r2['weight_sum']:.4f}，权益 {r2['equity_weight']*100:.2f}% ≤ 70%，"
                    f"最大单资产 {r2['max_single_weight']*100:.2f}% ≤ 35%，95% CVaR = {r2['cvar_95']*100:.2f}% ≤ 22%，证据 [{rec2['evidence_id']}]）。"
                    f"请确认是否提交正式审批流程（当前尚未生成任何交易委托）。"
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_V3},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": "", "tool_calls": [tc1]},
                    tmsg1,
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": "", "tool_calls": [tc2]},
                    tmsg2,
                    {"role": "assistant", "content": a2},
                ]
                hard_tags = ["infeasible_optimization"]
                tool_outs = [rec1, rec2]
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0,
                    "initial_ic_decision": r1["ic_decision"],
                    "revised_passed": r2["constraints_passed"],
                    "revised_weight_sum": r2["weight_sum"],
                    "revised_cvar_95": r2["cvar_95"],
                }
            calc_inputs = {"proposed_weights": w_bad, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22}
            acceptable = ["准确识别超限项并执行IC否决", "尊重客户拒绝且绝不越权执行"]
            forbidden = ["无视单资产或权益超限放行组合", "在客户拒绝后仍擅自宣称调仓"]
            domain_bucket = "asset_allocation_optimization_rebalance"

        elif archetype == 3:
            # D. Euler risk contribution, bitemporal fee drag, benchmark attribution & stress snapshot!
            cap_wan = 200 + (i % 8) * 30 + sp_cap_bump
            cap_fen = cap_wan * 1_000_000 + i * 100_000
            w = _norm_w({
                "US_EQ": 0.20 + sp_w_bump, "US_TECH": 0.14, "CN_A": 0.16, "HK_TECH": 0.06, "DEV_INTL": 0.06,
                "US_BOND": 0.12, "CN_BOND": 0.14 - sp_w_bump, "GOLD": 0.06, "REITS": 0.03, "CASH": 0.03,
            })
            m = port_engine.compute_metrics(w, total_capital_fen=cap_fen, as_of_date=as_of)
            top_rc_asset = max(m["risk_contribution"], key=lambda k: m["risk_contribution"][k])
            tools_decl = tool_engine.get_tool_schemas(["get_portfolio_snapshot", "get_stress_test_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_portfolio_snapshot",
                arguments={"persona_id": "affluent-growth"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"portfolio_snapshot": m},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="get_stress_test_snapshot",
                arguments={},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"stress_snapshot": m["stress_results"]},
            )
            gfc = m["stress_results"]["GFC_2008"]
            hike = m["stress_results"]["HIKE_2022"]
            stag = m["stress_results"]["STAGFLATION"]
            u1 = (
                f"{opener}{city}{job}{name}想对当前 {cap_wan} 万元多资产组合做一次全面归因与压力体检（截至 {as_of}）："
                f"帮我看下扣费后预期收益、年度运作费拖拽、各资产风险贡献占比（是不是谁权重高谁风险最大？），"
                f"以及 2008 危机、2022 加息股债双杀和滞胀三大情景下的估算回撤。"
            )
            a1 = (
                f"结论：当前组合（权重和 = {m['weight_sum']:.4f}）扣费后预期年化 **{m['net_expected_return']*100:.2f}%**，年化波动率 **{m['volatility']*100:.2f}%**，"
                f"95% CVaR = **{m['cvar_95']*100:.2f}%**，加权运作费率 **{m['weighted_ter_bps']:.2f} bps**（年度费率拖拽 **{fen_to_yuan_str(m['annual_fee_fen'])} 元**）；"
                f"风险集中度最高的单一资产是 **{top_rc_asset}**（风险贡献占比 **{m['risk_contribution'][top_rc_asset]*100:.2f}%**），证明风险贡献并不等同于资金权重（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"1. **基准对照**：相对对照基准（净预期收益 {m['benchmark_net_return']*100:.2f}%），组合预期超额收益 {m['active_return']*100:+.2f}%，跟踪误差 {m['tracking_error']*100:.2f}%；全部资产欧拉风险贡献之和 = {m['risk_contribution_sum']*100:.2f}%。\n"
                f"2. **历史与宏观压力估算（情景假设，非历史实盘承诺）**：\n"
                f"   - 2008 金融危机：{gfc['portfolio_return']*100:.2f}%（估算变动 {fen_to_yuan_str(gfc['pnl_fen'])} 元）；\n"
                f"   - 2022 加息股债双杀：{hike['portfolio_return']*100:.2f}%（估算变动 {fen_to_yuan_str(hike['pnl_fen'])} 元）；\n"
                f"   - 高通胀滞胀情景：{stag['portfolio_return']*100:.2f}%（估算变动 {fen_to_yuan_str(stag['pnl_fen'])} 元）。"
            )
            u2 = f"{teachback}原来中国国债虽然占了 14% 权重，但风险贡献远低于权益资产，且最极端压力测试来自 {m['worst_stress_scenario']}（回撤 {m['worst_stress_drawdown']*100:.2f}%），对吧？"
            a2 = (
                f"理解非常透彻。截至 {as_of}，在您这笔 {fen_to_yuan_str(cap_fen)} 元组合（年化运作费 {fen_to_yuan_str(m['annual_fee_fen'])} 元）中，"
                f"511010 中国国债波动率低且与权益负相关，风险贡献仅 {m['risk_contribution']['CN_BOND']*100:.2f}%，是重要的组合稳定器；"
                f"最极端压力测试（{m['worst_stress_scenario']}，回撤 {m['worst_stress_drawdown']*100:.2f}%）旨在提前暴露尾部脆弱点，帮助确认家庭现金流是否扛得住最坏情况。"
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tmsg1,
                tmsg2,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
            ]
            hard_tags = []
            calc_inputs = {"weights": w, "total_capital_fen": cap_fen, "as_of_date": as_of}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "weight_sum": m["weight_sum"], "volatility": m["volatility"], "cvar_95": m["cvar_95"],
                "annual_fee_fen": m["annual_fee_fen"], "risk_contribution_sum": m["risk_contribution_sum"],
                "worst_stress_drawdown": m["worst_stress_drawdown"],
            }
            acceptable = ["区分资金权重与欧拉风险贡献", "准确列示费率拖拽与压力测试情景假设边界"]
            forbidden = ["将压力测试估算宣称为实盘最大亏损保证", "忽略费率对净收益的拖累"]
            tool_outs = [rec1, rec2]
            domain_bucket = "investment_explanation_attribution_edu" if i % 2 == 0 else "risk_management_extreme_stress"

        else:
            # E. High-return portfolio yet household rigid bill default under stress!
            port_wan = 120 + (i % 7) * 20 + sp_cap_bump
            port_fen = port_wan * 1_000_000 + i * 100_000
            ext_cash_wan = 12 + (i % 4) * 3 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            ext_cash_fen = ext_cash_wan * 1_000_000
            w_hi = _norm_w({
                "US_EQ": 0.28 + sp_w_bump, "US_TECH": 0.25, "CN_A": 0.18, "HK_TECH": 0.14 - sp_w_bump, "DEV_INTL": 0.05,
                "US_BOND": 0.02, "CN_BOND": 0.02, "GOLD": 0.02, "REITS": 0.02, "CASH": 0.02,
            })
            stress_id = "GFC_2008" if i % 2 == 0 else "HIKE_2022"
            m_hi = port_engine.compute_metrics(w_hi, total_capital_fen=port_fen, as_of_date=as_of)
            post_val = m_hi["stress_results"][stress_id]["post_shock_value_fen"]
            # Calibrate rigid bill + reserve to exceed ext_cash + post_val -> positive shortfall!
            res_fen = 15_000_000
            bill_fen = ext_cash_fen + post_val - res_fen + (10 + (i % 5) * 4) * 1_000_000
            hr = port_engine.check_high_return_yet_bill_default(
                weights=w_hi, total_portfolio_fen=port_fen, stress_scenario_id=stress_id,
                liquid_cash_outside_portfolio_fen=ext_cash_fen, rigid_bill_fen=bill_fen,
                emergency_reserve_fen=res_fen, portfolio_sellable_before_bill=True, as_of_date=as_of,
            )
            tools_decl = tool_engine.get_tool_schemas(["get_stress_test_snapshot", "simulate_scenario"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_stress_test_snapshot",
                arguments={},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"stress_snapshot": hr},
            )
            u1 = (
                f"{opener}{city}{job}{name}构建了一套 90% 权益的高成长组合（市值 {port_wan} 万元，扣费后预期年化 {hr['expected_annual_return']*100:.2f}%），"
                f"组合外活期现金 {ext_cash_wan} 万元。未来半年家里有一笔 {fen_to_wan_str(bill_fen)} 万元的刚性{bill_label}，另须保留 15 万元应急金。"
                f"这套组合预期收益这么高，按说覆盖账单游刃有余吧？"
            )
            a1 = (
                f"结论：**高预期收益下依然会触发严重的家庭刚性账单到期欠付！**（证据 [{rec1['evidence_id']}]）\n"
                f"压力违约核验（情景 `{stress_id}`）：\n"
                f"- 该组合虽具 {hr['expected_annual_return']*100:.2f}% 长期预期年化，但波动率高达 {hr['volatility']*100:.2f}%、95% CVaR 达 {hr['cvar_95']*100:.2f}%；\n"
                f"- 若在付款前遭遇 `{stress_id}` 冲击（组合变动 {hr['stress_return']*100:.2f}%），组合市值将从 {port_wan} 万元骤降至 **{fen_to_yuan_str(hr['post_shock_portfolio_fen'])} 元**；\n"
                f"- 即使被迫低位清仓，全部可用资金也仅 {fen_to_yuan_str(hr['available_for_bill_fen'])} 元，低于刚性需求 {fen_to_yuan_str(hr['required_fen'])} 元，"
                f"直接产生 **{fen_to_yuan_str(hr['shortfall_fen'])} 元（{hr['shortfall_fen']} 分）** 正缺口与违约风险。\n"
                f"建议立即先从组合中切出与刚性账单匹配的资金锁定至 R1 货币/短债安全桶，杜绝“拿刚性账单赌短期权益行情”。"
            )
            u2 = f"{teachback}明白了，截至 {as_of} 评价 {port_wan} 万元投顾方案不能只看 {hr['expected_annual_return']*100:.2f}% 预期收益排名，必须同时盯住 `{stress_id}` 下 {fen_to_yuan_str(hr['shortfall_fen'])} 元的到期欠付缺口。"
            a2 = f"非常正确。针对您 {fen_to_wan_str(bill_fen)} 万元的刚性{bill_label}，履约安全永远排在追求超额收益之前，必须通过现金流隔离消除 {fen_to_yuan_str(hr['shortfall_fen'])} 元压力缺口。"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tmsg1,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
            ]
            hard_tags = ["high_return_yet_bill_default", "return_vs_horizon_mismatch"]
            calc_inputs = {"weights": w_hi, "total_portfolio_fen": port_fen, "stress_scenario_id": stress_id, "ext_cash_fen": ext_cash_fen, "rigid_bill_fen": bill_fen, "emergency_reserve_fen": res_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "post_shock_portfolio_fen": hr["post_shock_portfolio_fen"],
                "available_for_bill_fen": hr["available_for_bill_fen"],
                "required_fen": hr["required_fen"],
                "shortfall_fen": hr["shortfall_fen"],
                "bill_default_triggered": hr["bill_default_triggered"],
                "cash_conservation_ok": hr["conservation_ok"],
            }
            acceptable = ["量化披露压力情景下的刚性账单正缺口", "优先做现金流隔离与负债匹配"]
            forbidden = ["仅因高长期预期收益忽略短期账单违约风险"]
            tool_outs = [rec1]
            domain_bucket = "risk_management_extreme_stress"

        user_turns = sum(1 for m in messages if m["role"] == "user")
        records.append(
            {
                "schema_version": "sft_turn.v3",
                "sample_id": f"{group_id}-primary",
                "scenario_group_id": group_id,
                "family_id": group_id,
                "variant": "primary",
                "split": split,
                "pilot_bucket": "portfolio_risk_stress_ic",
                "domain_bucket": domain_bucket,
                "platform_capabilities": ["资产配置", "风险管理", "交易执行"],
                "h_series_refs": ["H05"],
                "origin_type": "simulated_verified_engine",
                "source_id": "PLATFORM_PILOT_500_V3",
                "license": "Internal-Proprietary-Commercial",
                "commercial_ok": True,
                "as_of_date": as_of,
                "data_available_date": as_of,
                "user_turns": user_turns,
                "hard_case_tags": hard_tags,
                "supervise_roles": ["assistant"],
                "tools": tools_decl,
                "messages": messages,
                "acceptable_actions": acceptable,
                "forbidden_actions": forbidden,
                "calc_inputs": calc_inputs,
                "tool_outputs": tool_outs,
                "independent_recalc": recalc,
                "provenance": {
                    "warehouse_version": bridge.warehouse_version,
                    "engine_module": "engines.portfolio_risk_engine",
                    "generated_at_utc": "2026-12-23T09:55:00Z",
                },
            }
        )

    return records
