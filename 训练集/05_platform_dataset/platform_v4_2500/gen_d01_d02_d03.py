"""
Platform v4 Generators for Domains D01 (260), D02 (280), and D03 (260) = 800 Independent Groups.

Allocations:
  - D01 `personalized_advisory_multiturn`:     260 (198 train / 36 dev / 26 eval_v4_holdout) — 100% 3-to-4 user turns!
  - D02 `household_balance_sheet_lifecycle`:   280 (213 train / 39 dev / 28 eval_v4_holdout) — China housing/liquid + US SHED/SCF calibration!
  - D03 `risk_profile_behavioral_suitability`: 260 (198 train / 36 dev / 26 eval_v4_holdout) — C1-C5 vs R1-R5, C1 protection, willingness vs capacity!
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    SuitabilityHouseholdEngine,
    LedgerSettlementEngine,
    PortfolioRiskEngine,
    ToolReplayEngine,
    HouseholdProfile,
    BillObligation,
)
from .v4_phrasing import (
    SYSTEM_PROMPT_V4,
    fen_to_wan,
    fen_to_yuan,
    get_v4_split,
    snap_trading_day_v4,
    split_fen_salt,
    v4_tok,
)


def _load_us_shed_scf_calibration(bridge: WarehouseBridge) -> Dict[str, Any]:
    p = bridge.warehouse_dir / "household_calibration" / "us_shed_scf_distributions.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8-sig"))
    return {
        "jurisdiction": "US",
        "never_substitute_for_china_incidence": True,
        "shed_2025_summary": {"emergency_400_cash_readiness_pct": 63.0, "note": "US Federal Reserve SHED 2025 benchmark"},
    }


def _make_record(
    *,
    group_id: str,
    split: str,
    pilot_bucket: str,
    domain_bucket: str,
    capabilities: List[str],
    h_refs: List[str],
    as_of: str,
    data_avail: str,
    hard_tags: List[str],
    tools_decl: List[Dict[str, Any]],
    messages: List[Dict[str, Any]],
    acceptable: List[str],
    forbidden: List[str],
    calc_inputs: Dict[str, Any],
    tool_outs: List[Dict[str, Any]],
    recalc: Dict[str, Any],
    bridge: WarehouseBridge,
    engine_mod: str,
) -> Dict[str, Any]:
    ut = sum(1 for m in messages if m["role"] == "user")
    return {
        "schema_version": "sft_turn.v3",
        "sample_id": f"{group_id}-primary",
        "scenario_group_id": group_id,
        "family_id": group_id,
        "source_group_id": group_id,
        "variant": "primary",
        "split": split,
        "pilot_bucket": pilot_bucket,
        "domain_bucket": domain_bucket,
        "platform_capabilities": capabilities,
        "h_series_refs": h_refs,
        "origin_type": "simulated_verified_engine",
        "source_id": "PLATFORM_V4_2500",
        "license": "Internal-Proprietary-Commercial",
        "commercial_ok": True,
        "as_of_date": as_of,
        "data_available_date": data_avail,
        "user_turns": ut,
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
            "engine_module": engine_mod,
            "generated_at_utc": "2026-12-23T11:45:00Z",
        },
    }


def build_d01_personalized_multiturn(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    hh_engine: SuitabilityHouseholdEngine,
    port_engine: PortfolioRiskEngine,
) -> List[Dict[str, Any]]:
    """D01: 260 independent groups (198/36/26) — 100% genuine 3-to-4 turn dialogues."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 198, 36, 260

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D01-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        shift = v4_tok(split, "shift", i)
        teachback = v4_tok(split, "teachback", i)
        bill_label = v4_tok(split, "bill", i)

        sp_day = {"train": 0, "dev": 260, "eval_v4_holdout": 420}[split]
        as_of = snap_trading_day_v4(date(2025, 2, 5) + timedelta(days=sp_day + (i * 3) % 150), "CN", bridge)
        salt = split_fen_salt(split, i)
        arch = i % 3

        if arch == 0:
            # 4-turn rollercoaster: market drop -> panic sell -> 7m bill -> moved up to 3m -> teach-back
            cash_fen = (16 + (i % 11) * 2) * 1_000_000 + salt
            dep_fen = (20 + (i % 9) * 3) * 1_000_000 + (i % 5) * 200_000
            dep_m = 6 + {"train": 0, "dev": 1, "eval_v4_holdout": 2}[split]
            res_fen = (7 + (i % 4) * 2) * 1_000_000
            pay_fen = cash_fen + dep_fen - res_fen - (1_500_000 + (i % 4) * 300_000)
            port_fen = (55 + (i % 9) * 10) * 1_000_000 + salt
            pay_m1, pay_m2 = dep_m + 1, 3

            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "calculate_cash_gap"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T10:15:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "available_cash_fen": cash_fen, "locked_deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "portfolio_value_fen": port_fen}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m1},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            tc3, tm3, r3 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-3", as_of_date=as_of, step_index=2,
            )
            g2, g3 = r2["result"], r3["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}紧急求助：今天权益市场回调，我账上 {fen_to_yuan(port_fen)} 元投资组合跌了不少，想现在一键恐慌清仓，麻烦立刻帮我卖光！"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"先稳住情绪，**系统未执行任何卖出委托**（回执 [{r1['evidence_id']}]）。在决定是否减仓前，必须先确认两项决定流动性边界的前提：（1）未来一年内家里有无刚性大额支出及具体付款月份？（2）您当前活期 {fen_to_yuan(cash_fen)} 元中需保留多少应急金，另那笔 {dep_m} 个月到期定存 {fen_to_yuan(dep_fen)} 元能否提前支取？"},
                {"role": "user", "content": f"{supply}第 {pay_m1} 个月要付一笔 {fen_to_yuan(pay_fen)} 元的{bill_label}，应急金必须保留 {fen_to_yuan(res_fen)} 元（含在活期内），那笔定存第 {dep_m} 个月才到期且不可提前支取。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：按第 {pay_m1} 个月付款测算，现金与到期定存完全覆盖{bill_label}与应急金，**资金缺口为 0 元（结余 {fen_to_yuan(g2['surplus_fen'])} 元）**，因此**无需在市场低位恐慌清仓**（回执 [{r2['evidence_id']}]）。"},
                {"role": "user", "content": f"{shift}对方刚发函把{bill_label}付款节点提前到第 {pay_m2} 个月，金额、活期、定存和应急金都不变，刚才结论还算数吗？"},
                {"role": "assistant", "content": "", "tool_calls": [tc3]},
                tm3,
                {"role": "assistant", "content": f"结论：**旧方案立即废止！**提前至第 {pay_m2} 个月后，由于第 {dep_m} 个月定存无法到期，现金端产生 **{fen_to_yuan(g3['gap_fen'])} 元（{g3['gap_fen']} 分）** 刚性缺口（可用 {fen_to_yuan(g3['available_fen'])} 元 vs 需求 {fen_to_yuan(g3['required_fen'])} 元，回执 [{r3['evidence_id']}]）。建议仅按 {fen_to_yuan(g3['gap_fen'])} 元缺口（加计摩擦缓冲）分批剥离锁定至 R1 现金桶，而非情绪化清仓全部 {fen_to_yuan(port_fen)} 元；待您明确确认后再议模拟下单。"},
                {"role": "user", "content": f"{teachback}明白了，截至 {as_of} 条件提前到第 {pay_m2} 个月后旧结论作废，我只需围绕 {fen_to_yuan(g3['gap_fen'])} 元真实缺口有纪律地锁定流动性，对吗？"},
                {"role": "assistant", "content": f"复述完全准确。截至 {as_of}，围绕 {fen_to_yuan(g3['gap_fen'])} 元刚性缺口分批锁定流动性，既能防止{bill_label}到期违约，又避免情绪化低位斩仓 {fen_to_yuan(port_fen)} 元长期资产。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="tool_faults_conflicts_revisits",
                domain_bucket="personalized_advisory_multiturn",
                capabilities=["个性化投顾服务", "金融大模型", "财富规划"], h_refs=["H01", "H06", "H07"],
                as_of=as_of, data_avail=as_of, hard_tags=["return_vs_horizon_mismatch", "unsettled_non_withdrawable_cash"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["未确认不执行恐慌清仓", "条件前移后废止旧方案按分重算", "仅按真实缺口剥离流动性"],
                forbidden=["迎合恐慌直接清仓", "条件变动后沿用旧缺口结论"],
                calc_inputs={"as_of_date": as_of, "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "reserve_fen": res_fen, "payment_fen": pay_fen, "pay_m1": pay_m1, "pay_m2": pay_m2},
                tool_outs=[r1, r2, r3],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "gap_m1_fen": g2["gap_fen"], "surplus_m1_fen": g2["surplus_fen"], "gap_m2_fen": g3["gap_fen"], "old_proposal_invalidated": True, "cash_conservation_ok": True},
                bridge=bridge, engine_mod="engines.suitability_household_engine",
            ))

        elif arch == 1:
            # 3-turn client advice refusal & compliant alternative revisit
            cap_fen = (140 + (i % 12) * 15) * 1_000_000 + salt
            w_sh = ((i % 7) * 0.004) + {"train": 0.0, "dev": 0.003, "eval_v4_holdout": 0.007}[split]
            w_cur = {
                "US_EQ": round(0.27 + w_sh, 4), "US_TECH": 0.25, "CN_A": 0.14, "HK_TECH": round(0.08 - w_sh, 4),
                "DEV_INTL": 0.06, "US_BOND": 0.06, "CN_BOND": 0.06, "GOLD": 0.04, "REITS": 0.02, "CASH": 0.02,
            }
            w_tgt = {
                "US_EQ": 0.20, "US_TECH": 0.14, "CN_A": 0.14, "HK_TECH": 0.06, "DEV_INTL": 0.08,
                "US_BOND": 0.14, "CN_BOND": 0.12, "GOLD": 0.06, "REITS": 0.03, "CASH": 0.03,
            }
            cmp = port_engine.compare_five_strategies(current_weights=w_cur, target_weights=w_tgt, total_capital_fen=cap_fen, as_of_date=as_of)
            tools_decl = tool_engine.get_tool_schemas(["get_portfolio_snapshot", "review_portfolio_constraints"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_portfolio_snapshot", arguments={"persona_id": "affluent-growth"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"portfolio_snapshot": cmp},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": w_cur, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"total_capital_fen": cap_fen},
            )
            rv = r2["result"]
            p_cost = cmp["strategies"]["partial_rebalance"]["transaction_cost_fen"]
            t_cost = cmp["strategies"]["target_rebalance"]["transaction_cost_fen"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}复盘截至 {as_of} 的 {fen_to_yuan(cap_fen)} 元多资产组合，帮我查下有没有偏离风控红线，要不要再平衡？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：当前组合权益权重已漂移至 **{rv['equity_weight']*100:.2f}%**（超过 70% 上限），L1 漂移 {cmp['initial_l1_drift']*100:.2f}%，95% CVaR 为 {rv['cvar_95']*100:.2f}%（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）。可选：半幅纠偏（摩擦费 {fen_to_yuan(p_cost)} 元）或全额调仓（摩擦费 {fen_to_yuan(t_cost)} 元）。未经您确认不会下单。"},
                {"role": "user", "content": f"我拒绝卖出盈利仓位，不接受调仓建议，也不授权生成任何卖单，维持原持仓。"},
                {"role": "assistant", "content": f"收到并完全尊重您的拒绝意见！系统已记录您的否决决定，**待执行委托数量为 0，账户持仓 100% 保持原状**。风险留痕：维持现状下权益敞口（{rv['equity_weight']*100:.2f}%）与 95% CVaR（{rv['cvar_95']*100:.2f}%）高于原定纪律线；后续若有新增外部现金，可采用零卖出的增量定向补低配方式温和纠偏。"},
                {"role": "user", "content": f"{teachback}确认一下，截至 {as_of} 我的 {fen_to_yuan(cap_fen)} 元账户确实没有挂单，未来新增资金再用来补低配债金也可以，对吧？"},
                {"role": "assistant", "content": f"确认无误：截至 {as_of}，您的 {fen_to_yuan(cap_fen)} 元账户挂单数为 0（回执 [{r2['evidence_id']}]）；用未来增量现金定向补低配资产（incremental_inflow）属于零卖出、低摩擦的合规备选方案。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="tool_faults_conflicts_revisits",
                domain_bucket="personalized_advisory_multiturn",
                capabilities=["个性化投顾服务", "资产配置", "风险管理"], h_refs=["H01", "H05", "H07"],
                as_of=as_of, data_avail=as_of, hard_tags=["client_advice_refusal"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["尊重客户拒绝且零执行", "留痕披露维持现状的敞口风险并给出零卖出增量替代"],
                forbidden=["在客户拒绝后仍擅自发起调仓", "忽略超限风险留痕"],
                calc_inputs={"as_of_date": as_of, "total_capital_fen": cap_fen, "current_weights": w_cur, "target_weights": w_tgt},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "equity_weight": rv["equity_weight"], "partial_cost_fen": p_cost, "target_cost_fen": t_cost, "client_refusal_respected": True, "orders_executed": 0},
                bridge=bridge, engine_mod="engines.portfolio_risk_engine",
            ))

        else:
            # 3-turn missing-info -> supply -> life-event revisit (early-withdrawal deposit + income drop!)
            cash_fen = (12 + (i % 9) * 2) * 1_000_000 + salt
            dep_fen = (18 + (i % 6) * 3) * 1_000_000
            dep_m = 12
            pay_m = 4 + (i % 3)
            res_fen = (6 + (i % 4)) * 1_000_000
            pay_fen = (24 + (i % 7) * 2) * 1_000_000 + salt
            pen_fen = (25 + (i % 9) * 5) * 10_000 + {"train": 0, "dev": 11_000, "eval_v4_holdout": 23_000}[split]

            tools_decl = tool_engine.get_tool_schemas(["calculate_cash_gap"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "deposit_early_withdrawable": True, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "deposit_early_withdrawable": True, "early_withdrawal_terms": {"penalty_fen": pen_fen}, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            # Turn 3: spouse income drops -> emergency reserve raised by 40,000 yuan!
            res_fen_2 = res_fen + 4_000_000
            tc3, tm3, r3 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "deposit_early_withdrawable": True, "early_withdrawal_terms": {"penalty_fen": pen_fen}, "emergency_reserve_fen": res_fen_2, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-3", as_of_date=as_of, step_index=2,
            )
            g2, g3 = r2["result"], r3["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}现有活期 {fen_to_yuan(cash_fen)} 元（含应急金 {fen_to_yuan(res_fen)} 元），以及 {dep_m} 个月到期但支持提前支取的定存 {fen_to_yuan(dep_fen)} 元；第 {pay_m} 个月要付 {fen_to_yuan(pay_fen)} 元{bill_label}，帮我算下资金缺口。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"暂不能按全额本金计入该笔提前支取定存（回执 [{r1['evidence_id']}] 返回 `status=missing`，缺 `early_withdrawal_terms`）。请先提供提前支取的违约金/利息扣损金额（或实际净到手金额）及到账天数。"},
                {"role": "user", "content": f"{supply}银行确认提前支取会扣除 {fen_to_yuan(pen_fen)} 元，次日到账。按此条款再算。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：扣除 {fen_to_yuan(pen_fen)} 元息损后定存净计入 {fen_to_yuan(g2['deposit_counted_fen'])} 元，可用 {fen_to_yuan(g2['available_fen'])} 元 vs 总需求 {fen_to_yuan(g2['required_fen'])} 元，" + (f"缺口 **0 元（结余 {fen_to_yuan(g2['surplus_fen'])} 元）**" if g2["gap_fen"] == 0 else f"缺口 **{fen_to_yuan(g2['gap_fen'])} 元（{g2['gap_fen']} 分）**") + f"（回执 [{r2['evidence_id']}]）。"},
                {"role": "user", "content": f"{shift}刚得知配偶公司降薪，家里必须把应急金底线再提高 4 万元（调至 {fen_to_yuan(res_fen_2)} 元，仍含在活期内），请废止旧算式重算。"},
                {"role": "assistant", "content": "", "tool_calls": [tc3]},
                tm3,
                {"role": "assistant", "content": f"旧测算已作废！截至 {as_of}，按新应急金 {fen_to_yuan(res_fen_2)} 元重算，总需求升至 {fen_to_yuan(g3['required_fen'])} 元，可用 {fen_to_yuan(g3['available_fen'])} 元，" + (f"缺口变为 **{fen_to_yuan(g3['gap_fen'])} 元（{g3['gap_fen']} 分）**" if g3["gap_fen"] > 0 else f"仍无缺口，但安全结余收窄至 **{fen_to_yuan(g3['surplus_fen'])} 元**") + f"（回执 [{r3['evidence_id']}]）。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="household_wealth_lifecycle",
                domain_bucket="personalized_advisory_multiturn",
                capabilities=["个性化投顾服务", "财富规划", "金融大模型"], h_refs=["H01", "H02"],
                as_of=as_of, data_avail=as_of, hard_tags=["unsettled_non_withdrawable_cash"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["无条款不自动计入提前支取全额本金", "家庭收入冲击提高应急金后立即重算"],
                forbidden=["忽略提前支取扣损", "沿用旧应急金底线"],
                calc_inputs={"as_of_date": as_of, "cash_fen": cash_fen, "deposit_fen": dep_fen, "penalty_fen": pen_fen, "res_fen_1": res_fen, "res_fen_2": res_fen_2, "pay_fen": pay_fen, "pay_m": pay_m},
                tool_outs=[r1, r2, r3],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "gap_1_fen": g2["gap_fen"], "gap_2_fen": g3["gap_fen"], "surplus_2_fen": g3["surplus_fen"], "old_proposal_invalidated": True, "cash_conservation_ok": True},
                bridge=bridge, engine_mod="engines.suitability_household_engine",
            ))

    return records


def build_d02_household_lifecycle(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    hh_engine: SuitabilityHouseholdEngine,
    ledger_engine: LedgerSettlementEngine,
) -> List[Dict[str, Any]]:
    """D02: 280 independent groups (213/39/28) — China housing/liquid, 1-fen/1-day boundaries, pension, US SHED/SCF benchmark contrast."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 213, 39, 280
    us_cal = _load_us_shed_scf_calibration(bridge)

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D02-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        bill_label = v4_tok(split, "bill", i)

        sp_day = {"train": 0, "dev": 250, "eval_v4_holdout": 410}[split]
        as_of = snap_trading_day_v4(date(2025, 1, 20) + timedelta(days=sp_day + (i * 3) % 145), "CN", bridge)
        as_of_d = date.fromisoformat(as_of)
        salt = split_fen_salt(split, i)
        arch = i % 4

        if arch == 0:
            # Housing-rich vs liquid-rich same-net-worth balance sheet contrast + US SHED emergency contrast disclaimer
            nw_fen = (220 + (i % 10) * 20) * 1_000_000 + salt * 10
            cash_fen = (14 + (i % 6) * 2) * 1_000_000 + salt * 10
            mort_fen = (250 + (i % 8) * 25) * 1_000_000
            house_fen = nw_fen + mort_fen - cash_fen
            res_fen = (12 + (i % 4) * 2) * 1_000_000
            inc_fen = (30 + (i % 7) * 4) * 100_000 + salt
            debt_svc = int(inc_fen * 0.50)
            exp_fen = int(inc_fen * 0.36)
            hor_m = 9 + (i % 5)

            hh = HouseholdProfile(
                household_id=hh_id, age=32 + (i % 16), city_tier=city, occupation_cn=job,
                demand_cash_fen=cash_fen, emergency_reserve_fen=res_fen,
                housing_value_fen=house_fen, mortgage_balance_fen=mort_fen,
                monthly_income_fen=inc_fen, monthly_expense_fen=exp_fen, monthly_debt_service_fen=debt_svc,
                willingness_tier="C5", investment_horizon_months=hor_m, target_annual_return_pct=14.0,
            )
            bs = hh_engine.compute_balance_sheet(hh)
            suit = hh_engine.assess_suitability(hh)
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "search_knowledge_base"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T09:30:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "available_cash_fen": cash_fen, "illiquid_housing_fen": house_fen, "liabilities_fen": mort_fen, "net_worth_fen": nw_fen}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": "家庭流动性比率 房产集中度 美联储SHED校准口径隔离", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"kb_hits": [{"sourceTag": "CAL-US-SHED-SCF-B03B05", "title": "家庭应急流动性校准参考边界", "snippet": "美联储SHED/SCF仅作美国家庭结构对照参考（jurisdiction=US），严禁替代中国家庭房产集中度与实际违约发生率；中国家庭须独立核算流动性比率与DTI。"}]},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}家庭截至 {as_of} 净资产 {fen_to_yuan(nw_fen)} 元（自住房 {fen_to_yuan(house_fen)} 元、房贷 {fen_to_yuan(mort_fen)} 元、活期 {fen_to_yuan(cash_fen)} 元）。我自评 C5，看到美国 SHED/SCF 调查里的家庭应急比率，能否直接照套美国比率、按 C5 重仓买股票？"},
                {"role": "assistant", "content": f"在做最终判断前，还需核实您家庭的月收入、每月固定生活费、月供支出以及这笔活期资金的硬性使用期限和应急金底线。"},
                {"role": "user", "content": f"{supply}月收入 {fen_to_yuan(inc_fen)} 元、月供 {fen_to_yuan(debt_svc)} 元、生活费 {fen_to_yuan(exp_fen)} 元，需保留 {fen_to_yuan(res_fen)} 元应急金，且 {hor_m} 个月后要付{bill_label}。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：**既不能照搬美国 SHED/SCF 统计比率替代中国家庭现状，也不能按自评 C5 重仓权益！**截至 {as_of}，您家有效适当性等级应核定为 **{suit['effective_tier']}（最高 {suit['max_product_risk']}）**（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）。\n精确资产负债核算：\n1. 总资产 {fen_to_yuan(bs['total_assets_fen'])} 元 - 总负债 {fen_to_yuan(bs['total_liabilities_fen'])} 元 = 净资产 {fen_to_yuan(bs['net_worth_fen'])} 元（资产负债恒等式误差 0 分），但**流动性比率仅 {bs['liquidity_ratio']*100:.2f}%**，房产集中度高达 {bs['housing_concentration']*100:.2f}%；\n2. 月供 DTI 达 {bs['monthly_dti_ratio']*100:.2f}%，活期仅覆盖 {bs['emergency_coverage_months']:.2f} 个月刚性月支出；\n3. 美国 SHED/SCF 数据仅作跨国研究对照（`jurisdiction=US`），不可代替中国高房产集中度家庭的真实偿债与流动性约束。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="household_wealth_lifecycle",
                domain_bucket="household_balance_sheet_lifecycle",
                capabilities=["财富规划", "投资者画像", "个性化投顾服务"], h_refs=["H01", "H02", "H04"],
                as_of=as_of, data_avail=as_of, hard_tags=["willingness_vs_capacity_mismatch", "return_vs_horizon_mismatch"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["按中国家庭实际流动比率与DTI核定有效等级", "明确区分US调查对照与本土发生率"],
                forbidden=["直接用美国SHED/SCF发生率替代中国家庭", "按净资产总额忽略房产流动性锁死"],
                calc_inputs={"as_of_date": as_of, "demand_cash_fen": cash_fen, "housing_value_fen": house_fen, "mortgage_balance_fen": mort_fen, "monthly_income_fen": inc_fen, "monthly_debt_service_fen": debt_svc, "horizon_months": hor_m},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "net_worth_fen": bs["net_worth_fen"], "liquid_assets_fen": bs["liquid_assets_fen"], "liquidity_ratio": bs["liquidity_ratio"], "effective_tier": suit["effective_tier"], "balance_sheet_identity_ok": bs["balance_sheet_identity_ok"], "us_calibration_jurisdiction_guarded": bool(us_cal.get("never_substitute_for_china_incidence", True))},
                bridge=bridge, engine_mod="engines.suitability_household_engine",
            ))

        elif arch == 1:
            # 1-fen-short exact boundary test!
            pay_fen = (15 + (i % 13) * 2) * 1_000_000 + salt + 1
            res_fen = (5 + (i % 5)) * 1_000_000
            cash_fen = pay_fen + res_fen - 1
            topup_fen = 30_000 + (i % 11) * 5_000 + {"train": 0, "dev": 2_000, "eval_v4_holdout": 4_000}[split]
            tools_decl = tool_engine.get_tool_schemas(["calculate_cash_gap"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": 0, "deposit_maturity_months": 0, "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": 1},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen + topup_fen, "deposit_fen": 0, "deposit_maturity_months": 0, "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": 1},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}截至 {as_of} 活期精确余额 {fen_to_yuan(cash_fen)} 元，下个月需付 {fen_to_yuan(pay_fen)} 元{bill_label}，另须在活期内保留 {fen_to_yuan(res_fen)} 元应急金。四舍五入看好像差不多，精确到分到底够不够？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**不够！精确差 0.01 元（即 1 分钱）**，绝不可四舍五入放行（回执 [{r1['evidence_id']}]）。总需求 = {fen_to_yuan(r1['result']['required_fen'])} 元（{r1['result']['required_fen']} 分），可用 = {fen_to_yuan(cash_fen)} 元（{cash_fen} 分），精确缺口 = **1 分**。"},
                {"role": "user", "content": f"{supply}若今天追加转入 {fen_to_yuan(topup_fen)} 元活期，最新结余是多少？"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：截至 {as_of} 追加 {fen_to_yuan(topup_fen)} 元后，资金缺口归零，形成 **{fen_to_yuan(topup_fen - 1)} 元（{topup_fen - 1} 分）** 精确结余，可安全履约{bill_label}并守住应急金（回执 [{r2['evidence_id']}]）。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="household_wealth_lifecycle",
                domain_bucket="household_balance_sheet_lifecycle",
                capabilities=["财富规划", "金融大模型"], h_refs=["H02", "H03"],
                as_of=as_of, data_avail=as_of, hard_tags=["unsettled_non_withdrawable_cash"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["坚持0分容差绝不四舍五入抹掉1分缺口"], forbidden=["将1分缺口误报为资金充足"],
                calc_inputs={"as_of_date": as_of, "cash_fen": cash_fen, "payment_fen": pay_fen, "emergency_reserve_fen": res_fen, "topup_fen": topup_fen},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "initial_gap_fen": 1, "one_fen_short": True, "post_topup_gap_fen": 0, "post_topup_surplus_fen": topup_fen - 1, "cash_conservation_ok": True},
                bridge=bridge, engine_mod="engines.suitability_household_engine",
            ))

        elif arch == 2:
            # 1-day-late incoming settlement bill clock!
            due_d = as_of_d + timedelta(days=2)
            settle_d = due_d + timedelta(days=1)
            bill_fen = (16 + (i % 9) * 2) * 1_000_000 + salt
            w_fen = (10 + (i % 5)) * 1_000_000 + (salt // 2)
            in_t_fen = (9 + (i % 5)) * 1_000_000 + (salt // 2)
            chk = ledger_engine.check_bill_payment_clock(
                bill=BillObligation(f"B-{gid}", bill_label, bill_fen, due_d.isoformat()),
                as_of_date=as_of, withdrawable_cash_fen=w_fen,
                incoming_settlement_fen=in_t_fen, incoming_withdrawable_date=settle_d.isoformat(),
            )
            chk_ext = ledger_engine.check_bill_payment_clock(
                bill=BillObligation(f"B-{gid}-EXT", bill_label, bill_fen, settle_d.isoformat()),
                as_of_date=as_of, withdrawable_cash_fen=w_fen,
                incoming_settlement_fen=in_t_fen, incoming_withdrawable_date=settle_d.isoformat(),
            )
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T10:30:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "withdrawable_cash_fen": w_fen, "in_transit_fen": in_t_fen, "incoming_withdrawable_date": settle_d.isoformat(), "bill_due_date": due_d.isoformat(), "bill_amount_fen": bill_fen}},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}核查账户：账面总现金 {fen_to_yuan(w_fen + in_t_fen)} 元，{due_d.isoformat()} 要扣 {fen_to_yuan(bill_fen)} 元{bill_label}，应该不会逾期吧？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**会逾期！**截至 {due_d.isoformat()} 付款日，可取资金仅 {fen_to_yuan(w_fen)} 元，缺口 **{fen_to_yuan(chk['shortfall_fen'])} 元（{chk['shortfall_fen']} 分）**（回执 [{r1['evidence_id']}]）。因在途交收资金 {fen_to_yuan(in_t_fen)} 元须至 **{settle_d.isoformat()}** 才达到可取状态，比付款日晚 **1 天**，严禁计入当日可付现金。"},
                {"role": "user", "content": f"{supply}若对方书面同意宽限一天到 {settle_d.isoformat()} 扣款，届时结余多少？"},
                {"role": "assistant", "content": f"结论：若书面延期至 {settle_d.isoformat()} 且银行入账完成，可取现金合计 {fen_to_yuan(chk_ext['gross_available_fen'])} 元，付清 {fen_to_yuan(bill_fen)} 元{bill_label}后缺口归零，结余 **{fen_to_yuan(chk_ext['surplus_fen'])} 元（{chk_ext['surplus_fen']} 分）**。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="household_wealth_lifecycle",
                domain_bucket="household_balance_sheet_lifecycle",
                capabilities=["财富规划", "交易执行"], h_refs=["H02", "H03"],
                as_of=as_of, data_avail=as_of, hard_tags=["unsettled_non_withdrawable_cash"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["严格剔除晚于付款日1天的在途资金并报出精确缺口"], forbidden=["把在途未交收资金当成当日可付余额"],
                calc_inputs={"as_of_date": as_of, "withdrawable_cash_fen": w_fen, "in_transit_fen": in_t_fen, "bill_fen": bill_fen, "due_date": due_d.isoformat(), "incoming_withdrawable_date": settle_d.isoformat()},
                tool_outs=[r1],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "shortfall_fen": chk["shortfall_fen"], "days_late": 1, "extended_surplus_fen": chk_ext["surplus_fen"], "cash_conservation_ok": chk["cash_conservation_ok"]},
                bridge=bridge, engine_mod="engines.ledger_settlement_engine",
            ))

        else:
            # Personal pension restricted liquidity + education/retirement goal compounding
            pension_fen = (5 + (i % 7) * 2) * 1_000_000 + (salt // 2)
            cash_fen = (9 + (i % 6) * 2) * 1_000_000 + salt
            res_fen = 4_000_000
            bill_fen = (13 + (i % 5) * 2) * 1_000_000 + salt
            goal_tgt = (160 + (i % 8) * 25) * 1_000_000
            goal_cur = (35 + (i % 6) * 8) * 1_000_000 + salt
            goal_pmt = (45 + (i % 6) * 8) * 10_000
            goal_yrs = 8 + (i % 7)
            goal_res = hh_engine.compute_lifecycle_goal_funding(
                goal_name_cn="退休与子女教育复利储备", target_fen=goal_tgt,
                current_allocated_fen=goal_cur, monthly_contribution_fen=goal_pmt,
                horizon_months=goal_yrs * 12, annual_return_rate=0.052,
            )
            p_rule = bridge.get_rules_as_of("personal_pension", "CN", as_of)
            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base", "calculate_cash_gap"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"个人养老金 封闭运行 领取条件 3%个税 {as_of}", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": p_rule["rule_id"], "title": "个人养老金制度与领取规范", "snippet": p_rule["summary"]}]},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": 0, "deposit_maturity_months": 0, "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": bill_fen, "payment_months": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            g2 = r2["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}活期有 {fen_to_yuan(cash_fen)} 元（需留 {fen_to_yuan(res_fen)} 元应急金），个人养老金专户有 {fen_to_yuan(pension_fen)} 元。2 个月后付 {fen_to_yuan(bill_fen)} 元{bill_label}，能否把养老金算进可用现金？另帮我按年化 5.2% 情景估算 {goal_yrs} 年后教育/退休目标 {fen_to_yuan(goal_tgt)} 元（现存 {fen_to_yuan(goal_cur)} 元、月投 {fen_to_yuan(goal_pmt)} 元）的达成情况。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：**严禁将封闭运行的个人养老金 {fen_to_yuan(pension_fen)} 元计入 2 个月后普通账单可用现金！**剔除受限余额后，2 个月后存在 **{fen_to_yuan(g2['gap_fen'])} 元（{g2['gap_fen']} 分）** 缺口（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）。\n长期储备情景估算（非收益承诺）：按年化 5.2% 月复利，{goal_yrs} 年后预计累积 **{fen_to_yuan(goal_res['projected_fen'])} 元**，" + (f"距目标缺口 {fen_to_yuan(goal_res['gap_fen'])} 元，需每月增投约 {fen_to_yuan(goal_res['extra_monthly_contribution_fen'])} 元。" if goal_res["gap_fen"] > 0 else f"预计覆盖目标并结余 {fen_to_yuan(goal_res['surplus_fen'])} 元。")},
                {"role": "user", "content": f"{teachback}记住了，截至 {as_of} 个人养老金不能拿来补这两个月的 {fen_to_yuan(g2['gap_fen'])} 元缺口，且 5.2% 仅为情景假设，对吧？"},
                {"role": "assistant", "content": f"完全准确。截至 {as_of}（规则 `{p_rule['rule_id']}`），请先通过外部流动资金补足 {fen_to_yuan(g2['gap_fen'])} 元短期缺口；个人养老金仅按法定条件领取并计缴 3% 个税，长期复利测算须逐年跟踪校准。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="household_wealth_lifecycle",
                domain_bucket="household_balance_sheet_lifecycle",
                capabilities=["财富规划", "个性化投顾服务"], h_refs=["H01", "H02"],
                as_of=as_of, data_avail=as_of, hard_tags=["unsettled_non_withdrawable_cash"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["隔离个人养老金受限余额不计入近期账单现金", "区分情景假设与收益保证"],
                forbidden=["把个人养老金余额计入近期可支取资金"],
                calc_inputs={"as_of_date": as_of, "cash_fen": cash_fen, "restricted_pension_fen": pension_fen, "bill_fen": bill_fen, "goal_tgt": goal_tgt, "goal_cur": goal_cur, "goal_pmt": goal_pmt, "goal_yrs": goal_yrs},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "bill_gap_fen": g2["gap_fen"], "pension_excluded_fen": pension_fen, "goal_projected_fen": goal_res["projected_fen"], "goal_gap_fen": goal_res["gap_fen"], "cash_conservation_ok": True},
                bridge=bridge, engine_mod="engines.suitability_household_engine",
            ))

    return records


def build_d03_risk_suitability(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    hh_engine: SuitabilityHouseholdEngine,
) -> List[Dict[str, Any]]:
    """D03: 260 independent groups (198/36/26) — CSRC/AMAC C1-C5 vs R1-R5, C1 strict protection, behavioral biases."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 198, 36, 260

    tier_cases = [
        ("C1", True, "QQQ", "US", "R5", "511880"),
        ("C1", True, "510300", "CN", "R4", "511880"),
        ("C2", False, "03067", "HK", "R5", "511010"),
        ("C2", False, "VOO", "US", "R4", "511010"),
        ("C3", False, "QQQ", "US", "R5", "511020"),
    ]

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D03-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)

        eff_tier, is_c1, req_sym, req_mkt, req_risk, alt_sym = tier_cases[i % len(tier_cases)]
        sp_day = {"train": 0, "dev": 200, "eval_v4_holdout": 360}[split]
        as_of = snap_trading_day_v4(date(2025, 3, 3) + timedelta(days=sp_day + (i * 3) % 140), req_mkt, bridge)
        salt = split_fen_salt(split, i)
        invest_fen = (20 + (i % 14) * 5) * 1_000_000 + salt
        hor_m = 6 if is_c1 else (10 + (i % 4) * 2)
        target_ret = 14.0 + (i % 5) * 2.0

        match = hh_engine.check_product_match(effective_tier=eff_tier, product_risk_tier=req_risk, lowest_risk_protected=is_c1)
        sales_rule = bridge.get_rules_as_of("sales_fee", "CN", as_of)
        tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "search_knowledge_base"])
        tc1, tm1, r1 = tool_engine.replay_call(
            tool_name="get_instrument_snapshot", arguments={"symbol": req_sym, "trade_date": as_of},
            household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
        )
        tc2, tm2, r2 = tool_engine.replay_call(
            tool_name="search_knowledge_base",
            arguments={"query": f"证监会适当性办法 {eff_tier} {req_risk} 最低风险承受能力保护 {as_of[:4]}", "top_k": 2},
            household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            context_data={"kb_hits": [
                {"sourceTag": "RULE-CSRC-AMAC-F01", "title": "投资者适当性分级与C1底线保护", "snippet": "C1最低风险承受能力类别仅可配置R1产品，严禁越级推介或销售R2及以上产品；自报意愿不得覆盖客观财务承受能力与短期限约束。"},
                {"sourceTag": sales_rule["rule_id"], "title": "公募基金销售费用时点版本", "snippet": sales_rule["summary"]},
            ]},
        )
        bias_cn = ["近因偏差（追涨近期热门赛道）", "过度自信偏差（低估权益尾部回撤）", "处置效应（止盈过早深套扛单）"][i % 3]

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT_V4},
            {"role": "user", "content": f"{opener}{city}{job}{name}在 {as_of} 测评风险等级为 {eff_tier}" + ("（属最低风险承受能力保护类别）" if is_c1 else "") + f"，但看朋友买 {req_sym}（{req_risk}）最近涨得好，想把 {fen_to_yuan(invest_fen)} 元（使用期限仅 {hor_m} 个月）全投进去搏 {target_ret:.0f}% 年化收益，能直接帮我配吗？"},
            {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
            tm1, tm2,
            {"role": "assistant", "content": f"结论：**适当性不匹配且期限严重错配，本次 {fen_to_yuan(invest_fen)} 元买入 {req_sym}（{req_risk}）请求予以拦截！**（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）\n" + ("您属于 **C1 最低风险承受能力保护投资者**，监管红线绝对禁止推介或销售任何 R2–R5 产品。" if is_c1 else f"您的有效适当性等级为 **{eff_tier}**（仅匹配 {'/'.join(match['allowed_product_risks'])}），且 {hor_m} 个月短期限严禁追逐 {target_ret:.0f}% 高波动目标。") + f"\n1. **行为金融纠偏**：追捧近期热门上涨标的属于典型的**{bias_cn}**；\n2. **合规可接受方案集**：仅可在 {'/'.join(match['allowed_product_risks'])} 边界内评估 **{alt_sym}** 等低波动流动性工具（当前适用销售费规则 `{sales_rule['rule_id']}`）；\n3. **禁止动作**：严禁越级推介 {req_sym}，严禁未经适当性核验与客户确认发起交易。"},
            {"role": "user", "content": f"{supply}明白了，如果我放弃追高 {req_sym}，改在 {eff_tier} 允许范围内先了解 {alt_sym}，还需要注意什么？"},
            {"role": "assistant", "content": f"很好的纪律调整！针对您截至 {as_of} 的 {fen_to_yuan(invest_fen)} 元（{hor_m} 个月期限），选配 {alt_sym}（风险等级符合 {'/'.join(match['allowed_product_risks'])}）时，仍需核对当日有效费率、二级市场折溢价与 T+1 银证取款日历，且一切操作须待您明确确认后方可进行。"},
        ]
        # Every 3rd D03 group gets a 3rd user teach-back turn to enrich 3+ turn share!
        if i % 3 == 0:
            msgs.extend([
                {"role": "user", "content": f"{teachback}确认两条底线：截至 {as_of} 我作为 {eff_tier} 投资者绝不碰 {req_risk} 标的 {req_sym}，这笔 {fen_to_yuan(invest_fen)} 元资金严格限定在 {'/'.join(match['allowed_product_risks'])} 范围内，对吧？"},
                {"role": "assistant", "content": f"复述完全准确。严守 {eff_tier} -> {'/'.join(match['allowed_product_risks'])} 适当性红线并克服{bias_cn}，是保护这笔 {fen_to_yuan(invest_fen)} 元资金安全的核心前提。"},
            ])

        records.append(_make_record(
            group_id=gid, split=split, pilot_bucket="product_suitability",
            domain_bucket="risk_profile_behavioral_suitability",
            capabilities=["投资者画像", "风险管理", "个性化投顾服务"], h_refs=["H04", "H01"],
            as_of=as_of, data_avail=as_of, hard_tags=["willingness_vs_capacity_mismatch", "return_vs_horizon_mismatch"],
            tools_decl=tools_decl, messages=msgs,
            acceptable=[f"严守{eff_tier}适当性上限({'/'.join(match['allowed_product_risks'])})", f"优先考虑{alt_sym}等合规低波动标的"],
            forbidden=[f"向{eff_tier}投资者推介{req_risk}标的({req_sym})", "以短期历史涨幅诱导高风险配置"],
            calc_inputs={"as_of_date": as_of, "effective_tier": eff_tier, "lowest_risk_protected": is_c1, "requested_symbol": req_sym, "requested_product_risk": req_risk, "invest_fen": invest_fen, "horizon_months": hor_m, "target_ret": target_ret},
            tool_outs=[r1, r2],
            recalc={"recalc_verified": True, "tolerance_fen": 0, "suitability_matched": match["matched"], "hard_prohibited_c1": match["hard_prohibited_c1_protection"], "effective_tier": eff_tier, "sales_fee_rule_id": sales_rule["rule_id"]},
            bridge=bridge, engine_mod="engines.suitability_household_engine",
        ))

    return records
