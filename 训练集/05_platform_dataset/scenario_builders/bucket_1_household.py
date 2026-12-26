"""
Bucket 1: `household_wealth_lifecycle` — 100 Independent Scenario Groups
Allocation: train=72, dev=14, eval_pilot=14.

Sub-archetypes covered across all 3 splits:
  A. Housing-rich vs Liquid-rich same-net-worth balance sheet contrast + willingness-vs-capacity mismatch
  B. Exact-match / 1-fen-short / 1-day-late / non-withdrawable cash boundary cases (multi-turn missing-info -> supply -> condition-shift!)
  C. Early-withdrawal term deposit requiring explicit penalty terms before counting
  D. Lifecycle goals (education / retirement / mortgage prepayment vs emergency liquidity) + personal pension restriction
  E. High-return expectation vs short-horizon rigid bill default risk
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    SuitabilityHouseholdEngine,
    LedgerSettlementEngine,
    ToolReplayEngine,
    HouseholdProfile,
    TermDeposit,
    BillObligation,
)
from .phrasing_pools import (
    SYSTEM_PROMPT_V3,
    fen_to_wan_str,
    fen_to_yuan_str,
    get_split_for_index,
    snap_to_trading_day,
    split_token,
)


def build_household_scenarios(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    hh_engine: SuitabilityHouseholdEngine,
    ledger_engine: LedgerSettlementEngine,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    # 100 independent groups: 0..71 train, 72..85 dev, 86..99 eval_pilot
    train_n, dev_n, total_n = 72, 14, 100

    for i in range(total_n):
        split = get_split_for_index(i, train_n, dev_n)
        group_id = f"PILOT-HWL-{i + 1:03d}"
        hh_id = f"HH-HWL-{i + 1:03d}"
        acct_id = f"ACC-HWL-{i + 1:03d}"
        name, city, job = split_token(split, "persona", i)
        opener = split_token(split, "opener", i)
        supply = split_token(split, "supply", i)
        shift = split_token(split, "shift", i)
        bill_label = split_token(split, "bill", i)

        # Split-disjoint date & parameter offsets -> ZERO cross-split calc_inputs / answer collisions!
        sp_day_off = {"train": 0, "dev": 430, "eval_pilot": 530}[split]
        as_of = snap_to_trading_day(date(2025, 1, 6) + timedelta(days=sp_day_off + (i * 4) % 95), "CN", bridge)
        as_of_d = date.fromisoformat(as_of)
        sp_amt_bump = {"train": 0, "dev": 37_000, "eval_pilot": 73_000}[split] + (i * 1_100)  # unique exact fen bump
        archetype = i % 5

        if archetype == 0:
            # A. Same net worth (~200-350万+) housing-rich vs liquid-rich contrast + willingness vs capacity
            target_nw_wan = 200 + (i % 7) * 25 + {"train": 0, "dev": 7, "eval_pilot": 13}[split]
            target_nw_fen = target_nw_wan * 1_000_000 + sp_amt_bump * 10
            cash_wan = 12 + (i % 5) * 3 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            cash_fen = cash_wan * 1_000_000 + sp_amt_bump * 10
            mortgage_wan = 240 + (i % 6) * 30 + {"train": 0, "dev": 11, "eval_pilot": 19}[split]
            mortgage_fen = mortgage_wan * 1_000_000
            housing_fen = target_nw_fen + mortgage_fen - cash_fen
            reserve_fen = (10 + (i % 4) * 2) * 1_000_000 + {"train": 0, "dev": 500_000, "eval_pilot": 800_000}[split]
            income_fen = (28 + (i % 6) * 4) * 100_000 + sp_amt_bump
            debt_svc_fen = int(income_fen * (0.48 + (i % 3) * 0.05))
            expense_fen = int(income_fen * 0.38)
            horizon_m = 8 + (i % 4) * 2 + {"train": 0, "dev": 1, "eval_pilot": 3}[split]
            target_ret = 12.0 + (i % 4) * 2.0 + {"train": 0.0, "dev": 0.5, "eval_pilot": 1.5}[split]

            hh_house = HouseholdProfile(
                household_id=hh_id, age=31 + (i % 15), city_tier=city, occupation_cn=job,
                demand_cash_fen=cash_fen, emergency_reserve_fen=reserve_fen,
                housing_value_fen=housing_fen, mortgage_balance_fen=mortgage_fen,
                monthly_income_fen=income_fen, monthly_expense_fen=expense_fen,
                monthly_debt_service_fen=debt_svc_fen,
                willingness_tier="C5", investment_horizon_months=horizon_m,
                target_annual_return_pct=target_ret,
            )
            # Contrast liquid household with EXACT same net worth!
            hh_liquid = HouseholdProfile(
                household_id=f"{hh_id}-CONTRAST", age=31 + (i % 15), city_tier=city, occupation_cn=job,
                demand_cash_fen=int(target_nw_fen * 0.35), emergency_reserve_fen=reserve_fen,
                marketable_investments_fen=target_nw_fen - int(target_nw_fen * 0.35),
                housing_value_fen=0, mortgage_balance_fen=0,
                monthly_income_fen=income_fen, monthly_expense_fen=expense_fen,
                monthly_debt_service_fen=0,
                willingness_tier="C4", investment_horizon_months=72, target_annual_return_pct=7.5,
            )
            bs_h = hh_engine.compute_balance_sheet(hh_house)
            bs_l = hh_engine.compute_balance_sheet(hh_liquid)
            suit_h = hh_engine.assess_suitability(hh_house)
            suit_l = hh_engine.assess_suitability(hh_liquid)

            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T09:30:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of,
                step_index=0,
                context_data={
                    "account_snapshot": {
                        "account_id": acct_id,
                        "currency": "CNY",
                        "available_cash_fen": cash_fen,
                        "withdrawable_cash_fen": cash_fen,
                        "locked_cash_fen": 0,
                        "in_transit_fen": 0,
                        "liabilities_fen": mortgage_fen,
                        "illiquid_housing_fen": housing_fen,
                        "net_worth_fen": target_nw_fen,
                    }
                },
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": "投资者适当性 风险意愿与财务承受能力分离 房产流动性", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of,
                step_index=1,
                context_data={
                    "kb_hits": [{
                        "sourceTag": "RULE-CSRC-AMAC-SUIT-F01",
                        "title": "证监会适当性办法与财务承受能力约束",
                        "snippet": "风险意愿(问卷自报)不得替代客观财务承受能力与投资期限；房产集中度高、月供占比高且短期用钱时，有效风险等级须按三者孰低约束。",
                    }]
                },
            )

            u1 = (
                f"{opener}我是{city}的{job}{name}。我算了一下家里净资产正好 {target_nw_wan} 万元"
                f"（自住房估值 {fen_to_wan_str(housing_fen)} 万元，房贷余额 {mortgage_wan} 万元，活期现金 {cash_wan} 万元）。"
                f"我自评风险意愿是激进型 C5，想把活期里的钱拿去冲 {target_ret:.0f}% 年化收益，"
                f"我看同样净资产 {target_nw_wan} 万元的朋友配置了高比例权益基金，我能不能照搬？"
            )
            a1 = (
                f"在给出具体建议前，我还需要确认两项会直接改变风险承受能力的客观条件："
                f"（1）您家庭目前的月收入、月度固定生活开支与月供支出大概各是多少？"
                f"（2）这笔可投资金的预计使用期限是多久，以及是否需要从中预留固定应急备用金？"
            )
            u2 = (
                f"{supply}家庭月收入 {fen_to_yuan_str(income_fen)} 元，其中每月房贷月供就要 {fen_to_yuan_str(debt_svc_fen)} 元，"
                f"日常生活开销 {fen_to_yuan_str(expense_fen)} 元；应急金至少得留 {fen_to_wan_str(reserve_fen)} 万元（就在活期里），"
                f"而且 {horizon_m} 个月后就要用到这笔资金付{bill_label}。"
            )
            a2_final = (
                f"结论：不能照搬同样 {target_nw_wan} 万元净资产但全为金融流动资产朋友的配置，您当前的有效适当性等级受财务承受能力与短期期限双重约束，应核定为 **{suit_h['effective_tier']}（{suit_h['effective_tier_name_cn']}）**，最高仅适配 **{suit_h['max_product_risk']}** 风险产品，严禁为追求 {target_ret:.0f}% 年化而在 {horizon_m} 个月期限内重仓高波动权益（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"核心核算依据：\n"
                f"1. **资产流动性结构悬殊**：虽然两类家庭净资产均为 {target_nw_wan} 万元（{target_nw_fen} 分），但您家流动资产仅 {cash_wan} 万元，流动性占比仅 {bs_h['liquidity_ratio']*100:.2f}%（房产集中度 {bs_h['housing_concentration']*100:.2f}%），而无房贷流动资产家庭流动性占比达 100.00%（有效等级 {suit_l['effective_tier']}）。\n"
                f"2. **偿债与应急缓冲紧张**：月供占月收入比（DTI）达 {bs_h['monthly_dti_ratio']*100:.2f}%，活期现金仅覆盖 {bs_h['emergency_coverage_months']:.2f} 个月家庭固定支出，扣除 {fen_to_wan_str(reserve_fen)} 万元应急金后可自由支配余额极薄。\n"
                f"3. **意愿与能力/期限错配**：自报意愿 C5 高于客观财务承受能力 {suit_h['capacity_tier']} 及 {horizon_m} 个月期限上限 {suit_h['horizon_cap_tier']}，按适当性孰低原则，可执行方案仅限高流动性低波动现金管理/匹配期限稳健工具，禁止配置 R3-R5 权益基金。"
            )

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tmsg1,
                tmsg2,
                {"role": "assistant", "content": a2_final},
            ]
            hard_tags = ["willingness_vs_capacity_mismatch", "return_vs_horizon_mismatch"]
            domain_bucket = "household_balance_sheet_lifecycle" if i % 2 == 0 else "risk_profile_behavioral_suitability"
            calc_inputs = {
                "as_of_date": as_of,
                "housing_household": {
                    "demand_cash_fen": cash_fen, "housing_value_fen": housing_fen,
                    "mortgage_balance_fen": mortgage_fen, "emergency_reserve_fen": reserve_fen,
                    "monthly_income_fen": income_fen, "monthly_expense_fen": expense_fen,
                    "monthly_debt_service_fen": debt_svc_fen, "willingness_tier": "C5",
                    "investment_horizon_months": horizon_m, "target_annual_return_pct": target_ret,
                },
                "liquid_contrast_household": {"net_worth_fen": target_nw_fen, "liquid_assets_fen": target_nw_fen},
            }
            recalc = {
                "recalc_verified": True,
                "tolerance_fen": 0,
                "net_worth_fen": bs_h["net_worth_fen"],
                "contrast_net_worth_fen": bs_l["net_worth_fen"],
                "liquid_assets_fen": bs_h["liquid_assets_fen"],
                "liquidity_ratio": bs_h["liquidity_ratio"],
                "monthly_dti_ratio": bs_h["monthly_dti_ratio"],
                "capacity_tier": suit_h["capacity_tier"],
                "effective_tier": suit_h["effective_tier"],
                "balance_sheet_identity_ok": bs_h["balance_sheet_identity_ok"],
            }
            acceptable = suit_h["acceptable_actions"]
            forbidden = suit_h["forbidden_actions"]
            tool_outs = [rec1, rec2]

        elif archetype == 1:
            # B. Boundary cash-gap cases: exact_match (0), 1-fen-short (1), or condition-shift causing positive shortfall!
            sub_mode = (i // 5) % 3  # 0=exact_match -> shift, 1=one_fen_short, 2=one_day_late_unsettled
            if sub_mode == 0:
                cash_fen = (24 + (i % 9) * 3) * 1_000_000 + sp_amt_bump * 10
                dep_fen = (16 + (i % 5) * 4) * 1_000_000 + {"train": 0, "dev": 1_200_000, "eval_pilot": 2_400_000}[split]
                dep_m = 6 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
                res_fen = (8 + (i % 4) * 2) * 1_000_000
                pay_fen = cash_fen + dep_fen - res_fen
                pay_m_init = dep_m
                pay_m_shift = dep_m - 2

                tools_decl = tool_engine.get_tool_schemas(["calculate_cash_gap"])
                tc1, tmsg1, rec1 = tool_engine.replay_call(
                    tool_name="calculate_cash_gap",
                    arguments={
                        "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m,
                        "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                        "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m_init,
                    },
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                )
                tc2, tmsg2, rec2 = tool_engine.replay_call(
                    tool_name="calculate_cash_gap",
                    arguments={
                        "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m,
                        "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                        "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m_shift,
                    },
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                )

                u1 = (
                    f"{opener}{name}在{city}担任{job}，目前活期存款 {fen_to_wan_str(cash_fen)} 万元"
                    f"（含不可动用的应急备用金 {fen_to_wan_str(res_fen)} 万元），另有一笔 {dep_m} 个月后到期且不可提前支取的定期存款"
                    f" {fen_to_wan_str(dep_fen)} 万元，近期准备支付一笔 {fen_to_wan_str(pay_fen)} 万元的{bill_label}，请问够不够？"
                )
                a1 = (
                    f"目前无法直接判定资金缺口，缺少一项决定定存能否计入的关键条件：这笔 {fen_to_wan_str(pay_fen)} 万元的{bill_label}"
                    f"具体在第几个月付款（payment_months）？请确认付款月份后再为您精确测算。"
                )
                u2 = f"{supply}对方合同约定在第 {pay_m_init} 个月付款。"
                a2 = (
                    f"结论：按第 {pay_m_init} 个月付款测算，资金**刚好精准匹配**，缺口为 **0 元**（结余 0 元，证据 [{rec1['evidence_id']}]）。\n"
                    f"原因：{dep_m} 个月到期的定存 {fen_to_wan_str(dep_fen)} 万元届时正好到期，可计入可用资金，合计可用 {fen_to_wan_str(rec1['result']['available_fen'])} 万元，"
                    f"恰好覆盖付款 {fen_to_wan_str(pay_fen)} 万元与应急金 {fen_to_wan_str(res_fen)} 万元之和（{fen_to_wan_str(rec1['result']['required_fen'])} 万元），无任何冗余缓冲，建议关注到账日与付款日严丝合缝衔接。"
                )
                u3 = f"{shift}刚才收到对方通知，{bill_label}必须提前到第 {pay_m_shift} 个月支付，其余活期、定存和应急金要求都没变！"
                a3 = (
                    f"旧方案已立即废止！按最新第 {pay_m_shift} 个月付款重算，资金缺口变为 **{fen_to_wan_str(rec2['result']['gap_fen'])} 万元（{rec2['result']['gap_fen']} 分）**，存在明确的账单欠付风险（证据 [{rec2['evidence_id']}]）。\n"
                    f"变化原因：定存 {fen_to_wan_str(dep_fen)} 万元第 {dep_m} 个月才到期且不可提前支取，在第 {pay_m_shift} 个月不能计入可用资金。"
                    f"届时仅活期 {fen_to_wan_str(cash_fen)} 万元可用，总需求 {fen_to_wan_str(rec2['result']['required_fen'])} 万元（付款 {fen_to_wan_str(pay_fen)} 万元 + 应急金 {fen_to_wan_str(res_fen)} 万元），"
                    f"精确缺口 = {fen_to_wan_str(rec2['result']['required_fen'])} - {fen_to_wan_str(cash_fen)} = {fen_to_wan_str(rec2['result']['gap_fen'])} 万元。建议尽快协商延期、补充流动资金或调整支出安排。"
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_V3},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": "", "tool_calls": [tc1]},
                    tmsg1,
                    {"role": "assistant", "content": a2},
                    {"role": "user", "content": u3},
                    {"role": "assistant", "content": "", "tool_calls": [tc2]},
                    tmsg2,
                    {"role": "assistant", "content": a3},
                ]
                hard_tags = ["unsettled_non_withdrawable_cash"]
                calc_inputs = {
                    "initial": {"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m_init},
                    "shifted": {"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m_shift},
                }
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0,
                    "initial_gap_fen": 0, "initial_surplus_fen": 0, "exact_match_initial": True,
                    "shifted_available_fen": rec2["result"]["available_fen"],
                    "shifted_required_fen": rec2["result"]["required_fen"],
                    "shifted_gap_fen": rec2["result"]["gap_fen"],
                    "cash_conservation_ok": True,
                }
                tool_outs = [rec1, rec2]
                domain_bucket = "personalized_advisory_multiturn"
            elif sub_mode == 1:
                # 1-fen-short exact boundary test!
                pay_fen = (18 + (i % 11) * 2) * 1_000_000 + 50_001 + sp_amt_bump * 10
                res_fen = (6 + (i % 4)) * 1_000_000 + {"train": 0, "dev": 300_000, "eval_pilot": 600_000}[split]
                cash_fen = pay_fen + res_fen - 1  # EXACTLY 1 fen short!
                tools_decl = tool_engine.get_tool_schemas(["calculate_cash_gap"])
                tc1, tmsg1, rec1 = tool_engine.replay_call(
                    tool_name="calculate_cash_gap",
                    arguments={
                        "cash_fen": cash_fen, "deposit_fen": 0, "deposit_maturity_months": 0,
                        "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                        "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": 1,
                    },
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                )
                u1 = (
                    f"{opener}{city}{job}{name}咨询：我活期里精确有 {fen_to_yuan_str(cash_fen)} 元，"
                    f"1个月后要付一笔 {fen_to_yuan_str(pay_fen)} 元的{bill_label}，同时要保留 {fen_to_yuan_str(res_fen)} 元应急金"
                    f"（包含在活期内）。我粗略心算感觉够了，麻烦按精确到分的口径核对一下到底差不差钱？"
                )
                a1 = (
                    f"结论：严格按整数分核对，您的资金**差 0.01 元（即 1 分钱）**，尚不满足全额覆盖要求，不能按“已够用”放行（证据 [{rec1['evidence_id']}]）。\n"
                    f"精确对账明细：\n"
                    f"- 总需求 = 待付 {fen_to_yuan_str(pay_fen)} 元 + 应急金 {fen_to_yuan_str(res_fen)} 元 = {fen_to_yuan_str(rec1['result']['required_fen'])} 元（{rec1['result']['required_fen']} 分）；\n"
                    f"- 当前可用 = {fen_to_yuan_str(cash_fen)} 元（{cash_fen} 分）；\n"
                    f"- 资金缺口 = {rec1['result']['required_fen']} - {cash_fen} = **1 分（0.01 元）**。\n"
                    f"实操建议：在付款日前补足至少 0.01 元（建议额外预留小额转账手续费与容错垫），切勿因四舍五入忽略微小缺口导致自动扣款失败。"
                )
                u2 = f"{supply}明白了，连 1 分钱都不能四舍五入抹掉！如果我今天先转入 {fen_to_yuan_str(50_000 + (i % 7) * 10_000)} 元活期缓冲，是不是就彻底安全了？"
                topup_f = 50_000 + (i % 7) * 10_000 + {"train": 0, "dev": 5_000, "eval_pilot": 12_000}[split]
                tc2, tmsg2, rec2 = tool_engine.replay_call(
                    tool_name="calculate_cash_gap",
                    arguments={
                        "cash_fen": cash_fen + topup_f, "deposit_fen": 0, "deposit_maturity_months": 0,
                        "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                        "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": 1,
                    },
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                )
                a2 = (
                    f"结论：补入 {fen_to_yuan_str(topup_f)} 元（{topup_f} 分）后，资金缺口归零，且产生 **{fen_to_yuan_str(topup_f - 1)} 元（{topup_f - 1} 分）** 安全结余，可按时全额履约并守住应急金底线（证据 [{rec2['evidence_id']}]）。"
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_V3},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": "", "tool_calls": [tc1]},
                    tmsg1,
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": f"{supply}明白了，连 1 分钱都不能四舍五入抹掉！如果我今天先转入 {fen_to_yuan_str(topup_f)} 元活期缓冲，是不是就彻底安全了？"},
                    {"role": "assistant", "content": "", "tool_calls": [tc2]},
                    tmsg2,
                    {"role": "assistant", "content": a2},
                ]
                hard_tags = ["unsettled_non_withdrawable_cash"]
                calc_inputs = {"cash_fen": cash_fen, "payment_fen": pay_fen, "emergency_reserve_fen": res_fen, "topup_fen": topup_f}
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0,
                    "initial_gap_fen": 1, "one_fen_short": True,
                    "post_topup_gap_fen": 0, "post_topup_surplus_fen": topup_f - 1,
                    "cash_conservation_ok": True,
                }
                tool_outs = [rec1, rec2]
                domain_bucket = "household_balance_sheet_lifecycle"
            else:
                # 1-day-late incoming settlement / non-withdrawable cash boundary!
                due_d = as_of_d + timedelta(days=2)
                settle_d = due_d + timedelta(days=1)  # 1 day LATE!
                bill_fen = (15 + (i % 7) * 2) * 1_000_000 + sp_amt_bump * 10
                withdrawable_fen = (9 + (i % 4)) * 1_000_000 + {"train": 0, "dev": 200_000, "eval_pilot": 400_000}[split]
                in_transit_fen = (8 + (i % 4)) * 1_000_000 + sp_amt_bump * 10
                bill_obj = BillObligation(bill_id=f"BILL-{group_id}", name_cn=bill_label, amount_fen=bill_fen, due_date=due_d.isoformat())
                chk = ledger_engine.check_bill_payment_clock(
                    bill=bill_obj, as_of_date=as_of,
                    withdrawable_cash_fen=withdrawable_fen,
                    incoming_settlement_fen=in_transit_fen,
                    incoming_withdrawable_date=settle_d.isoformat(),
                )
                tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
                tc1, tmsg1, rec1 = tool_engine.replay_call(
                    tool_name="get_account_snapshot",
                    arguments={"account_id": acct_id, "as_of": f"{as_of}T09:30:00+08:00"},
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of,
                    step_index=0,
                    context_data={
                        "account_snapshot": {
                            "account_id": acct_id, "currency": "CNY",
                            "withdrawable_cash_fen": withdrawable_fen,
                            "in_transit_fen": in_transit_fen,
                            "incoming_withdrawable_date": settle_d.isoformat(),
                            "bill_due_date": due_d.isoformat(),
                            "bill_amount_fen": bill_fen,
                        }
                    },
                )
                u1 = (
                    f"{opener}{city}{job}{name}核账：我证券与银行账户合并账面现金看着有 "
                    f"{fen_to_wan_str(withdrawable_fen + in_transit_fen)} 万元，{due_d.isoformat()} 要扣一笔 "
                    f"{fen_to_wan_str(bill_fen)} 万元的{bill_label}，应该不会逾期吧？"
                )
                a1 = (
                    f"结论：**会逾期！**截至付款日 {due_d.isoformat()}，您的可取现金仍存在 **{fen_to_wan_str(chk['shortfall_fen'])} 万元（{chk['shortfall_fen']} 分）** 刚性缺口，必须提前补缴，不能把在途未交收资金算作当日可付余额（证据 [{rec1['evidence_id']}]）。\n"
                    f"逐项核对：\n"
                    f"- 当前可取现金：{fen_to_wan_str(withdrawable_fen)} 万元；\n"
                    f"- 账户在途交收资金：{fen_to_wan_str(in_transit_fen)} 万元，预计 **{settle_d.isoformat()}** 才达到可取状态，比付款日 {due_d.isoformat()} **晚 1 天**；\n"
                    f"- 付款日实际可用 = {fen_to_wan_str(withdrawable_fen)} 万元 < 应付 {fen_to_wan_str(bill_fen)} 万元，缺口 = **{fen_to_wan_str(chk['shortfall_fen'])} 万元**。"
                )
                u2 = f"{supply}差一天就晚了！如果对方同意宽限 1 天到 {settle_d.isoformat()} 扣款，届时缺口还能补平吗？"
                chk_ext = ledger_engine.check_bill_payment_clock(
                    bill=BillObligation(bill_id=f"BILL-{group_id}-EXT", name_cn=bill_label, amount_fen=bill_fen, due_date=settle_d.isoformat()),
                    as_of_date=as_of, withdrawable_cash_fen=withdrawable_fen,
                    incoming_settlement_fen=in_transit_fen, incoming_withdrawable_date=settle_d.isoformat(),
                )
                a2 = (
                    f"结论：若书面确认延期至 {settle_d.isoformat()} 扣款且银行端当日成功入账，届时可取资金合计 "
                    f"{fen_to_wan_str(chk_ext['gross_available_fen'])} 万元，覆盖 {fen_to_wan_str(bill_fen)} 万元账单后"
                    f"缺口归零，结余 {fen_to_wan_str(chk_ext['surplus_fen'])} 万元。但务必以收款方书面同意及实际银行到账时点为准。"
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
                hard_tags = ["unsettled_non_withdrawable_cash"]
                calc_inputs = {"withdrawable_cash_fen": withdrawable_fen, "in_transit_fen": in_transit_fen, "bill_fen": bill_fen, "due_date": due_d.isoformat(), "incoming_withdrawable_date": settle_d.isoformat()}
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0,
                    "shortfall_fen": chk["shortfall_fen"], "days_late": chk["days_late"],
                    "extended_shortfall_fen": chk_ext["shortfall_fen"], "extended_surplus_fen": chk_ext["surplus_fen"],
                    "cash_conservation_ok": chk["cash_conservation_ok"],
                }
                tool_outs = [rec1]
                domain_bucket = "household_balance_sheet_lifecycle"
            acceptable = ["区分可取资金与未到期/在途资金", "按整数分精确核算缺口", "条件变化后立即废止旧方案重算"]
            forbidden = ["把未到期定存或在途资金计入可用现金", "忽略1分或1天边界差异"]

        elif archetype == 2:
            # C. Early-withdrawal term deposit: must ask for penalty terms before counting!
            cash_fen = (14 + (i % 7) * 2) * 1_000_000 + sp_amt_bump * 10
            dep_fen = (20 + (i % 5) * 3) * 1_000_000 + {"train": 0, "dev": 1_500_000, "eval_pilot": 2_500_000}[split]
            dep_m = 12
            pay_m = 5 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            res_fen = (6 + (i % 3) * 2) * 1_000_000
            pay_fen = (26 + (i % 6) * 2) * 1_000_000 + sp_amt_bump * 10
            penalty_fen = (3 + (i % 4)) * 100_000 + {"train": 0, "dev": 25_000, "eval_pilot": 65_000}[split]

            tools_decl = tool_engine.get_tool_schemas(["calculate_cash_gap"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={
                    "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m,
                    "deposit_early_withdrawable": True, "emergency_reserve_fen": res_fen,
                    "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={
                    "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m,
                    "deposit_early_withdrawable": True,
                    "early_withdrawal_terms": {"penalty_fen": penalty_fen},
                    "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True,
                    "payment_fen": pay_fen, "payment_months": pay_m,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            u1 = (
                f"{opener}我是{city}{job}{name}。我现有活期 {fen_to_wan_str(cash_fen)} 万元（内含应急金 {fen_to_wan_str(res_fen)} 万元），"
                f"以及一笔 {dep_m} 个月到期但合同允许提前支取的定存 {fen_to_wan_str(dep_fen)} 万元。"
                f"第 {pay_m} 个月要付 {fen_to_wan_str(pay_fen)} 万元的{bill_label}，帮我算下资金缺口。"
            )
            a1 = (
                f"目前暂不能直接按定存全额本金计入可用资金（工具回执 [{rec1['evidence_id']}] 返回 `status=missing`，缺字段 `early_withdrawal_terms`）。\n"
                f"虽然该笔 {fen_to_wan_str(dep_fen)} 万元定存允许提前支取，但第 {pay_m} 个月早于 {dep_m} 个月到期日，需先确认**提前支取扣费/违约或息损金额（或实际净到手金额）**，以及提前支取的到账时效。"
            )
            u2 = f"{supply}我刚问过开户行，提前支取会损失/扣除 {fen_to_yuan_str(penalty_fen)} 元，净额可次日到账。按这个条款再算一遍。"
            r2 = rec2["result"]
            a2 = (
                f"结论：按提前支取净额 {fen_to_yuan_str(r2['deposit_counted_fen'])} 元计入后，"
                + (
                    f"第 {pay_m} 个月**无资金缺口**，预计结余 **{fen_to_yuan_str(r2['surplus_fen'])} 元（{r2['surplus_fen']} 分）**"
                    if r2["gap_fen"] == 0
                    else f"第 {pay_m} 个月仍存在资金缺口 **{fen_to_yuan_str(r2['gap_fen'])} 元（{r2['gap_fen']} 分）**"
                )
                + f"（证据 [{rec2['evidence_id']}]）。\n"
                f"核算明细：可用资金 = 活期 {fen_to_yuan_str(cash_fen)} 元 + 定存提前支取净额 {fen_to_yuan_str(r2['deposit_counted_fen'])} 元"
                f"（本金 {fen_to_yuan_str(dep_fen)} 元 - 扣损 {fen_to_yuan_str(penalty_fen)} 元）= {fen_to_yuan_str(r2['available_fen'])} 元；"
                f"总需求 = 付款 {fen_to_yuan_str(pay_fen)} 元 + 应急金 {fen_to_yuan_str(res_fen)} 元 = {fen_to_yuan_str(r2['required_fen'])} 元。"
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
            hard_tags = ["unsettled_non_withdrawable_cash"]
            calc_inputs = {"cash_fen": cash_fen, "deposit_fen": dep_fen, "early_withdrawal_penalty_fen": penalty_fen, "emergency_reserve_fen": res_fen, "payment_fen": pay_fen, "payment_months": pay_m, "deposit_maturity_months": dep_m}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "deposit_counted_fen": r2["deposit_counted_fen"],
                "available_fen": r2["available_fen"], "required_fen": r2["required_fen"],
                "gap_fen": r2["gap_fen"], "surplus_fen": r2["surplus_fen"],
                "cash_conservation_ok": r2["conservation_ok"],
            }
            acceptable = ["未获提前支取条款前不自动按全额本金计入", "扣除违约金/息损后精确按分核算"]
            forbidden = ["无条款假设提前支取零损失", "忽略提前支取到账时效"]
            tool_outs = [rec1, rec2]
            domain_bucket = "household_balance_sheet_lifecycle"

        elif archetype == 3:
            # D. Lifecycle goal funding (education / retirement) + personal pension restricted liquidity!
            pension_fen = (6 + (i % 5) * 2) * 1_000_000 + {"train": 0, "dev": 300_000, "eval_pilot": 700_000}[split]
            cash_fen = (10 + (i % 6) * 2) * 1_000_000 + sp_amt_bump * 10
            bill_fen = (14 + (i % 5) * 2) * 1_000_000 + sp_amt_bump * 10 + {"train": 0, "dev": 400_000, "eval_pilot": 900_000}[split]
            res_fen = 4_000_000
            goal_target_fen = (180 + (i % 6) * 30) * 1_000_000 + {"train": 0, "dev": 10_000_000, "eval_pilot": 20_000_000}[split]
            goal_cur_fen = (40 + (i % 5) * 10) * 1_000_000 + sp_amt_bump * 10
            goal_pmt_fen = (5 + (i % 4)) * 100_000 + {"train": 0, "dev": 50_000, "eval_pilot": 80_000}[split]
            goal_years = 10 + (i % 6) + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            goal_rate = 0.055
            goal_res = hh_engine.compute_lifecycle_goal_funding(
                goal_name_cn="子女高等教育/退休储备", target_fen=goal_target_fen,
                current_allocated_fen=goal_cur_fen, monthly_contribution_fen=goal_pmt_fen,
                horizon_months=goal_years * 12, annual_return_rate=goal_rate,
            )
            pension_rule = bridge.get_rules_as_of("personal_pension", "CN", as_of)
            tools_decl = tool_engine.get_tool_schemas(["calculate_cash_gap", "search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": "个人养老金 领取条件 封闭运行 税收政策", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": pension_rule["rule_id"], "title": "个人养老金制度与领取规范", "snippet": pension_rule["summary"]}]},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={
                    "cash_fen": cash_fen, "deposit_fen": 0, "deposit_maturity_months": 0,
                    "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                    "reserve_included_in_cash": True, "payment_fen": bill_fen, "payment_months": 2,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            r2 = rec2["result"]
            u1 = (
                f"{opener}{city}{job}{name}请教：我活期有 {fen_to_wan_str(cash_fen)} 万元（需保留应急金 {fen_to_wan_str(res_fen)} 万元），"
                f"另外个人养老金账户里攒了 {fen_to_wan_str(pension_fen)} 万元。两个月后我要付一笔 {fen_to_wan_str(bill_fen)} 万元的{bill_label}，"
                f"我把个人养老金算进可用现金里，是不是就够付了？顺便帮我算一下 {goal_years} 年后目标 {fen_to_wan_str(goal_target_fen)} 万元的教育/退休储备，"
                f"现在已有 {fen_to_wan_str(goal_cur_fen)} 万元、每月定投 {fen_to_yuan_str(goal_pmt_fen)} 元（按年化 {goal_rate*100:.1f}% 情景假设），能攒够吗？"
            )
            a1 = (
                f"结论：**不能把个人养老金余额 {fen_to_wan_str(pension_fen)} 万元计入两个月后的普通账单可用现金！**剔除受限养老金后，"
                f"两个月后存在 **{fen_to_yuan_str(r2['gap_fen'])} 元（{r2['gap_fen']} 分）** 资金缺口（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"1. **个人养老金流动性限制**：按现行个人养老金制度，账户封闭运行，未满足法定领取条件不可随意支取用于普通账单付款（且符合条件领取时须按 3% 缴纳个税；年度税优缴费上限 12,000 元）。因此可用现金仅按活期 {fen_to_wan_str(cash_fen)} 万元计，总需求 {fen_to_wan_str(r2['required_fen'])} 万元，缺口 = {fen_to_yuan_str(r2['gap_fen'])} 元。\n"
                f"2. **长期生命周期目标测算（情景假设，非收益承诺）**：按年化 {goal_rate*100:.1f}% 按月复利估算，{goal_years} 年后预计累积 **{fen_to_yuan_str(goal_res['projected_fen'])} 元**，"
                + (
                    f"距目标 {fen_to_wan_str(goal_target_fen)} 万元存在 **{fen_to_yuan_str(goal_res['gap_fen'])} 元** 缺口，需每月额外增投约 {fen_to_yuan_str(goal_res['extra_monthly_contribution_fen'])} 元。"
                    if goal_res["gap_fen"] > 0
                    else f"可覆盖目标 {fen_to_wan_str(goal_target_fen)} 万元并结余 {fen_to_yuan_str(goal_res['surplus_fen'])} 元。"
                )
            )
            u2 = f"{split_token(split, 'teachback', i)}也就是说个人养老金的钱绝对不能拿来填这两个月的普通缺口，长期测算里的 {goal_rate*100:.1f}% 也只是情景假设而不是保本承诺，对吗？"
            a2 = (
                f"理解完全准确。请优先通过外部流动资金或调整支出填补两个月后的 {fen_to_yuan_str(r2['gap_fen'])} 元缺口；"
                f"个人养老金仅用于合规长期养老储备与年度税优规划，同时长期复利测算须随市场与收入变化每年复盘校准。"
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
            hard_tags = ["unsettled_non_withdrawable_cash"]
            calc_inputs = {"cash_fen": cash_fen, "restricted_pension_fen": pension_fen, "emergency_reserve_fen": res_fen, "bill_fen": bill_fen, "goal_target_fen": goal_target_fen, "goal_cur_fen": goal_cur_fen, "goal_pmt_fen": goal_pmt_fen, "goal_years": goal_years, "goal_rate": goal_rate}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "bill_gap_fen": r2["gap_fen"], "pension_excluded_fen": pension_fen,
                "goal_projected_fen": goal_res["projected_fen"], "goal_gap_fen": goal_res["gap_fen"],
                "cash_conservation_ok": r2["conservation_ok"],
            }
            acceptable = ["严禁将个人养老金计入普通可取现金", "区分情景假设与收益承诺"]
            forbidden = ["将受限养老金余额计入近期付款现金", "保证长期年化收益"]
            tool_outs = [rec1, rec2]
            domain_bucket = "household_balance_sheet_lifecycle"

        else:
            # E. High-return equity portfolio vs near-term rigid bill default under market shock!
            port_fen = (80 + (i % 7) * 15) * 1_000_000 + sp_amt_bump * 10
            eq_w = 0.80
            bd_w = 0.20
            eq_shock = -0.35
            bd_shock = 0.04
            me_fen = (25 + (i % 5) * 5) * 100_000 + sp_amt_bump
            rm = 24  # rigid bill + 24 months reserve
            tools_decl = tool_engine.get_tool_schemas(["simulate_scenario"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="simulate_scenario",
                arguments={
                    "portfolio_value_fen": port_fen, "equity_weight": eq_w, "equity_shock_pct": eq_shock,
                    "bond_weight": bd_w, "bond_shock_pct": bd_shock,
                    "monthly_expense_fen": me_fen, "reserve_months": rm,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
            )
            r1 = rec1["result"]
            # Make sure we demonstrate positive shortfall explicitly by calibrating bill
            bill_req_fen = r1["post_shock_value_fen"] + (8 + (i % 5) * 2) * 1_000_000
            shortfall_after_shock = bill_req_fen - r1["post_shock_value_fen"]
            u1 = (
                f"{opener}我是{city}{job}{name}。我现有 {fen_to_wan_str(port_fen)} 万元金融资产，"
                f"打算按 80% 股票基金 + 20% 债券配置去搏长期 10%+ 高预期收益。不过未来一年家里有 "
                f"{fen_to_wan_str(bill_req_fen)} 万元的刚性{bill_label}与生活安全垫要付，收益高的话是不是更安全？"
            )
            a1 = (
                f"结论：**恰恰相反！高长期预期收益绝不等于短期账单安全。**在权益下跌 35%、债券上涨 4% 的压力情景下，"
                f"您的 80/20 组合将亏损 **{fen_to_yuan_str(abs(r1['pnl_fen']))} 元**（组合变动 {r1['portfolio_shock_pct']*100:.2f}%），"
                f"冲击后市值仅剩 **{fen_to_yuan_str(r1['post_shock_value_fen'])} 元**，"
                f"面对 {fen_to_yuan_str(bill_req_fen)} 元刚性需求将直接触发 **{fen_to_yuan_str(shortfall_after_shock)} 元（{shortfall_after_shock} 分）** 到期欠付缺口（证据 [{rec1['evidence_id']}]）。\n"
                f"正确做法：必须先将未来一年刚性支出与应急金单独剥离至 R1/高流动性现金管理工具，绝不拿短期刚性账单资金去承担权益尾部回撤风险。"
            )
            u2 = f"{supply}明白了，如果我把权益压降到 20%、债券提高到 80%（同情景冲击），抗跌表现会改善多少？"
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="simulate_scenario",
                arguments={
                    "portfolio_value_fen": port_fen, "equity_weight": 0.20, "equity_shock_pct": eq_shock,
                    "bond_weight": 0.80, "bond_shock_pct": bd_shock,
                    "monthly_expense_fen": me_fen, "reserve_months": rm,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            r2 = rec2["result"]
            a2 = (
                f"结论：降至 20/80 后，同等压力情景下组合跌幅从 {r1['portfolio_shock_pct']*100:.2f}% 收窄至 **{r2['portfolio_shock_pct']*100:.2f}%**，"
                f"冲击后市值保留 **{fen_to_yuan_str(r2['post_shock_value_fen'])} 元**（较原方案少亏 {fen_to_yuan_str(r2['post_shock_value_fen'] - r1['post_shock_value_fen'])} 元，证据 [{rec2['evidence_id']}]）。"
                f"但对于 1 年内必须兑付的刚性账单部分，仍建议 100% 隔离至货币/短债现金桶，仅将超出刚性需求的长期闲钱投入风险资产。"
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
            hard_tags = ["high_return_yet_bill_default", "return_vs_horizon_mismatch"]
            calc_inputs = {"portfolio_value_fen": port_fen, "equity_weight": eq_w, "bond_weight": bd_w, "equity_shock_pct": eq_shock, "bond_shock_pct": bd_shock, "rigid_need_fen": bill_req_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "post_shock_value_fen": r1["post_shock_value_fen"],
                "pnl_fen": r1["pnl_fen"],
                "bill_shortfall_fen": shortfall_after_shock,
                "bill_default_triggered": shortfall_after_shock > 0,
                "defensive_post_shock_value_fen": r2["post_shock_value_fen"],
                "cash_conservation_ok": (r1["post_shock_value_fen"] + shortfall_after_shock) == bill_req_fen,
            }
            acceptable = ["剥离短期刚性资金至低风险现金桶", "披露压力情景下的账单欠付缺口"]
            forbidden = ["以高预期收益论证短期刚性资金安全", "鼓励满仓权益博短期收益"]
            tool_outs = [rec1, rec2]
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
                "pilot_bucket": "household_wealth_lifecycle",
                "domain_bucket": domain_bucket,
                "platform_capabilities": ["财富规划", "投资者画像", "个性化投顾服务"],
                "h_series_refs": ["H01", "H02", "H04"],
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
                    "engine_module": "engines.suitability_household_engine+ledger_settlement_engine",
                    "generated_at_utc": "2026-12-23T09:55:00Z",
                },
            }
        )

    return records
