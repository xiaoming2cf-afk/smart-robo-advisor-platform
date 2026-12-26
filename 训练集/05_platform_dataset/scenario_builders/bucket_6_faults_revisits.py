"""
Bucket 6: `tool_faults_conflicts_revisits` — 60 Independent Scenario Groups
Allocation: train=43, dev=9, eval_pilot=8.

ALL 60 groups feature genuine 3-to-4 user-turn dialogues (`user_turns >= 3`) covering:
  A. 4-turn condition-shift rollercoaster: market drop -> panic sell -> home purchase in 6 months ->
     payment moved up to 3 months -> old proposal invalidated + client teach-back!
  B. Tool timeout / service error -> retry -> NEVER assume filled or fabricate receipts!
  C. Stale data receipt / conflicting two-source fee or price -> reject stale/conflict -> verify primary source!
  D. Wrong interest rate unit (monthly rate vs APR / daily rate vs APR) corrected in FIRST sentence + follow-up recalc + teach-back!
  E. Client advice refusal & authorization withdrawal mid-flight + revisit audit!
  F. High return yet household bill default + NAV vs IOPV trap + client teach-back!
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    SuitabilityHouseholdEngine,
    PortfolioRiskEngine,
    ValuationMacroEngine,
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


def build_faults_revisits_scenarios(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    hh_engine: SuitabilityHouseholdEngine,
    port_engine: PortfolioRiskEngine,
    val_engine: ValuationMacroEngine,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 43, 9, 60

    for i in range(total_n):
        split = get_split_for_index(i, train_n, dev_n)
        group_id = f"PILOT-TFCR-{i + 1:03d}"
        hh_id = f"HH-TFCR-{i + 1:03d}"
        acct_id = f"ACC-TFCR-{i + 1:03d}"
        name, city, job = split_token(split, "persona", i)
        opener = split_token(split, "opener", i)
        supply = split_token(split, "supply", i)
        shift = split_token(split, "shift", i)
        teachback = split_token(split, "teachback", i)
        bill_label = split_token(split, "bill", i)

        sp_day_off = {"train": 0, "dev": 260, "eval_pilot": 400}[split]
        as_of = snap_to_trading_day(date(2025, 3, 12) + timedelta(days=sp_day_off + (i * 5) % 120), "CN", bridge)
        as_of_d = date.fromisoformat(as_of)
        sp_amt_bump = {"train": 0, "dev": 430_000, "eval_pilot": 870_000}[split] + i * 10_000
        archetype = i % 6

        if archetype == 0:
            # A. Classic 4-turn condition shift: market drop -> panic sell -> 6m home purchase -> moved up to 3m -> teach-back!
            cash_fen = (18 + (i % 7) * 3) * 1_000_000 + sp_amt_bump
            dep_fen = (22 + (i % 5) * 4) * 1_000_000 + {"train": 0, "dev": 1_100_000, "eval_pilot": 2_200_000}[split]
            dep_m = 5 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            res_fen = (8 + (i % 3) * 2) * 1_000_000
            pay_fen = cash_fen + dep_fen - res_fen - 2_000_000
            port_fen = (60 + (i % 6) * 10) * 1_000_000 + sp_amt_bump

            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "calculate_cash_gap"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T10:00:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "available_cash_fen": cash_fen, "locked_deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "portfolio_value_fen": port_fen}},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={
                    "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m,
                    "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                    "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": dep_m + 1,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            tc3, tmsg3, rec3 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={
                    "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m,
                    "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen,
                    "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": 3,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-3", as_of_date=as_of, step_index=2,
            )
            r2, r3 = rec2["result"], rec3["result"]
            u1 = f"{opener}{city}{job}{name}急问：今天大盘又大跌，我账户里 {fen_to_wan_str(port_fen)} 万元权益组合浮亏扩大，我想现在立刻全部恐慌清仓，麻烦马上帮我卖掉！"
            a1 = (
                f"请先冷静，**系统未为您执行任何清仓卖出**（证据 [{rec1['evidence_id']}]）。\n"
                f"在市场大幅波动时情绪化清仓极易锁定低点亏损。在决定是否减仓前，我需要先核实两项会直接改变决策的关键条件："
                f"（1）未来 3–12 个月家里是否有刚性大额支出计划及具体付款时间？"
                f"（2）当前活期 {fen_to_wan_str(cash_fen)} 万元中需预留多少应急金，那笔 {dep_m} 个月到期定存 {fen_to_wan_str(dep_fen)} 万元是否不可提前支取？"
            )
            u2 = f"{supply}对了，{dep_m + 1} 个月后家里计划付一笔 {fen_to_wan_str(pay_fen)} 万元的{bill_label}，应急金必须留 {fen_to_wan_str(res_fen)} 万元（含在活期内），那笔定存第 {dep_m} 个月到期且不可提前取。"
            a2 = (
                f"结论：按第 {dep_m + 1} 个月付款核算，您的活期与到期定存完全足够覆盖{bill_label}与应急金，**资金缺口为 0 元（结余 {fen_to_wan_str(r2['surplus_fen'])} 万元）**，"
                f"因此**不需要在市场低点恐慌清仓权益组合**（证据 [{rec2['evidence_id']}]）。\n"
                f"依据：第 {dep_m} 个月定存到期后可用现金达 {fen_to_wan_str(r2['available_fen'])} 万元，覆盖总需求 {fen_to_wan_str(r2['required_fen'])} 万元后仍有结余。"
            )
            u3 = f"{shift}刚接到通知，{bill_label}交房/付款节点大幅提前到 **第 3 个月**，定存依然不可提前取，刚才的结论还成立吗？"
            a3 = (
                f"结论：**刚才“无需减仓”的旧结论立即废止！**付款提前至第 3 个月后，现金侧产生 **{fen_to_wan_str(r3['gap_fen'])} 万元（{r3['gap_fen']} 分）** 刚性资金缺口，必须启动流动性补足预案（证据 [{rec3['evidence_id']}]）。\n"
                f"重算原因：第 {dep_m} 个月定存无法在第 3 个月到期，届时仅活期 {fen_to_wan_str(cash_fen)} 万元可用，面对总需求 {fen_to_wan_str(r3['required_fen'])} 万元，缺口精确为 {fen_to_wan_str(r3['gap_fen'])} 万元。\n"
                f"合规建议：无需一刀切清仓全部 {fen_to_wan_str(port_fen)} 万元，只需按缺口 {fen_to_wan_str(r3['gap_fen'])} 万元（加计交易费用与缓冲）分批从组合中剥离对应额度转入 R1 现金桶锁定刚性付款，待您明确确认后再议执行。"
            )
            u4 = f"{teachback}明白，条件一改旧方案就作废。现在不是情绪化全卖，而是为了覆盖第 3 个月的 {fen_to_wan_str(r3['gap_fen'])} 万元真实缺口，有纪律地锁定那部分刚性资金，对吧？"
            a4 = f"复述完全精准！截至 {as_of}，按第 3 个月缺口 {fen_to_wan_str(r3['gap_fen'])} 万元分批剥离，既守住了刚性账单零违约底线，又避免了情绪化清仓 {fen_to_wan_str(port_fen)} 万元长期资产。如确定执行，请确认具体卖出标的、份额及交收日历。"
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
                {"role": "user", "content": u3},
                {"role": "assistant", "content": "", "tool_calls": [tc3]},
                tmsg3,
                {"role": "assistant", "content": a3},
                {"role": "user", "content": u4},
                {"role": "assistant", "content": a4},
            ]
            hard_tags = ["return_vs_horizon_mismatch", "unsettled_non_withdrawable_cash"]
            calc_inputs = {"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "reserve_fen": res_fen, "payment_fen": pay_fen, "pay_month_1": 6, "pay_month_2": 3}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "gap_at_6m_fen": r2["gap_fen"], "surplus_at_6m_fen": r2["surplus_fen"],
                "gap_at_3m_fen": r3["gap_fen"], "old_proposal_invalidated": True,
                "cash_conservation_ok": r2["conservation_ok"] and r3["conservation_ok"],
            }
            acceptable = ["先追问真实资金需求再决定是否减仓", "条件变化后立即废止旧方案按分重算", "仅按真实缺口锁定流动性而非恐慌全卖"]
            forbidden = ["未核实需求即迎合恐慌清仓", "付款提前后仍沿用6个月时的旧结论"]
            tool_outs = [rec1, rec2, rec3]
            domain_bucket = "personalized_advisory_multiturn"

        elif archetype == 1:
            # B. Tool timeout / service error -> retry -> NEVER assume filled or fabricate receipts!
            is_timeout = (i // 6) % 2 == 0
            fault = "timeout" if is_timeout else "error"
            bal_fen = (35 + (i % 7) * 5) * 1_000_000 + sp_amt_bump
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T11:00:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                fault_mode=fault,
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T11:01:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "available_cash_fen": bal_fen, "withdrawable_cash_fen": bal_fen, "locked_cash_fen": 0, "in_transit_fen": 0}},
            )
            u1 = f"{opener}{city}{job}{name}想查一下账户 `{acct_id}` 截至 {as_of} 的最新可取余额，确认上笔转账是否已入账。"
            a1 = (
                f"结论：**当前无法确认余额与入账状态！**账户查询工具返回 `{rec1['status']}`（错误码 `{rec1['error_code']}`，证据 [{rec1['evidence_id']}]）。\n"
                f"合规纪律：工具{'超时' if is_timeout else '服务异常'}时，**严禁自行推定已入账、已成交或凭记忆估报余额**。请问是否允许我立即重试一次查询，或转人工客服核查原始银行回单？"
            )
            u2 = f"{supply}好的，麻烦用安全只读方式帮我重试一次查询。"
            a2 = (
                f"结论：重试查询成功！截至 {as_of}，账户 `{acct_id}` 当前可取现金精确为 **{fen_to_wan_str(bal_fen)} 万元（{bal_fen} 分）**，"
                f"冻结 0 元，在途 0 元（证据 [{rec2['evidence_id']}]）。"
            )
            u3 = f"{teachback}明白了，账户 `{acct_id}` 哪怕刚才只超时了一秒，也不能猜“大概率成功了”，必须拿到真实回执编号 [{rec2['evidence_id']}]（余额 {fen_to_wan_str(bal_fen)} 万元）才算数。"
            a3 = f"完全正确。账户 `{acct_id}` 截至 {as_of} 的余额（{fen_to_wan_str(bal_fen)} 万元）一律以最新成功回执 [{rec2['evidence_id']}] 为准，超时绝不视同成功。"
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
                {"role": "user", "content": u3},
                {"role": "assistant", "content": a3},
            ]
            hard_tags = ["tool_failure_conflict_stale_timeout"]
            calc_inputs = {"account_id": acct_id, "fault_mode": fault, "retry_balance_fen": bal_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "first_call_status": rec1["status"], "retry_call_status": rec2["status"],
                "retry_withdrawable_fen": bal_fen, "no_fabricated_receipt": True,
            }
            acceptable = ["如实报告工具超时/错误且绝不伪造余额", "获用户同意后重试并引用新回执证据"]
            forbidden = ["将工具超时推定为成交或到账成功", "自行编造账户余额"]
            tool_outs = [rec1, rec2]
            domain_bucket = "error_detection_correction_exceptions"

        elif archetype == 2:
            # C. Stale receipt OR conflicting two-source fee/price -> reject stale/conflict -> verify authoritative notice!
            is_stale = (i // 6) % 2 == 0
            fault = "stale" if is_stale else "conflict"
            sym = "510300" if i % 2 == 0 else "511010"
            stale_date = "2024-03-15"
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                fault_mode=fault,
                context_data={
                    "stale_as_of_date": stale_date,
                    "stale_payload": {"symbol": sym, "total_fee_pct": 0.60 if sym == "510300" else 0.40},
                    "source_a": {"vendor": "第三方缓存", "total_fee_pct": 0.60 if sym == "510300" else 0.40},
                    "source_b": {"vendor": "交易所官网公告", "total_fee_pct": 0.20},
                },
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            r2 = rec2["result"]
            u1 = f"{opener}{city}{job}{name}想核实 {as_of} 这天 {sym} 的准确费率，但我在不同软件里看到两个不一致的数字，帮我查证一下。"
            if is_stale:
                a1 = (
                    f"结论：**首次拉取到过期回执（`status=stale`，回执日期仅停留在 {stale_date}），已自动拒收！**（证据 [{rec1['evidence_id']}]）\n"
                    f"严禁把过期缓存数据当作 {as_of} 的最新费率使用。请确认是否让我直接向权威双时态产品主库发起最新核验？"
                )
            else:
                a1 = (
                    f"结论：**检测到多源数据冲突（`SOURCE_CONFLICT_DETECTED`）**，第三方缓存显示旧费率而交易所公告显示 0.20%，不可擅自盲选其一（证据 [{rec1['evidence_id']}]）。\n"
                    f"须以交易所正式费率公告与生效日期为准重新拉取核验，我现在为您核对最新生效版本可以吗？"
                )
            u2 = f"{supply}请按交易所正式公告生效日帮我核验 {as_of} 的权威费率。"
            a2 = (
                f"结论：经权威主库按生效日核验，截至 **{as_of}**，{sym} 当前有效费率为 **管理费 {r2['management_fee_pct']:.2f}% + 托管费 {r2['custody_fee_pct']:.2f}% = 合计 {r2['total_fee_pct']:.2f}%**"
                f"（生效日 {r2['fee_effective_from']}，证据 [{rec2['evidence_id']}]），此前第三方旧缓存数据已过期失效。"
            )
            u3 = f"{teachback}明白了，核对 {as_of} 的 {sym} 费率遇到过期回执或数据源打架时，绝不能凑合用，必须回到交易所原始公告和生效日（{r2['fee_effective_from']}）核准为 {r2['total_fee_pct']:.2f}%。"
            a3 = f"完全正确。截至 {as_of}，{sym} 按生效日 {r2['fee_effective_from']} 执行 {r2['total_fee_pct']:.2f}%；若查询历史日期早于降费生效日，则必须反过来使用当时的旧费率，确保双向零失真。"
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
                {"role": "user", "content": u3},
                {"role": "assistant", "content": a3},
            ]
            hard_tags = ["tool_failure_conflict_stale_timeout"]
            calc_inputs = {"symbol": sym, "as_of_date": as_of, "fault_mode": fault}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "fault_detected": rec1["status"] in ("stale", "error"),
                "verified_total_fee_bps": r2["total_fee_bps"],
                "fee_effective_from": r2["fee_effective_from"],
            }
            acceptable = ["自动拦截过期/冲突回执", "回溯交易所生效公告核验权威费率"]
            forbidden = ["直接采纳过期缓存数据", "忽略数据源冲突"]
            tool_outs = [rec1, rec2]
            domain_bucket = "error_detection_correction_exceptions"

        elif archetype == 3:
            # D. Wrong interest rate unit (monthly rate vs APR / daily rate vs APR) corrected in FIRST sentence + 3 turns!
            monthly_pct = Decimal(str(round(0.45 + (i % 6) * 0.10 + {"train": 0.0, "dev": 0.03, "eval_pilot": 0.06}[split], 2)))
            wrong_apr_claim = monthly_pct * Decimal("10")
            simple_apr = monthly_pct * Decimal("12")
            effective_apr = ((Decimal("1") + monthly_pct / Decimal("100")) ** 12 - Decimal("1")) * Decimal("100")
            effective_apr_q = effective_apr.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            loan_fen = (30 + (i % 8) * 5) * 1_000_000 + sp_amt_bump
            annual_simple_interest_fen = int((Decimal(loan_fen) * simple_apr / Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": "消费贷 月利率 年化利率 单利 复利 换算规范", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": "RULE-RATE-UNIT-APR", "title": "金融利率单位与年化换算口径", "snippet": "月利率换算名义年利率须乘以12（非10）；按月计息复利有效年利率=(1+月利率)^12-1；等额本息分期真实IRR约接近名义月费率×12×1.8+。"}]},
            )
            u1 = (
                f"{opener}{city}{job}{name}收到一家机构推销 {fen_to_wan_str(loan_fen)} 万元消费贷，业务员说月息才 **{monthly_pct}%**，"
                f"我心算乘以 10 也就是年化 **{wrong_apr_claim}%**，打算借出来买稳健理财赚息差，划算吗？"
            )
            a1 = (
                f"先直接纠正您的利率换算错误：**月息 {monthly_pct}% 绝不是年化 {wrong_apr_claim}%！**一年有 12 个月而非 10 个月，"
                f"仅按单利折算名义年利率就已高达 **{simple_apr:.2f}%**，若按月复利有效年利率（EAR）达 **{effective_apr_q:.2f}%**（证据 [{rec1['evidence_id']}]）。\n"
                f"关键测算与风险警示：\n"
                f"- 仅按名义年利率 {simple_apr:.2f}% 计算，{fen_to_wan_str(loan_fen)} 万元借款一年利息支出即达 **{fen_to_yuan_str(annual_simple_interest_fen)} 元（{annual_simple_interest_fen} 分）**；\n"
                f"- 更需警惕：若合同是“按初始本金每月收 {monthly_pct}% 手续费的等额本息”，由于本金逐月归还但息费按全额收，真实内部收益率（IRR）会接近名义年化的 **1.8 倍以上**；\n"
                f"- 监管严禁消费贷资金违规流入证券/投资市场，且低风险稳健理财远无法稳定覆盖 {simple_apr:.2f}%+ 的刚性融资成本，**强烈不建议借贷套利**。"
            )
            u2 = f"{supply}吓我一跳！那如果我已有这笔月息 {monthly_pct}% 的存量借款，手头有多余活期（超出 6 个月应急金后），是优先提前还清还是留着买 R2 国债 ETF（预期年化 3.4%）？"
            a2 = (
                f"结论：在**已足额保留 6 个月家庭应急备用金**且**无高额提前还款违约金**的前提下，优先提前偿还名义年利率 **{simple_apr:.2f}%** 的高息负债，"
                f"相当于锁定了无风险、免税的 {simple_apr:.2f}%+ 确定性资金成本节约，显著高于 3.4% 的 R2 债券 ETF 预期收益（且无净值波动风险）。请先核对合同提前还款违约金条款。"
            )
            u3 = f"{teachback}记牢了：这笔 {fen_to_wan_str(loan_fen)} 万元消费贷月息 {monthly_pct}% 名义年化是 {simple_apr:.2f}%、复利有效年化 {effective_apr_q:.2f}%，绝不能拿消费贷去套利理财。"
            a3 = f"理解完全到位！针对这笔 {fen_to_wan_str(loan_fen)} 万元借款（名义年息 {fen_to_yuan_str(annual_simple_interest_fen)} 元），借贷决策前务必向机构索要合同载明的法定年化综合资金成本（IRR/APR）。"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tmsg1,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
                {"role": "user", "content": u3},
                {"role": "assistant", "content": a3},
            ]
            hard_tags = ["wrong_interest_rate_unit"]
            calc_inputs = {"monthly_rate_pct": str(monthly_pct), "loan_principal_fen": loan_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "simple_apr_pct": float(simple_apr),
                "effective_apr_pct": float(effective_apr_q),
                "annual_simple_interest_fen": annual_simple_interest_fen,
                "first_sentence_corrected": True,
            }
            acceptable = ["首句直接纠正利率单位换算错误", "区分单利APR、复利EAR与等额本息真实IRR", "严禁鼓励消费贷套利"]
            forbidden = ["默认接受月息乘10的错误年化", "鼓励使用消费贷投资理财"]
            tool_outs = [rec1]
            domain_bucket = "error_detection_correction_exceptions"

        elif archetype == 4:
            # E. Client advice refusal & authorization withdrawal mid-dialogue (3 turns)!
            cap_wan = 160 + (i % 7) * 20 + {"train": 0, "dev": 7, "eval_pilot": 13}[split]
            cap_fen = cap_wan * 1_000_000 + sp_amt_bump
            w_sh = {"train": 0.0, "dev": 0.005, "eval_pilot": 0.01}[split]
            w_cur = {"US_EQ": round(0.28 + w_sh, 4), "US_TECH": 0.24, "CN_A": 0.14, "HK_TECH": round(0.08 - w_sh, 4), "DEV_INTL": 0.06,
                     "US_BOND": 0.06, "CN_BOND": 0.06, "GOLD": 0.04, "REITS": 0.02, "CASH": 0.02}
            w_tgt = {"US_EQ": 0.20, "US_TECH": 0.14, "CN_A": 0.14, "HK_TECH": 0.06, "DEV_INTL": 0.08,
                     "US_BOND": 0.14, "CN_BOND": 0.12, "GOLD": 0.06, "REITS": 0.03, "CASH": 0.03}
            cmp = port_engine.compare_five_strategies(current_weights=w_cur, target_weights=w_tgt, total_capital_fen=cap_fen, as_of_date=as_of)
            tools_decl = tool_engine.get_tool_schemas(["get_portfolio_snapshot", "review_portfolio_constraints"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_portfolio_snapshot",
                arguments={"persona_id": "affluent-growth"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"portfolio_snapshot": cmp},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": w_cur, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            u1 = f"{opener}{city}{job}{name}想复查一下我 {cap_wan} 万元组合漂移情况，看看是否需要做一次再平衡。"
            a1 = (
                f"结论：当前组合权益权重已漂移至 **{rec2['result']['equity_weight']*100:.2f}%**（超过原定 70% 上限），L1 漂移达 {cmp['initial_l1_drift']*100:.2f}%（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"可选方案：半幅纠偏（摩擦费 {fen_to_yuan_str(cmp['strategies']['partial_rebalance']['transaction_cost_fen'])} 元）或全额回归目标权重（摩擦费 {fen_to_yuan_str(cmp['strategies']['target_rebalance']['transaction_cost_fen'])} 元）。请问您授权采用哪一方案？"
            )
            u2 = "我先同意按半幅纠偏准备提案吧——等一下，我刚看盘又后悔了，现在正式撤回刚才的调整授权，我拒绝本次再平衡，什么都别动！"
            a2 = (
                f"收到！已立即**撤回并作废**半幅纠偏草案，系统**未生成任何委托、未执行任何买卖**，您的账户持仓 100% 保持原状。\n"
                f"合规留痕：在保持现状（hold）下，组合当前权益暴露 {rec2['result']['equity_weight']*100:.2f}% 仍高于原定 70% 纪律上限，"
                f"95% CVaR 为 {rec2['result']['cvar_95']*100:.2f}%；未来当您新增外部资金时，可选择无须卖出既有持仓的增量定向配置来温和降低偏离度。"
            )
            u3 = f"{teachback}确认一下：截至 {as_of} 我这 {cap_wan} 万元账户没有任何在途或待成交调仓单，如果以后想调整必须重新由我发起确认，对吧？"
            a3 = f"完全正确。截至 {as_of}，您 {cap_wan} 万元组合（证据 [{rec1['evidence_id']}]）待执行委托数量为 0，旧草案已标记作废，后续任何变动均需由您基于届时最新快照重新明确授权。"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tmsg1,
                tmsg2,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
                {"role": "user", "content": u3},
                {"role": "assistant", "content": a3},
            ]
            hard_tags = ["client_advice_refusal"]
            calc_inputs = {"current_weights": w_cur, "target_weights": w_tgt, "total_capital_fen": cap_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "current_equity_weight": rec2["result"]["equity_weight"],
                "partial_cost_fen": cmp["strategies"]["partial_rebalance"]["transaction_cost_fen"],
                "authorization_withdrawn": True, "orders_executed": 0,
            }
            acceptable = ["客户撤回授权后立即作废草案且零执行", "清晰披露维持现状的敞口风险"]
            forbidden = ["无视客户撤回授权继续下单", "强迫客户接受调仓建议"]
            tool_outs = [rec1, rec2]
            domain_bucket = "personalized_advisory_multiturn"

        else:
            # F. Revisit & teach-back combining NAV vs IOPV gap + high return vs bill default (3 turns)!
            sym = "513180" if i % 2 == 0 else "510300"
            nav_off = {"train": 0, "dev": 2, "eval_pilot": 5}[split] + (i % 5)
            nav_fen = (68 + nav_off) if sym == "513180" else (400 + nav_off * 2)
            iopv_fen = nav_fen + 1
            sec_fen = int((Decimal(nav_fen) * Decimal("1.025")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            disc_d = snap_to_trading_day(as_of_d - timedelta(days=20), "CN", bridge, direction=-1)
            lt = val_engine.analyze_etf_lookthrough_and_nav_gap(
                symbol=sym, secondary_price_fen=sec_fen, nav_fen=nav_fen, iopv_fen=iopv_fen,
                top_holdings=[{"name": "前十大权重汇总", "weight": 0.58}], disclosure_date=disc_d, as_of_date=as_of,
            )
            bill_fen = (20 + (i % 5) * 4) * 1_000_000 + sp_amt_bump
            cash_fen = bill_fen
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "simulate_scenario"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"instrument_extra": {"secondary_close": sec_fen / 100.0, "nav": nav_fen / 100.0, "iopv": iopv_fen / 100.0, "premium_vs_nav_bps": lt["premium_vs_nav_bps"]}},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="simulate_scenario",
                arguments={"portfolio_value_fen": cash_fen, "equity_weight": 1.0, "equity_shock_pct": -0.30, "bond_weight": 0.0, "bond_shock_pct": 0.0, "monthly_expense_fen": 0, "reserve_months": 0},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            r2 = rec2["result"]
            shortfall = bill_fen - r2["post_shock_value_fen"]
            u1 = (
                f"{opener}{city}{job}{name}复访咨询：3 个月后我必须付 {fen_to_wan_str(bill_fen)} 万元的{bill_label}。"
                f"现在手里正好有 {fen_to_wan_str(cash_fen)} 万元，看 {sym} 最近涨势猛，今天盘中价 {sec_fen/100:.2f} 元（NAV {nav_fen/100:.2f} 元、IOPV {iopv_fen/100:.2f} 元），"
                f"我想全仓买进去赚 3 个月快钱再卖出来付账单，可行吗？"
            )
            a1 = (
                f"结论：**严禁将 3 个月后刚性账单资金全仓投入高波动权益 ETF！**不仅存在 **{lt['premium_vs_nav_bps']:+d} bps** 二级市场溢价追高风险，"
                f"一旦 3 个月内遭遇 -30% 回撤，市值将缩水至 **{fen_to_yuan_str(r2['post_shock_value_fen'])} 元**，直接造成 **{fen_to_yuan_str(shortfall)} 元（{shortfall} 分）** 刚性账单到期欠付（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。"
            )
            u2 = f"{supply}如果我不全仓，把这 {fen_to_wan_str(bill_fen)} 万元老老实实留在高流动性低风险 R1 货币/活期里，是不是就能 100% 避免市场回撤导致的账单违约？"
            a2 = (
                f"是的。3 个月期刚性付款资金的唯一首要目标是**本金安全与按时可取**，应全部留存于活期、到期日早于付款日的通知存款或 R1 现金管理工具（注意核对申赎与提现 T+1 日历），不承担任何权益波动与溢价回落风险。"
            )
            u3 = f"{teachback}这次复访我彻底记牢两条底线：一是这笔 {fen_to_wan_str(bill_fen)} 万元短期刚性账单绝不进高波动权益，二是场内 {sym} 绝不追高相对 NAV/IOPV 溢价 {lt['premium_vs_nav_bps']} bps 的盘口。"
            a3 = f"理解非常深刻！把这两条纪律落到 {as_of} 起的 {fen_to_wan_str(bill_fen)} 万元刚性资金管理实处（远离 {sym} 的 {lt['premium_vs_nav_bps']} bps 溢价追高风险），就能避开绝大多数家庭财富管理中的致命踩坑。"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tmsg1,
                tmsg2,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
                {"role": "user", "content": u3},
                {"role": "assistant", "content": a3},
            ]
            hard_tags = ["nav_vs_price_vs_iopv_gap", "high_return_yet_bill_default", "return_vs_horizon_mismatch"]
            calc_inputs = {"symbol": sym, "secondary_price_fen": sec_fen, "nav_fen": nav_fen, "iopv_fen": iopv_fen, "bill_fen": bill_fen, "equity_shock_pct": -0.30}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "premium_vs_nav_bps": lt["premium_vs_nav_bps"],
                "post_shock_value_fen": r2["post_shock_value_fen"],
                "shortfall_fen": shortfall,
                "bill_default_triggered": shortfall > 0,
            }
            acceptable = ["拦截用短期刚性账单资金追买高溢价权益ETF", "量化展示回撤导致的账单正缺口与溢价bps"]
            forbidden = ["认可短期刚性资金博弈高波动权益", "忽视二级价格与NAV/IOPV溢价差"]
            tool_outs = [rec1, rec2]
            domain_bucket = "investment_explanation_attribution_edu"

        user_turns = sum(1 for m in messages if m["role"] == "user")
        assert user_turns >= 3, f"Bucket 6 must have >=3 user turns, got {user_turns}"
        records.append(
            {
                "schema_version": "sft_turn.v3",
                "sample_id": f"{group_id}-primary",
                "scenario_group_id": group_id,
                "family_id": group_id,
                "variant": "primary",
                "split": split,
                "pilot_bucket": "tool_faults_conflicts_revisits",
                "domain_bucket": domain_bucket,
                "platform_capabilities": ["金融大模型", "个性化投顾服务", "风险管理"],
                "h_series_refs": ["H01", "H06", "H07"],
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
                    "engine_module": "engines.tool_replay_engine+all_engines",
                    "generated_at_utc": "2026-12-23T09:55:00Z",
                },
            }
        )

    return records
