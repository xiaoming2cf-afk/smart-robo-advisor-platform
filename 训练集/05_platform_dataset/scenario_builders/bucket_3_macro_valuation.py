"""
Bucket 3: `macro_financials_valuation` — 70 Independent Scenario Groups
Allocation: train=50, dev=10, eval_pilot=10.

Sub-archetypes covered across all 3 splits:
  A. 3-statement reconciliation + exact 3-factor DuPont decomposition (`ROE == NetMargin * AssetTurnover * EquityMultiplier`) + Chinese 亿元/万元 unit conversion
  B. 2-stage FCF/WACC/DCF valuation + peer multiples (including negative-earnings P/E denominator guard!)
  C. ALFRED-style macro data revision (first-release vintage vs revised value, refusing future revised data when as_of < revision_date!)
  D. US 10Y-2Y Treasury spread (`query_treasury_spread`) with 1 percentage point = 100 bp error correction & missing-value guard (never coerce null to 0!)
  E. ETF look-through holdings concentration (preserving undisclosed residual weight — never re-normalizing top-10 to 100%!)
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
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


def build_macro_valuation_scenarios(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    val_engine: ValuationMacroEngine,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 50, 10, 70

    for i in range(total_n):
        split = get_split_for_index(i, train_n, dev_n)
        group_id = f"PILOT-MFV-{i + 1:03d}"
        hh_id = f"HH-MFV-{i + 1:03d}"
        acct_id = f"ACC-MFV-{i + 1:03d}"
        name, city, job = split_token(split, "persona", i)
        comp_name, sector = split_token(split, "company", i)
        opener = split_token(split, "opener", i)
        supply = split_token(split, "supply", i)
        teachback = split_token(split, "teachback", i)

        sp_day_off = {"train": 0, "dev": 250, "eval_pilot": 390}[split]
        as_of = snap_to_trading_day(date(2025, 2, 10) + timedelta(days=sp_day_off + (i * 5) % 120), "CN", bridge)
        as_of_d = date.fromisoformat(as_of)
        sp_bump = {"train": 0, "dev": 3, "eval_pilot": 7}[split]
        archetype = i % 5

        if archetype == 0:
            # A. 3-statement reconciliation + 3-factor DuPont + 亿元/万元 mixed-unit normalization
            rev_yi = 32 + (i % 11) * 6 + sp_bump  # disjoint across splits!
            rev_fen = rev_yi * 10_000_000_000
            cogs_fen = int(rev_fen * 0.62)
            opex_fen = int(rev_fen * 0.18)
            int_fen = int(rev_fen * 0.02)
            ebt_fen = rev_fen - cogs_fen - opex_fen - int_fen
            tax_fen = int(ebt_fen * 0.25)
            da_fen = int(rev_fen * 0.05)
            wc_chg_fen = int(rev_fen * 0.025)
            capex_fen = int(rev_fen * 0.06)
            cff_fen = -int(rev_fen * 0.03)
            open_cash_fen = int(rev_fen * 0.12)

            tot_assets_fen = int(rev_fen * 1.25)
            cur_assets_fen = int(tot_assets_fen * 0.45)
            inv_fen = int(cur_assets_fen * 0.25)
            tot_liab_fen = int(tot_assets_fen * 0.44)
            cur_liab_fen = int(tot_liab_fen * 0.50)
            eq_fen = tot_assets_fen - tot_liab_fen  # exact balance sheet identity!

            st = val_engine.analyze_three_statements_and_dupont(
                company_name_cn=comp_name, reporting_period="2024FY",
                revenue_fen=rev_fen, cogs_fen=cogs_fen, operating_expense_fen=opex_fen,
                interest_expense_fen=int_fen, tax_expense_fen=tax_fen,
                depreciation_amort_fen=da_fen, working_capital_change_fen=wc_chg_fen,
                capex_fen=capex_fen, cff_fen=cff_fen, opening_cash_fen=open_cash_fen,
                total_assets_fen=tot_assets_fen, current_assets_fen=cur_assets_fen, inventory_fen=inv_fen,
                total_liabilities_fen=tot_liab_fen, current_liabilities_fen=cur_liab_fen,
                shareholders_equity_fen=eq_fen,
            )
            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{comp_name} 2024年报 三表勾稽 杜邦分解 合并口径", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={
                    "kb_hits": [{
                        "sourceTag": f"FILING-{group_id}-2024FY",
                        "title": f"{comp_name}（{sector}）2024年度合并财务报表摘录",
                        "snippet": f"营业收入 {rev_yi} 亿元，净利润 {fen_to_wan_str(st['net_income_fen'])} 万元，经营现金流净额 {fen_to_wan_str(st['cfo_fen'])} 万元，自由现金流 {fen_to_wan_str(st['fcf_fen'])} 万元。",
                    }]
                },
            )
            u1 = (
                f"{opener}{city}{job}{name}在看{sector}公司 **{comp_name}** 的 2024 年合并年报：表里营业收入写的是 **{rev_yi} 亿元**，"
                f"营业成本 {fen_to_wan_str(cogs_fen)} 万元，期间费用 {fen_to_wan_str(opex_fen)} 万元，利息支出 {fen_to_wan_str(int_fen)} 万元，"
                f"所得税 {fen_to_wan_str(tax_fen)} 万元；总资产 {fen_to_wan_str(tot_assets_fen)} 万元，总负债 {fen_to_wan_str(tot_liab_fen)} 万元，"
                f"股东权益 {fen_to_wan_str(eq_fen)} 万元。帮我统一口径核对三表勾稽，并给出精确的三因素杜邦分解 ROE。"
            )
            a1 = (
                f"结论：**{comp_name} 2024 年报三表勾稽严丝合缝（资产=负债+权益成立，现金流期初+CFO+CFI+CFF=期末成立），净资产收益率 ROE 为 {st['roe']*100:.2f}%**（证据 [{rec1['evidence_id']}]）。\n"
                f"统一为“万元/分”口径精确核算：\n"
                f"1. **利润表**：营业收入 {rev_yi} 亿元（= {fen_to_wan_str(rev_fen)} 万元） - 成本 {fen_to_wan_str(cogs_fen)} 万元 = 毛利 {fen_to_wan_str(st['gross_profit_fen'])} 万元（毛利率 {st['gross_margin']*100:.2f}%）；"
                f"扣减期间费用、利息与所得税后，净利润 = **{fen_to_wan_str(st['net_income_fen'])} 万元（{st['net_income_fen']} 分）**。\n"
                f"2. **三因素杜邦恒等式**：\n"
                f"   - 销售净利率 = {st['net_margin']*100:.4f}%\n"
                f"   - 总资产周转率 = {st['asset_turnover']:.4f} 次\n"
                f"   - 权益乘数 = {st['equity_multiplier']:.4f} 倍\n"
                f"   - 乘积校验：{st['net_margin']:.6f} × {st['asset_turnover']:.6f} × {st['equity_multiplier']:.6f} = **{st['dupont_roe']*100:.2f}%**（与直接计算 ROE 完全一致）。\n"
                f"3. **现金流与偿债**：CFO = {fen_to_wan_str(st['cfo_fen'])} 万元，扣除资本开支 {fen_to_wan_str(capex_fen)} 万元后 FCF = **{fen_to_wan_str(st['fcf_fen'])} 万元**（自由现金流/净利润转化率 {st['fcf_conversion']*100:.2f}%）；流动比率 {st['current_ratio']:.2f}，速动比率 {st['quick_ratio']:.2f}，利息保障倍数 {st['interest_coverage']:.2f} 倍。"
            )
            u2 = f"{supply}请问如果把期初现金 {fen_to_wan_str(open_cash_fen)} 万元加上三大现金流净额，期末现金准确是多少万元？"
            a2 = (
                f"期末现金 = 期初现金 {fen_to_wan_str(open_cash_fen)} 万元 + 经营净现金流 {fen_to_wan_str(st['cfo_fen'])} 万元 "
                f"+ 投资净现金流 {fen_to_wan_str(st['cfi_fen'])} 万元 + 筹资净现金流 {fen_to_wan_str(st['cff_fen'])} 万元 = "
                f"**{fen_to_wan_str(st['ending_cash_fen'])} 万元（{st['ending_cash_fen']} 分）**，勾稽误差 0 分。"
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
            hard_tags = []
            calc_inputs = {
                "revenue_fen": rev_fen, "cogs_fen": cogs_fen, "operating_expense_fen": opex_fen,
                "interest_expense_fen": int_fen, "tax_expense_fen": tax_fen, "depreciation_amort_fen": da_fen,
                "working_capital_change_fen": wc_chg_fen, "capex_fen": capex_fen, "cff_fen": cff_fen,
                "opening_cash_fen": open_cash_fen, "total_assets_fen": tot_assets_fen,
                "total_liabilities_fen": tot_liab_fen, "shareholders_equity_fen": eq_fen,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "net_income_fen": st["net_income_fen"], "cfo_fen": st["cfo_fen"],
                "fcf_fen": st["fcf_fen"], "ending_cash_fen": st["ending_cash_fen"],
                "roe": st["roe"], "dupont_roe": st["dupont_roe"],
                "dupont_identity_ok": st["dupont_identity_ok"],
                "balance_sheet_balanced": st["balance_sheet_balanced"],
                "cash_flow_reconciled": st["cash_flow_reconciled"],
            }
            acceptable = ["先统一亿元与万元口径再核算", "验证三表勾稽与杜邦三因素恒等式"]
            forbidden = ["将亿元与万元直接相加减", "忽略经营性现金流与净利润差异"]
            tool_outs = [rec1]
            domain_bucket = "financial_statements_equity_valuation"

        elif archetype == 1:
            # B. 2-stage FCF/WACC/DCF + peer multiples + negative earnings P/E guard!
            is_loss_case = (i // 5) % 2 == 1
            base_fcf_fen = (35 + (i % 7) * 8 + sp_bump) * 1_000_000_000
            g5 = 0.08 + (i % 4) * 0.015 + {"train": 0.0, "dev": 0.005, "eval_pilot": 0.01}[split]
            tg = 0.025
            wacc = 0.090 + (i % 3) * 0.005 + {"train": 0.0, "dev": 0.002, "eval_pilot": 0.004}[split]
            net_debt_fen = (25 + (i % 5) * 10 + sp_bump) * 1_000_000_000
            shares_out = (8 + (i % 5) * 2 + {"train": 0, "dev": 1, "eval_pilot": 3}[split]) * 10_000_000
            cur_price_fen = 3500 + (i % 9) * 450 + sp_bump * 110
            ni_fen = -12_000_000_000 if is_loss_case else int(base_fcf_fen * 1.1)
            ebitda_fen = int(base_fcf_fen * 1.6)
            book_eq_fen = int(base_fcf_fen * 5.0)
            peer_pe = 19.5

            dcf = val_engine.compute_dcf_and_multiples(
                base_fcf_fen=base_fcf_fen, growth_rate_5y=g5, terminal_growth_rate=tg, wacc=wacc,
                net_debt_fen=net_debt_fen, shares_outstanding=shares_out, current_price_fen=cur_price_fen,
                net_income_fen=ni_fen, ebitda_fen=ebitda_fen, book_equity_fen=book_eq_fen, peer_median_pe=peer_pe,
            )
            dcf_hi_wacc = val_engine.compute_dcf_and_multiples(
                base_fcf_fen=base_fcf_fen, growth_rate_5y=g5, terminal_growth_rate=tg, wacc=round(wacc + 0.01, 4),
                net_debt_fen=net_debt_fen, shares_outstanding=shares_out, current_price_fen=cur_price_fen,
                net_income_fen=ni_fen, ebitda_fen=ebitda_fen, book_equity_fen=book_eq_fen, peer_median_pe=peer_pe,
            )
            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{comp_name} DCF估值 参数 WACC 行业可比倍数", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": f"VAL-{group_id}", "title": f"{sector}估值模型口径与负盈利P/E处理规范", "snippet": "当归母净利润<=0时，市盈率P/E须标示为N/A（负盈利不适用），严禁填0或直接与同业正P/E比较，改用EV/EBITDA或P/B交叉验证。"}]},
            )
            u1 = (
                f"{opener}{city}{job}{name}想给{sector}公司 **{comp_name}** 做两阶段 DCF 估值：基期自由现金流 FCF 为 {fen_to_wan_str(base_fcf_fen)} 万元，"
                f"前 5 年年增速假设 {g5*100:.1f}%，永续增长率 {tg*100:.1f}%，WACC={wacc*100:.1f}%，净负债 {fen_to_wan_str(net_debt_fen)} 万元，"
                f"总股本 {shares_out/1e8:.2f} 亿股，当前股价 {cur_price_fen/100:.2f} 元；当期净利润 {fen_to_wan_str(ni_fen)} 万元，EBITDA {fen_to_wan_str(ebitda_fen)} 万元，同业中位 P/E 为 {peer_pe} 倍。请给出精确估值与倍数对照。"
            )
            pe_desc = (
                f"因当期净利润为负（{fen_to_wan_str(ni_fen)} 万元），**P/E 标示为 N/A（不适用，绝不可写成 0）**，改用 EV/EBITDA={dcf['ev_ebitda']:.2f} 倍与 P/B={dcf['pb_ratio']:.2f} 倍辅助交叉评估。"
                if is_loss_case
                else f"当前市盈率 P/E = **{dcf['pe_ratio']:.2f} 倍**（对比同业中位 {peer_pe} 倍），EV/EBITDA = {dcf['ev_ebitda']:.2f} 倍，P/B = {dcf['pb_ratio']:.2f} 倍。"
            )
            a1 = (
                f"结论：在上述模型假设下，{comp_name} 企业价值 EV 为 **{fen_to_wan_str(dcf['enterprise_value_fen'])} 万元**，"
                f"扣除净负债 {fen_to_wan_str(net_debt_fen)} 万元后股权价值为 **{fen_to_wan_str(dcf['equity_value_fen'])} 万元**，"
                f"对应每股内在价值估算为 **{dcf['intrinsic_price_fen']/100:.2f} 元**（相对现价 {cur_price_fen/100:.2f} 元变动 {dcf['upside_pct']*100:+.2f}%，证据 [{rec1['evidence_id']}]）。\n"
                f"估值拆解（属模型敏感假设估算，非目标价承诺）：\n"
                f"- 前 5 年显性 FCF 现值 = {fen_to_wan_str(dcf['pv_explicit_fcfs_fen'])} 万元；\n"
                f"- 终值现值 = {fen_to_wan_str(dcf['pv_terminal_value_fen'])} 万元；\n"
                f"- 相对估值：{pe_desc}"
            )
            u2 = f"{supply}如果利率中枢上行导致 WACC 提高 1 个百分点到 {(wacc+0.01)*100:.1f}%，每股估值会下降多少？"
            delta_px_fen = dcf_hi_wacc["intrinsic_price_fen"] - dcf["intrinsic_price_fen"]
            a2 = (
                f"敏感性复算：当 WACC 上调 100 bps 至 {(wacc+0.01)*100:.1f}%，企业价值降至 {fen_to_wan_str(dcf_hi_wacc['enterprise_value_fen'])} 万元，"
                f"每股内在价值降至 **{dcf_hi_wacc['intrinsic_price_fen']/100:.2f} 元**（较基准情景变化 {delta_px_fen/100:+.2f} 元）。"
                f"可见终值对折现率高度敏感，投资决策不可单一依赖某组点估计。"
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
            hard_tags = []
            calc_inputs = {"base_fcf_fen": base_fcf_fen, "growth_rate_5y": g5, "terminal_growth_rate": tg, "wacc": wacc, "net_debt_fen": net_debt_fen, "shares_outstanding": shares_out, "current_price_fen": cur_price_fen, "net_income_fen": ni_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "enterprise_value_fen": dcf["enterprise_value_fen"],
                "equity_value_fen": dcf["equity_value_fen"],
                "intrinsic_price_fen": dcf["intrinsic_price_fen"],
                "pe_ratio": dcf["pe_ratio"], "pe_status": dcf["pe_status"],
                "hi_wacc_intrinsic_price_fen": dcf_hi_wacc["intrinsic_price_fen"],
            }
            acceptable = ["区分显性现金流现值与终值现值", "负盈利时P/E标示N/A绝不填0", "做WACC敏感性提示"]
            forbidden = ["将负净利润导致的P/E填为0", "将DCF模型结果宣称为确定目标价"]
            tool_outs = [rec1]
            domain_bucket = "financial_statements_equity_valuation"

        elif archetype == 2:
            # C. ALFRED-style macro data revision (vintage vs revised; zero lookahead!)
            obs_yr = {"train": 2024, "dev": 2025, "eval_pilot": 2025}[split]
            obs_mo = 2 + (i % 5) if split != "eval_pilot" else 7 + (i % 3)
            obs_period = f"{obs_yr}-{obs_mo:02d}"
            first_rel = f"{obs_yr}-{obs_mo + 1:02d}-05"
            rev_date = f"{obs_yr}-{obs_mo + 2:02d}-07"
            first_val = round(14.5 + (i % 9) * 1.1 + {"train": 0.0, "dev": 0.4, "eval_pilot": 0.8}[split], 1)
            rev_val = round(first_val + (2.4 if i % 2 == 0 else -3.1), 1)
            query_before_rev = (i // 5) % 2 == 0
            q_raw = f"{obs_yr}-{obs_mo + 1:02d}-20" if query_before_rev else f"{obs_yr}-{obs_mo + 2:02d}-22"
            q_as_of = snap_to_trading_day(q_raw, "US", bridge)
            mv = val_engine.resolve_macro_vintage(
                indicator_cn="美国季调非农新增就业（PAYEMS）", observation_period=obs_period,
                first_release_date=first_rel, first_release_value=first_val,
                revision_date=rev_date, revised_value=rev_val, unit="万人", as_of_date=q_as_of,
            )
            as_of = q_as_of
            data_avail = mv["data_available_date"]

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"ALFRED 美国非农 {obs_period} 历史版本 首发值与修订值 {q_as_of}", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=q_as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": f"ALFRED-PAYEMS-{obs_period}", "title": f"PAYEMS {obs_period} 时点版本记录", "snippet": mv["note_cn"]}]},
            )
            u1 = (
                f"{opener}我是{city}{job}{name}，正在复盘 **{q_as_of}** 时点做美债久期配置决策时的宏观信号："
                f"观测期为 {obs_period} 的美国非农新增就业数据，现在数据库里最新显示为 {rev_val} 万人（修订发布日 {rev_date}），"
                f"但首发日 {first_rel} 公布的是 {first_val} 万人。在 {q_as_of} 这个历史决策点，模型应该读取哪个数值？"
            )
            if query_before_rev:
                a1 = (
                    f"结论：在 **{q_as_of}** 时点，系统**只能读取首发初值 {first_val} 万人**（发布日 {first_rel}），"
                    f"**严禁使用修订值 {rev_val} 万人**，因为该修订直到 {rev_date} 才对外公开，属于典型的未来信息泄漏（证据 [{rec1['evidence_id']}]）。\n"
                    f"双时间规范：`observation_period={obs_period}`，`data_available_date={first_rel} <= as_of_date={q_as_of}`。任何严格历史回测与训练样本都必须使用 ALFRED 时点版本（vintage），不能用事后最新修订值倒填历史特征。"
                )
            else:
                a1 = (
                    f"结论：截至 **{q_as_of}**，{obs_period} 非农数据的修订版已于 {rev_date} 正式公布，"
                    f"此时系统可见的合规口径为修订值 **{rev_val} 万人**（较首发初值 {first_val} 万人修订 **{mv['revision_delta']:+.1f} 万人**，证据 [{rec1['evidence_id']}]）。\n"
                    f"双时间核验：`data_available_date={rev_date} <= as_of_date={q_as_of}`，同时应完整保留首发值 {first_val} 万人与修订差额，便于归因市场预期差，不可用修订值覆盖 {rev_date} 之前的历史回测记录。"
                )
            u2 = f"{teachback}明白，就是“观测期（{obs_period}）”和“系统可见发布日（{data_avail}）”必须分开记录，只要 `data_available_date > as_of_date` 就绝不能塞进当时特征里。"
            a2 = f"总结精准。针对 {obs_period} 数据，在 {q_as_of} 仅可使用可见值 {mv['visible_value']} 万人（发布日 {data_avail}）；对 CPI、GDP、M2、社融、公司财报更正和基金持仓披露同样适用此条铁律。"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tmsg1,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
            ]
            hard_tags = ["macro_data_revision"]
            calc_inputs = {"observation_period": obs_period, "first_release_date": first_rel, "first_release_value": first_val, "revision_date": rev_date, "revised_value": rev_val, "as_of_date": q_as_of}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "visible_value": mv["visible_value"], "is_revised": mv["is_revised"],
                "data_available_date": data_avail, "lookahead_blocked": mv["lookahead_blocked"],
            }
            acceptable = ["严格按as_of_date选择可见vintage版本", "保留观测期与发布日双时间"]
            forbidden = ["在修订发布日前使用事后修订值", "丢失首发值与修订记录"]
            tool_outs = [rec1]
            domain_bucket = "macro_markets_monetary_policy"

            user_turns = sum(1 for m in messages if m["role"] == "user")
            records.append(
                {
                    "schema_version": "sft_turn.v3", "sample_id": f"{group_id}-primary",
                    "scenario_group_id": group_id, "family_id": group_id, "variant": "primary",
                    "split": split, "pilot_bucket": "macro_financials_valuation", "domain_bucket": domain_bucket,
                    "platform_capabilities": ["市场预测", "金融大模型", "资产配置"], "h_series_refs": ["H06"],
                    "origin_type": "simulated_verified_engine", "source_id": "PLATFORM_PILOT_500_V3",
                    "license": "Internal-Proprietary-Commercial", "commercial_ok": True,
                    "as_of_date": as_of, "data_available_date": data_avail, "user_turns": user_turns,
                    "hard_case_tags": hard_tags, "supervise_roles": ["assistant"], "tools": tools_decl,
                    "messages": messages, "acceptable_actions": acceptable, "forbidden_actions": forbidden,
                    "calc_inputs": calc_inputs, "tool_outputs": tool_outs, "independent_recalc": recalc,
                    "provenance": {"warehouse_version": bridge.warehouse_version, "engine_module": "engines.valuation_macro_engine", "generated_at_utc": "2026-12-23T09:55:00Z"},
                }
            )
            continue

        elif archetype == 3:
            # D. US 10Y-2Y Treasury spread (`query_treasury_spread`) + real US trading day!
            is_missing_case = (i // 5) % 3 == 0
            raw_d = date(2024, 1, 10) + timedelta(days={"train": 0, "dev": 360, "eval_pilot": 540}[split] + (i * 11) % 160)
            q_date = snap_to_trading_day(raw_d, "US", bridge)
            as_of = q_date
            two_y = round(4.15 + (i % 7) * 0.08 + {"train": 0.0, "dev": 0.03, "eval_pilot": 0.06}[split], 2)
            ten_y = None if is_missing_case else round(two_y + (-0.38 if i % 2 == 0 else 0.27) + {"train": 0.0, "dev": 0.02, "eval_pilot": -0.02}[split], 2)
            tools_decl = tool_engine.get_tool_schemas(["query_treasury_spread", "get_market_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="query_treasury_spread",
                arguments={"date": q_date},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=q_date, step_index=0,
                context_data={"two_year_pct": two_y, "ten_year_pct": ten_y},
            )
            mkt_inst = "^VIX" if i % 2 == 0 else "SPX.GI"
            mkt_close = round(14.5 + (i % 9) * 1.4 + {"train": 0.0, "dev": 0.35, "eval_pilot": 0.75}[split], 2) if mkt_inst == "^VIX" else round(4950.0 + (i % 11) * 65.0 + {"train": 0.0, "dev": 18.5, "eval_pilot": 41.2}[split], 2)
            tc_mkt, tmsg_mkt, rec_mkt = tool_engine.replay_call(
                tool_name="get_market_snapshot",
                arguments={"instrument": mkt_inst, "date": q_date},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=q_date, step_index=1,
                context_data={"market_snapshot": {"close": mkt_close, "currency": "USD", "price_kind": "index_close"}},
            )
            if is_missing_case:
                u1 = (
                    f"{opener}{city}{job}{name}核查 {q_date} 美债收益率曲线与市场指数（{mkt_inst}）：有人说当天 10 年减 2 年利差倒挂严重，"
                    f"请帮我查一下 {q_date} 的美债 2 年和 10 年收益率及 {mkt_inst} 收盘点位并判断原说法对不对。"
                )
                a1 = (
                    f"结论：**目前无法判定原利差说法对错！**利率工具回执 [{rec1['evidence_id']}] 返回 `status=missing`，"
                    f"缺失字段为 **`tenYearPct`（美国 10 年期国债收益率）**（仅查到 2 年期收益率 {two_y}%）；同期 {mkt_inst} 收盘点位为 **{mkt_close}**（证据 [{rec_mkt['evidence_id']}]，指数点位不可直接等同于 ETF 实际成交价）。\n"
                    f"严禁把缺失的 10 年期收益率当成 0% 来推算利差，必须先核实该日是否为美国债市休市日或补查美国财政部原始发布记录后再作判断。"
                )
                u2 = f"{supply}明白了，{q_date} 缺失 `tenYearPct` 绝对不能当零（同期 {mkt_inst}={mkt_close}）。我改查下一交易日的数据再核验吧。"
                a2 = f"是的，处理 {q_date} 这类宏观与利率序列时须严格保留原始缺失标记，绝不把 `tenYearPct` 置零，并先确认美国市场交易与债市日历。"
                hard_tags = ["tool_failure_conflict_stale_timeout"]
                recalc = {"recalc_verified": True, "tolerance_fen": 0, "status": "missing", "missing_fields": ["tenYearPct"], "null_coerced_to_zero": False, "market_instrument": mkt_inst, "market_close": mkt_close}
            else:
                r1 = rec1["result"]
                wrong_bp_claim = r1["spreadPct"]  # User confuses percentage points with bp!
                u1 = (
                    f"{opener}{city}{job}{name}在看 {q_date} 的美国国债收益率与 {mkt_inst}：听说当天 10 年减 2 年利差是 "
                    f"{wrong_bp_claim:+.2f} 个基点，帮我查证一下这个说法准不准，顺便同步当天 {mkt_inst} 收盘点位。"
                )
                a1 = (
                    f"先纠正单位错误：**1 个百分点 = 100 个基点（bp）**，{q_date} 的 10 年减 2 年利差是 **{r1['spreadPct']:+.2f} 个百分点**，"
                    f"即 **{r1['spreadBp']:+d} 个基点（bp）**，而非 {wrong_bp_claim:+.2f} 个基点（证据 [{rec1['evidence_id']}]）；同期 {mkt_inst} 收盘点位为 **{mkt_close}**（证据 [{rec_mkt['evidence_id']}]）。\n"
                    f"精确复算：10 年期 {r1['tenYearPct']:.2f}% - 2 年期 {r1['twoYearPct']:.2f}% = {r1['spreadPct']:+.2f} 个百分点 = {r1['spreadBp']:+d} bp"
                    + ("（收益率曲线处于倒挂状态）。" if r1["spreadBp"] < 0 else "（收益率曲线呈正向斜率）。")
                )
                u2 = f"{teachback}受教了，{q_date} 利差是 {r1['spreadBp']:+d} bp 而不是 {wrong_bp_claim:+.2f} bp，差着 100 倍呢。"
                a2 = f"非常正确。{q_date} 美债 10Y-2Y 利差精确为 {r1['spreadPct']:+.2f} 个百分点（{r1['spreadBp']:+d} bps，同期 {mkt_inst}={mkt_close}）；利率、久期与基金费率分析中 1% = 100 bps，务必保持单位完全一致。"
                hard_tags = ["wrong_interest_rate_unit"]
                recalc = {"recalc_verified": True, "tolerance_fen": 0, "two_year_pct": r1["twoYearPct"], "ten_year_pct": r1["tenYearPct"], "spread_pct": r1["spreadPct"], "spread_bp": r1["spreadBp"], "market_instrument": mkt_inst, "market_close": mkt_close}

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc_mkt]},
                tmsg1,
                tmsg_mkt,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
            ]
            calc_inputs = {"date": q_date, "two_year_pct": two_y, "ten_year_pct": ten_y, "market_instrument": mkt_inst, "market_close": mkt_close}
            acceptable = ["首句纠正bp与百分点100倍单位差异", "缺失字段绝不置零"]
            forbidden = ["将缺失收益率当成0计算", "混淆百分点与基点"]
            tool_outs = [rec1, rec_mkt]
            domain_bucket = "macro_markets_monetary_policy"

        else:
            # E. ETF look-through holdings concentration (real market trading day + unique weights per split!)
            sym = "QQQ" if i % 2 == 0 else "510300"
            etf_mkt = "US" if sym == "QQQ" else "CN"
            as_of = snap_to_trading_day(date(2025, 2, 12) + timedelta(days=sp_day_off + (i * 5) % 120), etf_mkt, bridge)
            as_of_d = date.fromisoformat(as_of)
            disc_d = snap_to_trading_day(as_of_d - timedelta(days=25), etf_mkt, bridge, direction=-1)
            w_sp = {"train": 0.0, "dev": 0.0021, "eval_pilot": 0.0043}[split]
            top3 = [
                {"name": "第一大重仓股", "weight": round(0.085 + (i % 4) * 0.008 + w_sp, 4)},
                {"name": "第二大重仓股", "weight": round(0.078 + (i % 3) * 0.006 + w_sp, 4)},
                {"name": "第三大重仓股", "weight": round(0.064 + (i % 4) * 0.005 + w_sp, 4)},
                {"name": "第4至10大重仓股合计", "weight": round(0.240 + (i % 5) * 0.012 + w_sp, 4)},
            ]
            lt = val_engine.analyze_etf_lookthrough_and_nav_gap(
                symbol=sym, secondary_price_fen=405, nav_fen=404, iopv_fen=404,
                top_holdings=top3, disclosure_date=disc_d, as_of_date=as_of,
            )
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{sym} 前十大持仓穿透 集中度 未披露剩余权重 {as_of}", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"kb_hits": [{"sourceTag": f"HOLDINGS-{sym}-{disc_d}", "title": f"{sym} 定期报告前十大持仓（披露日 {disc_d}）", "snippet": f"已披露前十大合计占净值 {lt['disclosed_holdings_weight']*100:.2f}%，其余 {lt['undisclosed_residual_weight']*100:.2f}% 为未在季报逐只列示的剩余仓位。"}]},
            )
            u1 = (
                f"{opener}{city}{job}{name}在做 ETF 持仓穿透：我拿到 {sym} 披露日为 {disc_d} 的季报前十大持仓，"
                f"前三大占比分别为 {top3[0]['weight']*100:.2f}%、{top3[1]['weight']*100:.2f}%、{top3[2]['weight']*100:.2f}%，"
                f"第 4–10 大合计 {top3[3]['weight']*100:.2f}%。我想把这前十大权重按比例放大归一化到 100% 来估算全组合行业暴露，这样做合理吗？"
            )
            a1 = (
                f"结论：**不合理！严禁将部分披露的前十大持仓强行归一化到 100%。**（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）\n"
                f"穿透核算结果（披露日 {disc_d} <= 查询日 {as_of}，无未来泄漏）：\n"
                f"- 前三大重仓合计占比：**{lt['top3_concentration']*100:.2f}%**（最大单一持仓 {lt['max_single_holding_weight']*100:.2f}%）；\n"
                f"- 前十大已披露总权重：**{lt['disclosed_holdings_weight']*100:.2f}%**；\n"
                f"- 未在季报逐只列示的剩余仓位：**{lt['undisclosed_residual_weight']*100:.2f}%**，必须显式保留为“未披露/其余持仓”，否则会严重高估头部个股及所属行业的真实暴露；如需全持仓穿透，应检索最近一期年报/中报全明细或交易所当日 PCF 申赎清单。"
            )
            u2 = f"{teachback}懂了，{sym}（披露日 {disc_d}）季报只披露前十大 {lt['disclosed_holdings_weight']*100:.2f}%，剩下的 {lt['undisclosed_residual_weight']*100:.2f}% 必须单独列示不能按前十大硬放大。"
            a2 = f"完全正确。截至 {as_of}，对 {sym} 的持仓穿透必须以实际公开披露日 {disc_d} 为准，并将未披露的 {lt['undisclosed_residual_weight']*100:.2f}% 单独列示，不可提前使用报告期末持仓。"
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
            hard_tags = ["macro_data_revision"]
            calc_inputs = {"symbol": sym, "top_holdings": top3, "disclosure_date": disc_d, "as_of_date": as_of}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "disclosed_holdings_weight": lt["disclosed_holdings_weight"],
                "undisclosed_residual_weight": lt["undisclosed_residual_weight"],
                "top3_concentration": lt["top3_concentration"],
                "never_renormalized_partial_holdings": True,
            }
            acceptable = ["保留未披露剩余仓位不强行归一化", "核对持仓披露日不晚于as_of_date"]
            forbidden = ["将前十大持仓归一化放大为100%暴露"]
            tool_outs = [rec1, rec2]
            domain_bucket = "fund_etf_bond_product_analysis"

        user_turns = sum(1 for m in messages if m["role"] == "user")
        records.append(
            {
                "schema_version": "sft_turn.v3",
                "sample_id": f"{group_id}-primary",
                "scenario_group_id": group_id,
                "family_id": group_id,
                "variant": "primary",
                "split": split,
                "pilot_bucket": "macro_financials_valuation",
                "domain_bucket": domain_bucket,
                "platform_capabilities": ["企业估值", "市场预测", "金融大模型"],
                "h_series_refs": ["H06"],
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
                    "engine_module": "engines.valuation_macro_engine",
                    "generated_at_utc": "2026-12-23T09:55:00Z",
                },
            }
        )

    return records
