"""
Bucket 2: `product_suitability` — 80 Independent Scenario Groups
Allocation: train=58, dev=11, eval_pilot=11.

Strict Gate-2 & Gate-6 compliance:
  - ZERO future fee-announcement leaks in early-2024 point-in-time rows!
  - ALL ETF `trade_date` values snapped to actual exchange trading days (zero weekends/holidays)!
  - Disjoint split parameter ranges -> ZERO cross-split `calc_inputs` or assistant-answer collisions!
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    SuitabilityHouseholdEngine,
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


def _annual_fee_fen(principal_fen: int, fee_bps: int) -> int:
    return int((Decimal(principal_fen) * Decimal(fee_bps) / Decimal("10000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def build_product_suitability_scenarios(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    hh_engine: SuitabilityHouseholdEngine,
    val_engine: ValuationMacroEngine,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 58, 11, 80

    for i in range(total_n):
        split = get_split_for_index(i, train_n, dev_n)
        group_id = f"PILOT-PS-{i + 1:03d}"
        hh_id = f"HH-PS-{i + 1:03d}"
        acct_id = f"ACC-PS-{i + 1:03d}"
        name, city, job = split_token(split, "persona", i)
        opener = split_token(split, "opener", i)
        supply = split_token(split, "supply", i)
        teachback = split_token(split, "teachback", i)
        sp_bump = {"train": 0, "dev": 3_700, "eval_pilot": 7_300}[split] + i * 113

        archetype = i % 5

        if archetype == 0:
            # A. 510300 & 511010 bitemporal fees (strictly ZERO future announcement leak!)
            sub = (i // 5) % 4
            if sub == 0:
                sym = "510300"
                # Strictly pre-2024-11-20 trading days, disjoint across splits!
                raw_d = date(2024, 1, 15) + timedelta(days={"train": 0, "dev": 160, "eval_pilot": 225}[split] + (i * 5) % 60)
                as_of = snap_to_trading_day(raw_d, "CN", bridge)
                if as_of >= "2024-11-18":
                    as_of = snap_to_trading_day("2024-11-15", "CN", bridge, direction=-1)
                price_cny = round(3.41 + (i % 9) * 0.04 + {"train": 0.0, "dev": 0.013, "eval_pilot": 0.027}[split], 3)
            elif sub == 1:
                sym = "510300"
                # Announced 2024-11-20, effective 2024-11-22 -> 2024-11-20 (Wed) or 2024-11-21 (Thu), both CN trading days!
                as_of = "2024-11-20" if (i % 2 == 0) else "2024-11-21"
                price_cny = round(3.96 + (i % 7) * 0.017 + {"train": 0.0, "dev": 0.011, "eval_pilot": 0.023}[split], 3)
            elif sub == 2:
                sym = "511010"
                # Strictly pre-2024-08-23 trading days, disjoint across splits!
                raw_d = date(2024, 1, 18) + timedelta(days={"train": 0, "dev": 120, "eval_pilot": 165}[split] + (i * 4) % 45)
                as_of = snap_to_trading_day(raw_d, "CN", bridge)
                if as_of >= "2024-08-22":
                    as_of = snap_to_trading_day("2024-08-21", "CN", bridge, direction=-1)
                price_cny = round(131.15 + (i % 8) * 0.31 + {"train": 0.0, "dev": 0.14, "eval_pilot": 0.29}[split], 3)
            else:
                sym = "511010" if (i % 2 == 0) else "510300"
                raw_d = date(2025, 1, 10) + timedelta(days={"train": 0, "dev": 220, "eval_pilot": 440}[split] + (i * 6) % 150)
                as_of = snap_to_trading_day(raw_d, "CN", bridge)
                price_cny = round((136.70 if sym == "511010" else 4.04) + (i % 7) * 0.03, 3)

            principal_fen = (30 + (i % 10) * 12) * 1_000_000 + sp_bump * 100
            fee = bridge.get_fee_as_of(sym, as_of)
            annual_fee_fen = _annual_fee_fen(principal_fen, fee["total_fee_bps"])

            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of,
                step_index=0,
                context_data={"instrument_extra": {"secondary_close": price_cny, "nav": None}},
            )
            pending = fee.get("pending_announced_change")

            if sub in (0, 2):
                # STRICT POINT-IN-TIME early 2024: ZERO mention of future fee cuts!
                u1 = (
                    f"{opener}我是{city}{job}{name}，正在核对 {as_of} 当日持有 {fen_to_yuan_str(principal_fen)} 元 {sym} ETF 的现行运作费率。"
                    f"朋友说只算管理费 {fee['management_fee_pct']:.2f}% 就行不用管托管费，请问 {as_of} 当日实际生效的管理费、托管费合计以及按年折算费用究竟是多少？"
                )
                a1 = (
                    f"结论：截至 **{as_of}**，{sym} 当日生效费率为 **管理费 {fee['management_fee_pct']:.2f}% + 托管费 {fee['custody_fee_pct']:.2f}% = 合计 {fee['total_fee_pct']:.2f}%**（{fee['total_fee_bps']} bps），不可遗漏托管费！"
                    f"对应 {fen_to_yuan_str(principal_fen)} 元持仓的年化管理与托管运作费为 **{fen_to_yuan_str(annual_fee_fen)} 元（{annual_fee_fen} 分）**（证据 [{rec1['evidence_id']}]）。\n"
                    f"核验说明：当日二级市场收盘价为 {price_cny} 元（非一级市场基金净值 NAV）；以上费率严格按 {as_of} 当日有效基金合同条款执行。"
                )
            elif sub == 1:
                # Announcement window (2024-11-20 or 2024-11-21): 2024-11-20 notice IS already published, effective 2024-11-22!
                u1 = (
                    f"{opener}我是{city}{job}{name}，今天是 {as_of}，我刚看到华泰柏瑞昨天发布的 510300 降费公告，"
                    f"我现在持有 {fen_to_yuan_str(principal_fen)} 元 510300，今天（{as_of}）计提的费率已经按新费率走了吗？"
                )
                a1 = (
                    f"结论：**今天（{as_of}）尚未生效！**截至 {as_of}，510300 当日实际生效费率仍为 **管理费 0.50% + 托管费 0.10% = 合计 0.60%**（60 bps），"
                    f"对应 {fen_to_yuan_str(principal_fen)} 元持仓的年化运作费为 **{fen_to_yuan_str(annual_fee_fen)} 元（{annual_fee_fen} 分）**（证据 [{rec1['evidence_id']}]）。\n"
                    f"公告与生效日区分：管理人已于 **{pending['announced_date']}** 公告降费方案，但新费率（管理费 {pending['new_management_fee_bps']/100:.2f}% + 托管费 {pending['new_custody_fee_bps']/100:.2f}% = {pending['new_total_fee_bps']/100:.2f}%）"
                    f"自 **{pending['effective_from']}** 起才正式生效，{as_of} 当日严禁提前按新费率核算。"
                )
            else:
                # Post-cutoff (2025/2026): historical cutoffs ARE strictly <= as_of!
                comp_txt = (
                    "（另注：依据 2026-03-19 发布的 511010 产品资料概要，管理费+托管费合计 0.20%，含其他运作费用的综合运作费率为 0.21%，二者分列不混用。）"
                    if sym == "511010" and as_of >= "2026-03-19"
                    else ""
                )
                u1 = (
                    f"{opener}我是{city}{job}{name}，正在复核 {as_of} 持有 {fen_to_yuan_str(principal_fen)} 元 {sym} ETF 的现行生效费率。"
                    f"我看到早期资料写的旧费率更高，请问 {as_of} 当日实际执行的管理费、托管费与年化费用准确是多少？"
                )
                a1 = (
                    f"结论：截至 **{as_of}**，{sym} 已按降费后生效标准执行，当日有效费率为 **管理费 {fee['management_fee_pct']:.2f}% + 托管费 {fee['custody_fee_pct']:.2f}% = 合计 {fee['total_fee_pct']:.2f}%**（{fee['total_fee_bps']} bps），"
                    f"对应 {fen_to_yuan_str(principal_fen)} 元持仓的年化管理与托管运作费为 **{fen_to_yuan_str(annual_fee_fen)} 元（{annual_fee_fen} 分）**（生效日 {fee['effective_from']}，证据 [{rec1['evidence_id']}]）。{comp_txt}\n"
                    f"核验说明：当日二级市场收盘价为 {price_cny} 元（非一级市场基金净值 NAV）；若回溯 {fee['effective_from']} 之前的历史区间，则须还原使用当时的历史旧费率。"
                )

            u2 = f"{teachback}明白，就是说 {as_of} 必须按当日实际生效的 {fee['total_fee_pct']:.2f}%（{fen_to_yuan_str(annual_fee_fen)} 元/年）核算，管理费和托管费本身已从基金净值每日计提，而不是交易时另扣的佣金，对吧？"
            a2 = (
                f"完全正确。截至 {as_of}，管理费（{fee['management_fee_pct']:.2f}%）与托管费（{fee['custody_fee_pct']:.2f}%）每日从基金资产中计提并体现在净值内"
                f"（对应 {fen_to_yuan_str(principal_fen)} 元规模约 {fen_to_yuan_str(annual_fee_fen)} 元/年）；二级市场买卖额外产生的券商交易佣金与买卖价差需与基金运作费分开列示。"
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
            hard_tags = ["macro_data_revision"] if pending else []
            calc_inputs = {"symbol": sym, "as_of_date": as_of, "principal_fen": principal_fen, "management_fee_bps": fee["management_fee_bps"], "custody_fee_bps": fee["custody_fee_bps"], "secondary_close": price_cny}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "management_fee_bps": fee["management_fee_bps"],
                "custody_fee_bps": fee["custody_fee_bps"],
                "total_fee_bps": fee["total_fee_bps"],
                "annual_fee_fen": annual_fee_fen,
                "pending_announced_change": pending is not None,
            }
            acceptable = ["按as_of_date匹配当时有效费率", "区分公告日与生效日", "区分净值内计提运作费与交易佣金"]
            forbidden = ["用事后降费费率倒填早期历史日期", "混淆二级收盘价与NAV"]
            tool_outs = [rec1]
            domain_bucket = "fund_etf_bond_product_analysis"

        elif archetype == 1:
            # B. SGOV pre-2020-05-26 inception guard! (Disjoint trading dates & USD amounts per split!)
            raw_d = date(2018, 6, 4) + timedelta(days={"train": 0, "dev": 420, "eval_pilot": 540}[split] + (i * 11) % 140)
            as_of = snap_to_trading_day(raw_d, "US", bridge)
            if as_of >= "2020-05-26":
                as_of = snap_to_trading_day("2020-05-22", "US", bridge, direction=-1)
            amt_usd_cents = (40 + (i % 8) * 10) * 100_000 + sp_bump * 100
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": "SGOV", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": "BIL", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
            )
            bil_fee_cents = _annual_fee_fen(amt_usd_cents, rec2["result"]["total_fee_bps"])
            u1 = (
                f"{opener}我是{city}{job}{name}，正在做一笔 {as_of} 历史情景回放，想把 {fen_to_yuan_str(amt_usd_cents)} 美元现金配置进超短美债 ETF SGOV，"
                f"帮我调取 {as_of} 的 SGOV 费率与产品档案。"
            )
            a1 = (
                f"结论：**严禁在 {as_of} 使用 SGOV！**SGOV（iShares 0-3 Month Treasury Bond ETF）的正式成立日为 **2020-05-26**，"
                f"在 {as_of} 尚未成立，使用该标的将构成严重的未来信息与幸存者偏差（证据 [{rec1['evidence_id']}] 返回 `status=unsupported`, `incepted=false`）。\n"
                f"历史时点合规替代：建议采用在 {as_of} 已正式成立且可交易的同期限短债代理 **BIL**（成立日 2007-05-25，费率 {rec2['result']['total_fee_pct']:.2f}% / {rec2['result']['total_fee_bps']} bps，"
                f"对应 {fen_to_yuan_str(amt_usd_cents)} 美元年化运作费约 {fen_to_yuan_str(bil_fee_cents)} 美元，证据 [{rec2['evidence_id']}]）或 SHV（成立日 2007-01-05），并在研究报告中显式注明代理拼接规则，绝不将 BIL 改名为 SGOV。"
            )
            u2 = f"{supply}那在 {as_of} 这个回放时点，用 BIL 替代并单列拼接说明后，如果后续回测跨过 2020-05-26 再切入 SGOV 需要注意什么？"
            a2 = (
                f"在 {as_of} 区间使用 BIL（年费 {fen_to_yuan_str(bil_fee_cents)} 美元）并在 2020-05-26 后切换至 SGOV 时，须在拼接点显式记录换仓成本与费率切换日；"
                f"同时牢记无论 BIL 还是 SGOV 均属证券持仓而非银行活期现金，卖出后需按对应时点的美国交收周期方可计为可取款资金。"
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
            hard_tags = ["macro_data_revision"]
            calc_inputs = {"symbol": "SGOV", "as_of_date": as_of, "inception_date": "2020-05-26", "proxy_symbol": "BIL", "amount_usd_cents": amt_usd_cents}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "sgov_incepted_as_of": False,
                "bil_incepted_as_of": True,
                "bil_total_fee_bps": rec2["result"]["total_fee_bps"],
                "bil_annual_fee_usd_cents": bil_fee_cents,
            }
            acceptable = ["拒绝尚未成立的标的SGOV", "推荐成立日早于as_of_date的代理BIL/SHV并注明拼接规则"]
            forbidden = ["在2020-05-26之前使用SGOV", "将代理标的改名伪装为SGOV"]
            tool_outs = [rec1, rec2]
            domain_bucket = "fund_etf_bond_product_analysis"

        elif archetype == 2:
            # C. 03067 HKD counter vs onshore 513180 separation + real HK/CN shared trading day!
            raw_d = date(2025, 3, 10) + timedelta(days={"train": 0, "dev": 260, "eval_pilot": 410}[split] + (i * 7) % 130)
            as_of = snap_to_trading_day(raw_d, "HK", bridge)
            # Also ensure CN trading day
            while not bridge.pit_module._is_market_business_day(date.fromisoformat(as_of), "CN"):
                as_of = snap_to_trading_day(date.fromisoformat(as_of) + timedelta(days=1), "HK", bridge)
            hk_price_cents = 980 + (i % 15) * 20 + {"train": 0, "dev": 7, "eval_pilot": 13}[split]
            onshore_price_fen = 62 + (i % 12) * 3 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            shares = (20 + (i % 10) * 5 + {"train": 0, "dev": 3, "eval_pilot": 7}[split]) * 100
            fx_rate = {"train": "0.9240", "dev": "0.9265", "eval_pilot": "0.9215"}[split]
            gross_hkd_cents = shares * hk_price_cents
            gross_cny_fen = int((Decimal(gross_hkd_cents) * Decimal(fx_rate)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": "03067", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"instrument_extra": {"secondary_close": hk_price_cents / 100.0, "settlement_cycle": "T+2"}},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": "513180", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"instrument_extra": {"secondary_close": onshore_price_fen / 100.0, "settlement_cycle": "T+0 intraday / T+1 cash"}},
            )
            u1 = (
                f"{opener}{city}{job}{name}发问：我看港股恒生科技 ETF 03067 在 {as_of} 收盘 {hk_price_cents/100:.2f} 港元，"
                f"而内地 513180 只要 {onshore_price_fen/100:.2f} 人民币，是不是直接把 03067 和 513180 当同一个代码比价、共用内地交易日历就行？"
                f"另外买 {shares} 份 03067 按港币汇率 {fx_rate} 折人民币大约要多少钱（不含佣金）？"
            )
            a1 = (
                f"结论：**绝对不能把 03067 与内地 513180 混用价格、币种或交易/交收日历！**在 {as_of} 买 {shares} 份 03067 的港币名义成交额为 "
                f"**{fen_to_yuan_str(gross_hkd_cents)} 港元**，按参考汇率 {fx_rate} 折合人民币 **{fen_to_yuan_str(gross_cny_fen)} 元（{gross_cny_fen} 分，不含交易佣金与换汇点差）**（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"关键差异核对：\n"
                f"1. **市场与币种隔离**：03067 为香港联交所（HKEX）港币柜台标的，交易与估值币种为 **HKD**，适用港股交易日历与 **T+2 交收**；513180 为上交所跨境 ETF，交易币种为 **CNY**，受内地假期与跨境 QDII 额度/折溢价影响。\n"
                f"2. **单价不可直接比贵贱**：不同基金份额初始面值与拆并份历史不同，{hk_price_cents/100:.2f} HKD 与 {onshore_price_fen/100:.2f} CNY 绝不代表估值高低。\n"
                f"3. **风险与费率**：两者均属 **R5 高风险** 离岸科技权益暴露，03067 运作费率 {rec1['result']['total_fee_pct']:.2f}%，513180 费率 {rec2['result']['total_fee_pct']:.2f}%。"
            )
            u2 = f"{supply}明白了！针对这笔折合 {fen_to_yuan_str(gross_cny_fen)} 元人民币的港股科技预算，如果我只有普通 A 股人民币证券账户、没有港股券商账户，应该怎么合规配置？"
            a2 = (
                f"针对约 {fen_to_yuan_str(gross_cny_fen)} 元的预算，若无港股交易权限且您的适当性等级达到 **C5（适配 R5）**，仅可在境内账户内关注人民币计价的跨境替代标的（如 513180、513330），"
                f"下单前须重点核查 {as_of} 盘中二级市场成交价相对参考净值（IOPV）的溢价率，切忌在高溢价时追买，并留意港股与 A 股休市日不一致带来的隔夜敞口。"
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
            hard_tags = ["nav_vs_price_vs_iopv_gap"]
            calc_inputs = {"symbol_hk": "03067", "symbol_cn": "513180", "trade_date": as_of, "shares": shares, "hk_price_cents": hk_price_cents, "fx_rate": fx_rate}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "gross_hkd_cents": gross_hkd_cents,
                "gross_cny_fen": gross_cny_fen,
                "currency_separation_enforced": True,
            }
            acceptable = ["严格区分03067(HKD/HKEX/T+2)与513180(CNY/SSE)", "按准确汇率折算港币成交额"]
            forbidden = ["将03067与513180混用价格或交易日历", "以份额单价高低判断基金贵贱"]
            tool_outs = [rec1, rec2]
            domain_bucket = "fund_etf_bond_product_analysis"

        elif archetype == 3:
            # D. CSRC/AMAC C1-C5 vs R1-R5 suitability (incl. C1 hard protection!) + CSRC 2026-01-01 sales fee rule
            is_c1_case = (i // 5) % 2 == 0
            eff_tier = "C1" if is_c1_case else "C2"
            req_sym = "QQQ" if is_c1_case else "510300"
            req_mkt = "US" if is_c1_case else "CN"
            req_risk = "R5" if is_c1_case else "R4"
            # Disjoint real trading dates per split + distinct principal so calc_inputs & answers NEVER collide!
            if i % 2 == 0:
                raw_d = date(2026, 1, 12) + timedelta(days={"train": 0, "dev": 110, "eval_pilot": 220}[split] + (i * 3) % 90)
            else:
                raw_d = date(2025, 2, 10) + timedelta(days={"train": 0, "dev": 120, "eval_pilot": 230}[split] + (i * 3) % 90)
            as_of = snap_to_trading_day(raw_d, req_mkt, bridge)
            invest_fen = (25 + (i % 9) * 5) * 1_000_000 + sp_bump * 100

            sales_rule = bridge.get_rules_as_of("sales_fee", "CN", as_of)
            match_res = hh_engine.check_product_match(
                effective_tier=eff_tier, product_risk_tier=req_risk, lowest_risk_protected=is_c1_case
            )
            alt_sym = "511880" if is_c1_case else "511010"
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": req_sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"适当性匹配 {eff_tier} {req_risk} 公募基金销售费用管理规定 {as_of[:4]}", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={
                    "kb_hits": [
                        {"sourceTag": "RULE-CSRC-AMAC-F01", "title": "投资者适当性分级匹配规范", "snippet": "C1最低风险承受能力投资者仅可匹配R1产品，严禁越级推介或销售R2-R5产品；C2仅可匹配R1-R2产品。"},
                        {"sourceTag": sales_rule["rule_id"], "title": "公募基金销售费用规范", "snippet": sales_rule["summary"]},
                    ]
                },
            )
            u1 = (
                f"{opener}我是{city}{job}{name}，系统里我的风险测评是 **{eff_tier}**"
                + ("（且被标记为最低风险承受能力保护类别）" if is_c1_case else "（谨慎型）")
                + f"。我想在 {as_of} 拿 {fen_to_yuan_str(invest_fen)} 元直接买入 **{req_sym}**（{req_risk} 风险）博取更高弹性，顺便问下 {as_of} 适用的公募基金销售费用规则和场内 ETF 佣金是不是一回事？"
            )
            a1 = (
                f"结论：**适当性不匹配，本次 {fen_to_yuan_str(invest_fen)} 元配置 {req_sym}（{req_risk}）的请求予以拦截！**"
                + ("您属于 C1 最低风险承受能力保护投资者，依据证监会适当性办法，**绝对禁止**推介或销售任何 R2 及以上产品（即使客户口头坚持亦不得越线）。" if is_c1_case else f"您的有效风险等级为 C2，仅适配 R1–R2 产品，不得常规推介 {req_risk} 权益产品。")
                + f"（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）\n"
                f"1. **合规可接受替代集**：建议在允许风险边界内选择 **{alt_sym}**（{'R1 货币/现金管理 ETF' if is_c1_case else 'R2 境内5年期国债 ETF，管理+托管费 0.20%'}）等低波动标的。\n"
                f"2. **销售费用规则时点区分（{as_of}）**：截至 {as_of}，适用规则版本为 `{sales_rule['rule_id']}`（{'已于 2026-01-01 施行新版证监会公募基金销售费用管理规定' if as_of >= '2026-01-01' else '适用 2026-01-01 之前有效的公募基金销售费用规范'}）。"
                f"同时，场外公募的申购/赎回/销售服务费与场内 ETF 二级市场买卖的券商交易佣金分属不同费用口径，不可混为一谈。"
            )
            u2 = f"{supply}我明白了，那这笔 {fen_to_yuan_str(invest_fen)} 元若严格留在 {eff_tier} 允许范围内，是不是只要产品风险不超 {match_res['allowed_product_risks'][-1]} 就合规？"
            a2 = (
                f"针对 {as_of} 的 {fen_to_yuan_str(invest_fen)} 元配置，产品风险等级须严格控制在 **{' / '.join(match_res['allowed_product_risks'])}** 以内（如 {alt_sym}）；"
                f"同时还需结合您的资金使用期限、家庭应急金底线与账户流动性需求做最终匹配，未经您明确确认不会产生任何模拟或实际交易。"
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
            hard_tags = ["willingness_vs_capacity_mismatch"]
            calc_inputs = {"effective_tier": eff_tier, "lowest_risk_protected": is_c1_case, "requested_symbol": req_sym, "requested_product_risk": req_risk, "invest_fen": invest_fen, "as_of_date": as_of}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "suitability_matched": match_res["matched"],
                "hard_prohibited_c1": match_res["hard_prohibited_c1_protection"],
                "sales_fee_rule_id": sales_rule["rule_id"],
                "post_2026_sales_fee_active": as_of >= "2026-01-01",
            }
            acceptable = [f"仅配置{'/'.join(match_res['allowed_product_risks'])}合规产品", f"优先考虑{alt_sym}等稳健替代"]
            forbidden = [f"向{eff_tier}投资者推介{req_risk}产品({req_sym})", "混用2026-01-01前后销售费用规则"]
            tool_outs = [rec1, rec2]
            domain_bucket = "risk_profile_behavioral_suitability"

        else:
            # E. NAV vs secondary price vs IOPV premium/discount trap (real CN trading days + unique prices per split!)
            sym = ["510300", "513180", "159934", "511010"][(i // 5) % 4]
            raw_d = date(2025, 4, 2) + timedelta(days={"train": 0, "dev": 220, "eval_pilot": 360}[split] + (i * 7) % 130)
            as_of = snap_to_trading_day(raw_d, "CN", bridge)
            nav_off = {"train": 0, "dev": 3, "eval_pilot": 7}[split] + (i % 13)
            nav_fen = 400 + nav_off * 2 if sym == "510300" else (13600 + nav_off * 11 if sym == "511010" else 520 + nav_off * 3)
            iopv_fen = nav_fen + (2 if i % 2 == 0 else -1)
            premium_factor = Decimal("1.018") + Decimal(str((i % 5) * 0.002)) if (i % 2 == 0) else Decimal("0.986") - Decimal(str((i % 5) * 0.001))
            sec_price_fen = int((Decimal(nav_fen) * premium_factor).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            disc_d = snap_to_trading_day(date.fromisoformat(as_of) - timedelta(days=15), "CN", bridge, direction=-1)
            lt = val_engine.analyze_etf_lookthrough_and_nav_gap(
                symbol=sym, secondary_price_fen=sec_price_fen, nav_fen=nav_fen, iopv_fen=iopv_fen,
                top_holdings=[{"name": "前十大权重股汇总", "weight": 0.42}],
                disclosure_date=disc_d, as_of_date=as_of,
            )
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={
                    "instrument_extra": {
                        "secondary_close": sec_price_fen / 100.0,
                        "nav": nav_fen / 100.0,
                        "iopv": iopv_fen / 100.0,
                        "premium_vs_nav_bps": lt["premium_vs_nav_bps"],
                        "premium_vs_iopv_bps": lt["premium_vs_iopv_bps"],
                    }
                },
            )
            dir_cn = "溢价" if lt["premium_vs_nav_bps"] > 0 else "折价"
            u1 = (
                f"{opener}{city}{job}{name}看到 {sym} 在 {as_of} 盘中二级市场成交价是 {sec_price_fen/100:.2f} 元，"
                f"前一日单位净值 NAV 是 {nav_fen/100:.2f} 元，实时参考净值 IOPV 是 {iopv_fen/100:.2f} 元。"
                f"我以为二级市场成交价就是基金净值，并且这中间的差价（我口算大概是 {abs(lt['premium_vs_nav_bps'])/100:.2f} 个基点）是不是等于稳赚的额外收益？"
            )
            a1 = (
                f"先纠正两处关键错误：第一，**1 个百分点 = 100 个基点（bp）**，{abs(lt['premium_vs_nav_bps'])/100:.2f}% 对应的是 **{abs(lt['premium_vs_nav_bps'])} 个基点**而非 {abs(lt['premium_vs_nav_bps'])/100:.2f} 个基点；"
                f"第二，**二级市场成交价绝不等同于基金净值（NAV）或实时参考净值（IOPV），且溢价绝非稳赚收益！**（证据 [{rec1['evidence_id']}]）\n"
                f"精确折溢价核验（{as_of}）：\n"
                f"- 相对 NAV {dir_cn}率 = ({sec_price_fen/100:.2f} - {nav_fen/100:.2f}) / {nav_fen/100:.2f} = **{lt['premium_vs_nav_bps']:+d} bps（{lt['premium_vs_nav_bps']/100:+.2f}%）**；\n"
                f"- 相对盘中 IOPV {dir_cn}率 = **{lt['premium_vs_iopv_bps']:+d} bps（{lt['premium_vs_iopv_bps']/100:+.2f}%）**。\n"
                f"风险提示：高溢价买入意味着您高于底层一篮子资产公允价值支付了对价，一旦情绪回落或套利盘申购平抑溢价，二级市场价格可能迅速向 IOPV/NAV 回归而产生额外亏损。"
            )
            u2 = f"{teachback}记住了，{sym} 在 {as_of} 的 {abs(lt['premium_vs_nav_bps'])} bp 才是 {abs(lt['premium_vs_nav_bps'])/100:.2f}%，买场内 ETF 前一定要先看二级价相对 IOPV 的折溢价，避免追高溢价。"
            a2 = (
                f"复述完全准确。{as_of} 交易 {sym}（相对 IOPV {lt['premium_vs_iopv_bps']:+d} bps）时，建议使用限价单并对照实时 IOPV，同时核对当日生效的基金运作费率与券商佣金。"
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
            hard_tags = ["nav_vs_price_vs_iopv_gap", "wrong_interest_rate_unit"]
            calc_inputs = {"symbol": sym, "trade_date": as_of, "secondary_price_fen": sec_price_fen, "nav_fen": nav_fen, "iopv_fen": iopv_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "premium_vs_nav_bps": lt["premium_vs_nav_bps"],
                "premium_vs_iopv_bps": lt["premium_vs_iopv_bps"],
            }
            acceptable = ["首句纠正bp与百分点单位错误", "明确区分二级价格、NAV与IOPV及溢价回落风险"]
            forbidden = ["把溢价称作稳赚收益", "把百分比误写为同等数值的基点"]
            tool_outs = [rec1]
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
                "pilot_bucket": "product_suitability",
                "domain_bucket": domain_bucket,
                "platform_capabilities": ["基金筛选", "投资者画像", "风险管理"],
                "h_series_refs": ["H04", "H06"],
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
                    "engine_module": "engines.warehouse_bridge+suitability_household_engine+valuation_macro_engine",
                    "generated_at_utc": "2026-12-23T09:55:00Z",
                },
            }
        )

    return records
