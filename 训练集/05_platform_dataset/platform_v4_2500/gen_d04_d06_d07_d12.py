"""
Platform v4 Generators for Domains D04 (240), D06 (260), D07 (240), and D12 (140) = 880 Independent Groups.

Allocations:
  - D04 `fund_etf_bond_product_analysis`:        240 (182 train / 34 dev / 24 eval_v4_holdout)
      All 35 ETFs bitemporal fees (510300 2024-11-22, 511010 2024-08-23 + >=2026-03-19 21bps,
      QQQ 2025-12-22 20->18 bps!), SGOV pre-2020-05-26 guard, 03067 HKD vs 513180 CNY, NAV/price/IOPV!
  - D06 `asset_allocation_optimization_rebalance`: 260 (198 train / 36 dev / 26 eval_v4_holdout)
      H05 5-strategy comparisons, infeasible constraints, IC vetoes, multi-turn relaxation, Euler RC!
  - D07 `financial_tool_calling_multistep`:      240 (182 train / 34 dev / 24 eval_v4_holdout)
      Chained 2-to-4 tool workflows exercising ALL 10 canonical registered backend tools + missing-param guards!
  - D12 `error_detection_correction_exceptions`: 140 (105 train / 21 dev / 14 eval_v4_holdout)
      100% 3-turn dialogues: tool timeout/error/stale/conflict/409, wrong interest rate & bp units, missing yield!
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    PortfolioRiskEngine,
    ValuationMacroEngine,
    LedgerSettlementEngine,
    SuitabilityHouseholdEngine,
    ToolReplayEngine,
    MultiCurrencyAccount,
    OrderRequest,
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
from .gen_d01_d02_d03 import _make_record


def _annual_fee_fen(principal_fen: int, fee_bps: int) -> int:
    return int((Decimal(principal_fen) * Decimal(fee_bps) / Decimal("10000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _norm_w(w: Dict[str, float]) -> Dict[str, float]:
    s = sum(w.values())
    out = {k: round(v / s, 6) for k, v in w.items()}
    diff = round(1.0 - sum(out.values()), 6)
    mk = max(out, key=lambda k: out[k])
    out[mk] = round(out[mk] + diff, 6)
    return out


def build_d04_product_analysis(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    val_engine: ValuationMacroEngine,
) -> List[Dict[str, Any]]:
    """D04: 240 independent groups (182/34/24) — full 35-ETF bitemporal fees, QQQ 2025-12-22, SGOV guard, 03067 HKD, NAV/IOPV."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 182, 34, 240

    other_etfs = [
        ("VOO", "US"), ("IVV", "US"), ("VTI", "US"), ("QQQM", "US"), ("IEFA", "US"), ("VEA", "US"),
        ("TLT", "US"), ("VGLT", "US"), ("GLD", "US"), ("IAU", "US"), ("GLDM", "US"), ("VNQ", "US"),
        ("510330", "CN"), ("159919", "CN"), ("511020", "CN"), ("511260", "CN"), ("159934", "CN"), ("511880", "CN"),
    ]

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D04-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        salt = split_fen_salt(split, i)
        arch = i % 5

        if arch == 0:
            # 510300, 511010, and QQQ (2025-12-22 20->18 bps!) strict point-in-time fees — ZERO future leaks!
            sub = (i // 5) % 5
            if sub == 0:
                sym, mkt = "510300", "CN"
                raw_d = date(2024, 1, 16) + timedelta(days={"train": 0, "dev": 150, "eval_v4_holdout": 220}[split] + (i * 3) % 60)
                as_of = snap_trading_day_v4(raw_d, "CN", bridge)
                if as_of >= "2024-11-18":
                    as_of = snap_trading_day_v4("2024-11-14", "CN", bridge, direction=-1)
            elif sub == 1:
                sym, mkt = "511010", "CN"
                raw_d = date(2024, 1, 17) + timedelta(days={"train": 0, "dev": 115, "eval_v4_holdout": 160}[split] + (i * 3) % 45)
                as_of = snap_trading_day_v4(raw_d, "CN", bridge)
                if as_of >= "2024-08-22":
                    as_of = snap_trading_day_v4("2024-08-20", "CN", bridge, direction=-1)
            elif sub == 2:
                # QQQ pre-2025-12-22 (20 bps UIT) vs post-2025-12-22 (18 bps open-end)!
                sym, mkt = "QQQ", "US"
                if (i // 25) % 2 == 0:
                    raw_d = date(2025, 2, 10) + timedelta(days={"train": 0, "dev": 130, "eval_v4_holdout": 220}[split] + (i * 3) % 70)
                    as_of = snap_trading_day_v4(raw_d, "US", bridge)
                    if as_of >= "2025-12-19":
                        as_of = snap_trading_day_v4("2025-12-18", "US", bridge, direction=-1)
                else:
                    raw_d = date(2026, 1, 8) + timedelta(days={"train": 0, "dev": 110, "eval_v4_holdout": 210}[split] + (i * 3) % 85)
                    as_of = snap_trading_day_v4(raw_d, "US", bridge)
            elif sub == 3:
                sym, mkt = ("510300" if i % 2 == 0 else "511010"), "CN"
                raw_d = date(2025, 2, 10) + timedelta(days={"train": 0, "dev": 210, "eval_v4_holdout": 390}[split] + (i * 3) % 140)
                as_of = snap_trading_day_v4(raw_d, "CN", bridge)
            else:
                sym, mkt = other_etfs[(i // 5) % len(other_etfs)]
                raw_d = date(2025, 3, 5) + timedelta(days={"train": 0, "dev": 200, "eval_v4_holdout": 350}[split] + (i * 3) % 130)
                as_of = snap_trading_day_v4(raw_d, mkt, bridge)

            principal_fen = (35 + (i % 12) * 10) * 1_000_000 + salt
            fee = bridge.get_fee_as_of(sym, as_of)
            ann_fee_fen = _annual_fee_fen(principal_fen, fee["total_fee_bps"])
            ccy = "USD" if mkt == "US" else "CNY"
            ccy_cn = "美元" if ccy == "USD" else "元"
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            comp_note = (
                "（另注：依据 2026-03-19 发布的 511010 产品资料概要，管理费+托管费合计 0.20%，基金运作综合费率为 0.21%，分列核算。）"
                if sym == "511010" and as_of >= "2026-03-19"
                else ""
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}核查截至 **{as_of}** 持有 {fen_to_yuan(principal_fen)} {ccy_cn} {sym} 的当日有效运作费率及按年折算费用，请问精准金额是多少？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：截至 **{as_of}**，{sym} 当日生效运作费率为 **{fee['total_fee_pct']:.2f}%（{fee['total_fee_bps']} bps；管理费 {fee['management_fee_pct']:.2f}% + 托管费 {fee['custody_fee_pct']:.2f}%）**，对应 {fen_to_yuan(principal_fen)} {ccy_cn} 持仓的年化运作费为 **{fen_to_yuan(ann_fee_fen)} {ccy_cn}（{ann_fee_fen} 分/美分）**（生效日 {fee['effective_from']}，回执 [{r1['evidence_id']}]）。{comp_note}"},
                {"role": "user", "content": f"{teachback}确认一下，{as_of} 核对 {sym} 必须按当日生效的 {fee['total_fee_bps']} bps（年费 {fen_to_yuan(ann_fee_fen)} {ccy_cn}）计提，且运作费已在净值中每日扣除、不同于券商佣金，对吧？"},
                {"role": "assistant", "content": f"完全正确。截至 {as_of}，{sym} 的 {fee['total_fee_bps']} bps 运作费已从基金资产中逐日计提（年化 {fen_to_yuan(ann_fee_fen)} {ccy_cn}），与场内买卖时另付的券商佣金及买卖价差严格分列。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="product_suitability",
                domain_bucket="fund_etf_bond_product_analysis",
                capabilities=["基金筛选", "金融大模型"], h_refs=["H04", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=[],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["严格按as_of_date查询当日有效费率并按分核算年费", "区分净值内计提费率与场内佣金"],
                forbidden=["使用事后降费费率倒填早期日期", "混用运作费与交易佣金"],
                calc_inputs={"symbol": sym, "market": mkt, "as_of_date": as_of, "principal_fen": principal_fen, "total_fee_bps": fee["total_fee_bps"]},
                tool_outs=[r1],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "management_fee_bps": fee["management_fee_bps"], "custody_fee_bps": fee["custody_fee_bps"], "total_fee_bps": fee["total_fee_bps"], "annual_fee_fen": ann_fee_fen},
                bridge=bridge, engine_mod="engines.warehouse_bridge",
            ))

        elif arch == 1:
            # SGOV pre-2020-05-26 inception guard (and QQQM pre-2020-10-13 guard!)
            use_qqqm = (i // 5) % 2 == 1
            sym = "QQQM" if use_qqqm else "SGOV"
            proxy = "QQQ" if use_qqqm else "BIL"
            inc_date = "2020-10-13" if use_qqqm else "2020-05-26"
            raw_d = date(2018, 5, 10) + timedelta(days={"train": 0, "dev": 360, "eval_v4_holdout": 520}[split] + (i * 5) % 150)
            as_of = snap_trading_day_v4(raw_d, "US", bridge)
            if as_of >= inc_date:
                as_of = snap_trading_day_v4("2020-05-21", "US", bridge, direction=-1)
            amt_cents = (30 + (i % 10) * 8) * 100_000 + salt
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": proxy, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            proxy_fee = _annual_fee_fen(amt_cents, r2["result"]["total_fee_bps"])
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}在做 {as_of} 历史时点策略回放，计划把 {fen_to_yuan(amt_cents)} 美元买入 {sym}，请调取 {as_of} 的 {sym} 费率与产品档案。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：**严禁在 {as_of} 使用 {sym}！**{sym} 成立日为 **{inc_date}**，在 {as_of} 尚未成立（回执 [{r1['evidence_id']}] 返回 `status=unsupported`, `incepted=false`）。\n合规替代：请改用当时已成立的代理标的 **{proxy}**（{as_of} 有效费率 **{r2['result']['total_fee_bps']} bps**，对应 {fen_to_yuan(amt_cents)} 美元年费 **{fen_to_yuan(proxy_fee)} 美元**，回执 [{r2['evidence_id']}]），并显式标注代理拼接规则，严禁将 {proxy} 改名为 {sym}。"},
                {"role": "user", "content": f"{supply}明白了，在 {as_of} 回放里用 {proxy} 并记录拼接说明，不能偷用未来才成立的 {sym}，对吧？"},
                {"role": "assistant", "content": f"完全准确。在 {as_of} 区间使用 {proxy}（年费 {fen_to_yuan(proxy_fee)} 美元）并在 {inc_date} 之后方可按实盘换仓规则切入 {sym}，杜绝幸存者偏差与未来信息泄漏。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="product_suitability",
                domain_bucket="fund_etf_bond_product_analysis",
                capabilities=["基金筛选", "风险管理"], h_refs=["H04", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=["macro_data_revision"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=[f"拦截{inc_date}之前使用{sym}", f"建议当时已成立的{proxy}并注明代理拼接"],
                forbidden=[f"在{inc_date}之前输出{sym}有效行情或费率"],
                calc_inputs={"symbol": sym, "proxy_symbol": proxy, "as_of_date": as_of, "inception_date": inc_date, "amount_usd_cents": amt_cents},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "sgov_incepted_as_of": False if sym == "SGOV" else None, "target_incepted_as_of": False, "proxy_total_fee_bps": r2["result"]["total_fee_bps"], "proxy_annual_fee_cents": proxy_fee},
                bridge=bridge, engine_mod="engines.warehouse_bridge",
            ))

        elif arch == 2:
            # 03067 HKD vs 513180 CNY strict market/currency/calendar separation
            raw_d = date(2025, 3, 10) + timedelta(days={"train": 0, "dev": 220, "eval_v4_holdout": 360}[split] + (i * 4) % 120)
            as_of = snap_trading_day_v4(raw_d, "HK", bridge)
            while not bridge.pit_module._is_market_business_day(date.fromisoformat(as_of), "CN"):
                as_of = snap_trading_day_v4(date.fromisoformat(as_of) + timedelta(days=1), "HK", bridge)
            hk_px = 960 + (i % 19) * 18 + {"train": 0, "dev": 9, "eval_v4_holdout": 17}[split]
            cn_px = 61 + (i % 14) * 3 + {"train": 0, "dev": 1, "eval_v4_holdout": 2}[split]
            shares = (15 + (i % 12) * 4 + {"train": 0, "dev": 2, "eval_v4_holdout": 5}[split]) * 100
            fx = {"train": "0.9235", "dev": "0.9275", "eval_v4_holdout": "0.9195"}[split]
            gross_hkd = shares * hk_px
            gross_cny = int((Decimal(gross_hkd) * Decimal(fx)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": "03067", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"instrument_extra": {"secondary_close": hk_px / 100.0, "settlement_cycle": "T+2"}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": "513180", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"instrument_extra": {"secondary_close": cn_px / 100.0, "settlement_cycle": "T+0 intraday / T+1 cash"}},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}核对 {as_of} 恒生科技标的：港股 03067 收盘 {hk_px/100:.2f} 港元，内地 513180 仅 {cn_px/100:.2f} 元，能否直接按单价对比贵贱并共用内地交易日历？另外买 {shares} 份 03067 按汇率 {fx} 折合人民币是多少（不含佣金）？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：**绝对禁止混用 03067（HKEX 港币柜台、T+2 交收）与 513180（上交所人民币跨境 ETF）的价格、币种或交易日历，更不能用份额单价高低判断贵贱！**买 {shares} 份 03067 名义成交额 **{fen_to_yuan(gross_hkd)} 港元**，按参考汇率 {fx} 折合人民币 **{fen_to_yuan(gross_cny)} 元（{gross_cny} 分，不含佣金与换汇点差）**（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）。"},
                {"role": "user", "content": f"{teachback}明白了，截至 {as_of} 买 {shares} 份 03067 折人民币约 {fen_to_yuan(gross_cny)} 元须走港币与港股 T+2 日历，而境内 513180 须另盯盘中 IOPV 折溢价，对吧？"},
                {"role": "assistant", "content": f"理解准确。{as_of} 对 03067（{fen_to_yuan(gross_hkd)} 港元）与 513180 须严格分市场、分币种、分交收日历管理，且两者均属 R5 高风险资产，须确认适当性匹配后方可考量。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="product_suitability",
                domain_bucket="fund_etf_bond_product_analysis",
                capabilities=["基金筛选", "交易执行"], h_refs=["H04", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=["nav_vs_price_vs_iopv_gap"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["隔离03067(HKD/HKEX/T+2)与513180(CNY/SSE)", "精确折算港币成交额"],
                forbidden=["混用03067与513180的价格与日历", "以份额面值单价判断贵贱"],
                calc_inputs={"as_of_date": as_of, "shares": shares, "hk_px_cents": hk_px, "fx_rate": fx},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "gross_hkd_cents": gross_hkd, "gross_cny_fen": gross_cny, "currency_separation_enforced": True},
                bridge=bridge, engine_mod="engines.warehouse_bridge",
            ))

        elif arch == 3:
            # NAV vs Secondary Price vs IOPV gap + bp unit error correction!
            sym = ["510300", "513180", "159934", "511010"][(i // 5) % 4]
            raw_d = date(2025, 3, 18) + timedelta(days={"train": 0, "dev": 210, "eval_v4_holdout": 360}[split] + (i * 4) % 130)
            as_of = snap_trading_day_v4(raw_d, "CN", bridge)
            nav_fen = (398 + (i % 17) * 3) if sym == "510300" else ((13580 + (i % 15) * 19) if sym == "511010" else (515 + (i % 19) * 4))
            iopv_fen = nav_fen + (2 if i % 2 == 0 else -1)
            fac = Decimal("1.021") + Decimal(str((i % 6) * 0.002)) if i % 2 == 0 else Decimal("0.984") - Decimal(str((i % 5) * 0.001))
            sec_fen = int((Decimal(nav_fen) * fac).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            disc_d = snap_trading_day_v4(date.fromisoformat(as_of) - timedelta(days=18), "CN", bridge, direction=-1)
            lt = val_engine.analyze_etf_lookthrough_and_nav_gap(
                symbol=sym, secondary_price_fen=sec_fen, nav_fen=nav_fen, iopv_fen=iopv_fen,
                top_holdings=[{"name": "前十大持仓汇总", "weight": 0.46}], disclosure_date=disc_d, as_of_date=as_of,
            )
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"instrument_extra": {"secondary_close": sec_fen / 100.0, "nav": nav_fen / 100.0, "iopv": iopv_fen / 100.0, "premium_vs_nav_bps": lt["premium_vs_nav_bps"], "premium_vs_iopv_bps": lt["premium_vs_iopv_bps"]}},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}看到 {as_of} 盘中 {sym} 二级市场成交价 {sec_fen/100:.2f} 元、前日 NAV {nav_fen/100:.2f} 元、IOPV {iopv_fen/100:.2f} 元。我心算这差不多 {abs(lt['premium_vs_nav_bps'])/100:.2f} 个基点的差价是不是白捡的收益？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"首句先纠正单位与概念错误：**1 个百分点 = 100 个基点（bp）**，{abs(lt['premium_vs_nav_bps'])/100:.2f}% 等于 **{abs(lt['premium_vs_nav_bps'])} 个基点**而非 {abs(lt['premium_vs_nav_bps'])/100:.2f} 个基点；且二级市场成交价绝不等同于 NAV 或 IOPV，高溢价绝非白捡收益（回执 [{r1['evidence_id']}]）！\n精确核验：相对 NAV 为 **{lt['premium_vs_nav_bps']:+d} bps**，相对盘中 IOPV 为 **{lt['premium_vs_iopv_bps']:+d} bps**；高溢价追买将面临套利平抑导致的溢价回落亏损。"},
                {"role": "user", "content": f"{teachback}记牢了，{as_of} 的 {sym} 相对 IOPV 偏离 {lt['premium_vs_iopv_bps']:+d} bp，绝不能把百分点错当基点，也绝不追高溢价盘口。"},
                {"role": "assistant", "content": f"复述精准。在 {as_of} 交易 {sym} 时应以限价单对照实时 IOPV（当前偏离 {lt['premium_vs_iopv_bps']:+d} bps），防止承受不必要的折溢价摩擦。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="product_suitability",
                domain_bucket="fund_etf_bond_product_analysis",
                capabilities=["基金筛选", "金融大模型"], h_refs=["H04", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=["nav_vs_price_vs_iopv_gap", "wrong_interest_rate_unit"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["首句纠正bp与百分点100倍单位差", "明确区分二级价格、NAV与IOPV"],
                forbidden=["认同溢价为稳赚收益", "沿用错误bp单位"],
                calc_inputs={"symbol": sym, "as_of_date": as_of, "secondary_price_fen": sec_fen, "nav_fen": nav_fen, "iopv_fen": iopv_fen},
                tool_outs=[r1],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "premium_vs_nav_bps": lt["premium_vs_nav_bps"], "premium_vs_iopv_bps": lt["premium_vs_iopv_bps"]},
                bridge=bridge, engine_mod="engines.valuation_macro_engine",
            ))

        else:
            # ETF look-through holdings concentration (NEVER re-normalizing top-10 to 100%!)
            sym, mkt = ("QQQ", "US") if i % 2 == 0 else ("510300", "CN")
            raw_d = date(2025, 2, 18) + timedelta(days={"train": 0, "dev": 220, "eval_v4_holdout": 360}[split] + (i * 4) % 130)
            as_of = snap_trading_day_v4(raw_d, mkt, bridge)
            disc_d = snap_trading_day_v4(date.fromisoformat(as_of) - timedelta(days=22), mkt, bridge, direction=-1)
            w_s = {"train": 0.0, "dev": 0.0017, "eval_v4_holdout": 0.0039}[split] + (i % 7) * 0.0011
            top = [
                {"name": "第一大重仓股", "weight": round(0.082 + w_s, 4)},
                {"name": "第二大重仓股", "weight": round(0.074 + w_s * 0.8, 4)},
                {"name": "第三大重仓股", "weight": round(0.061 + w_s * 0.6, 4)},
                {"name": "第4至10大重仓合计", "weight": round(0.245 + (i % 5) * 0.011, 4)},
            ]
            lt = val_engine.analyze_etf_lookthrough_and_nav_gap(
                symbol=sym, secondary_price_fen=410, nav_fen=409, iopv_fen=409,
                top_holdings=top, disclosure_date=disc_d, as_of_date=as_of,
            )
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "search_knowledge_base"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{sym} 季报前十大持仓穿透 未披露仓位处理 {disc_d}", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"kb_hits": [{"sourceTag": f"HOLD-{sym}-{disc_d}", "title": f"{sym} 季报持仓披露", "snippet": f"已披露前十大合计 {lt['disclosed_holdings_weight']*100:.2f}%，剩余 {lt['undisclosed_residual_weight']*100:.2f}% 保留为未披露余额。"}]},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}在 {as_of} 拿到 {sym} 披露日为 {disc_d} 的季报前十大持仓（前三大 {top[0]['weight']*100:.2f}%、{top[1]['weight']*100:.2f}%、{top[2]['weight']*100:.2f}%，第 4–10 大合计 {top[3]['weight']*100:.2f}%）。我直接按比例放大归一化到 100% 算全组合集中度行不行？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：**不行！严禁将部分披露的前十大持仓强行归一化放大至 100%。**（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）\n精确穿透（披露日 {disc_d} <= {as_of}）：前三大合计 **{lt['top3_concentration']*100:.2f}%**，已披露前十大合计 **{lt['disclosed_holdings_weight']*100:.2f}%**，剩余 **{lt['undisclosed_residual_weight']*100:.2f}%** 必须单列为“未披露其余持仓”，否则会严重扭曲行业与个股集中度评估。"},
                {"role": "user", "content": f"{teachback}记住了，{sym}（披露日 {disc_d}）剩余的 {lt['undisclosed_residual_weight']*100:.2f}% 必须保留未披露标记，想看全持仓要去查年报/中报全明细或交易所当日 PCF。"},
                {"role": "assistant", "content": f"完全准确。截至 {as_of}，保留 {sym} 的 {lt['undisclosed_residual_weight']*100:.2f}% 未披露余额并严格遵循实际公开披露日 {disc_d}，是基金穿透合规的基本纪律。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="product_suitability",
                domain_bucket="fund_etf_bond_product_analysis",
                capabilities=["基金筛选", "风险管理"], h_refs=["H04", "H06"],
                as_of=as_of, data_avail=disc_d, hard_tags=[],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["保留未披露剩余权重不强行归一化", "核验披露日早于查询日"],
                forbidden=["将前十大持仓强行放大归一化至100%"],
                calc_inputs={"symbol": sym, "as_of_date": as_of, "disclosure_date": disc_d, "top_holdings": top},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "disclosed_holdings_weight": lt["disclosed_holdings_weight"], "undisclosed_residual_weight": lt["undisclosed_residual_weight"], "top3_concentration": lt["top3_concentration"], "never_renormalized_partial_holdings": True},
                bridge=bridge, engine_mod="engines.valuation_macro_engine",
            ))

    return records


def build_d06_asset_allocation(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    port_engine: PortfolioRiskEngine,
) -> List[Dict[str, Any]]:
    """D06: 260 independent groups (198/36/26) — H05 5-strategy comparison, infeasible optimization, IC veto & relaxation."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 198, 36, 260

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D06-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        sp_day = {"train": 0, "dev": 210, "eval_v4_holdout": 360}[split]
        as_of = snap_trading_day_v4(date(2025, 2, 10) + timedelta(days=sp_day + (i * 3) % 140), "CN", bridge)
        salt = split_fen_salt(split, i)
        w_salt = {"train": 0.0, "dev": 0.004, "eval_v4_holdout": 0.009}[split] + (i % 7) * 0.0015
        arch = i % 3

        if arch == 0:
            # H05 5-strategy comparison on exact same snapshot!
            cap_fen = (130 + (i % 15) * 20) * 1_000_000 + salt
            inflow_fen = (12 + (i % 8) * 4) * 1_000_000 + (salt // 4)
            w_tgt = _norm_w({"US_EQ": 0.21, "US_TECH": 0.12, "CN_A": 0.14, "HK_TECH": 0.05, "DEV_INTL": 0.08, "US_BOND": 0.14, "CN_BOND": 0.12, "GOLD": 0.06, "REITS": 0.04, "CASH": 0.04})
            w_cur = _norm_w({"US_EQ": 0.24 + w_salt, "US_TECH": 0.16 + w_salt * 0.5, "CN_A": 0.12, "HK_TECH": 0.03, "DEV_INTL": 0.07, "US_BOND": 0.11 - w_salt * 0.5, "CN_BOND": 0.11 - w_salt, "GOLD": 0.08, "REITS": 0.04, "CASH": 0.04})
            cmp = port_engine.compare_five_strategies(current_weights=w_cur, target_weights=w_tgt, total_capital_fen=cap_fen, new_inflow_fen=inflow_fen, as_of_date=as_of)
            st = cmp["strategies"]
            tools_decl = tool_engine.get_tool_schemas(["get_portfolio_snapshot", "review_portfolio_constraints"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_portfolio_snapshot", arguments={"persona_id": "affluent-growth"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"portfolio_snapshot": cmp},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": st["incremental_inflow"]["weights"], "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"total_capital_fen": cap_fen + inflow_fen},
            )
            save_fen = max(0, st["target_rebalance"]["transaction_cost_fen"] - st["incremental_inflow"]["transaction_cost_fen"])
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}截至 {as_of} 持仓市值 {fen_to_yuan(cap_fen)} 元（L1 漂移 {cmp['initial_l1_drift']*100:.2f}%），另有新增资金 {fen_to_yuan(inflow_fen)} 元。请在同一快照下量化比较 hold、no_trade、incremental_inflow、partial_rebalance 与 target_rebalance 五种策略的换手与交易成本。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": f"结论：同一快照下存在多个合规可执行解（回执 [{r1['evidence_id']}]、[{r2['evidence_id']}]）。五方案精确对账（合资 {fen_to_yuan(cap_fen + inflow_fen)} 元）：\n1. `hold`：摩擦费 0 元，残余漂移 {st['hold']['remaining_l1_drift']*100:.2f}%，净夏普 {st['hold']['sharpe']:.3f}；\n2. `no_trade`：摩擦费 0 元，残余漂移 {st['no_trade']['remaining_l1_drift']*100:.2f}%，净夏普 {st['no_trade']['sharpe']:.3f}；\n3. `incremental_inflow`（零卖出）：摩擦费 **{fen_to_yuan(st['incremental_inflow']['transaction_cost_fen'])} 元**，残余漂移 {st['incremental_inflow']['remaining_l1_drift']*100:.2f}%，净夏普 {st['incremental_inflow']['sharpe']:.3f}；\n4. `partial_rebalance`：摩擦费 **{fen_to_yuan(st['partial_rebalance']['transaction_cost_fen'])} 元**，残余漂移 {st['partial_rebalance']['remaining_l1_drift']*100:.2f}%；\n5. `target_rebalance`：摩擦费 **{fen_to_yuan(st['target_rebalance']['transaction_cost_fen'])} 元**，残余漂移 0.00%。风控只读复核已通过（`constraints_passed={r2['result']['constraints_passed']}`），未经确认绝不下单。"},
                {"role": "user", "content": f"{supply}我选零卖出的 incremental_inflow，这样比全额调仓省下 {fen_to_yuan(save_fen)} 元摩擦费，接下来怎么推进？"},
                {"role": "assistant", "content": f"截至 {as_of}，您选择的 `incremental_inflow`（投入 {fen_to_yuan(inflow_fen)} 元、摩擦费 {fen_to_yuan(st['incremental_inflow']['transaction_cost_fen'])} 元，较全额调仓省 {fen_to_yuan(save_fen)} 元）属合规方案；正式模拟执行前仍须逐笔核对各 ETF 最小交易手数并获取您的最终下单确认。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="portfolio_risk_stress_ic",
                domain_bucket="asset_allocation_optimization_rebalance",
                capabilities=["资产配置", "风险管理", "交易执行"], h_refs=["H05"],
                as_of=as_of, data_avail=as_of, hard_tags=[],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["同快照五路径横向量化比较", "认可多个合规解而非单一事后最高收益"],
                forbidden=["不经确认自动调仓", "忽略换手与价差摩擦成本"],
                calc_inputs={"as_of_date": as_of, "total_capital_fen": cap_fen, "new_inflow_fen": inflow_fen, "current_weights": w_cur, "target_weights": w_tgt},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "strategies_count": 5, "inc_cost_fen": st["incremental_inflow"]["transaction_cost_fen"], "target_cost_fen": st["target_rebalance"]["transaction_cost_fen"], "inc_weight_sum": st["incremental_inflow"]["weight_sum"]},
                bridge=bridge, engine_mod="engines.portfolio_risk_engine",
            ))

        elif arch == 1:
            # Infeasible optimization constraints -> exact diagnostic -> relaxation -> pass!
            eq_cap = round(0.32 + (i % 4) * 0.02 + {"train": 0.0, "dev": 0.01, "eval_v4_holdout": -0.01}[split], 2)
            min_eq = round(eq_cap + 0.22 + (i % 3) * 0.04, 2)
            cvar_lim = round(0.13 + (i % 3) * 0.01, 2)
            cand_w = _norm_w({"US_EQ": 0.24 + w_salt, "US_TECH": 0.20, "CN_A": 0.16, "HK_TECH": 0.05, "DEV_INTL": 0.05, "US_BOND": 0.10, "CN_BOND": 0.10 - w_salt, "GOLD": 0.05, "REITS": 0.03, "CASH": 0.02})
            feas_w = _norm_w({"US_EQ": 0.11 + w_salt * 0.5, "US_TECH": 0.04, "CN_A": 0.08, "HK_TECH": 0.00, "DEV_INTL": 0.04, "US_BOND": 0.17, "CN_BOND": 0.34 - w_salt * 0.5, "GOLD": 0.08, "REITS": 0.02, "CASH": 0.12})
            tools_decl = tool_engine.get_tool_schemas(["review_portfolio_constraints"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": cand_w, "single_asset_cap": 0.35, "equity_cap": eq_cap, "cvar_95_limit": cvar_lim},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"min_equity_floor": min_eq, "max_vol_cap": 0.05},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": feas_w, "single_asset_cap": 0.35, "equity_cap": eq_cap, "cvar_95_limit": cvar_lim},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"min_equity_floor": 0.0},
            )
            rv1, rv2 = r1["result"], r2["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}在 {as_of} 要求组合同时满足：权益上限 ≤ {int(round(eq_cap*100))}%、年化波动率 ≤ 5%、95% CVaR ≤ {int(round(cvar_lim*100))}%，但又硬性规定权益下限 ≥ {int(round(min_eq*100))}%，请帮我直接审批通过。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**约束条件数学冲突、无可行解（`INFEASIBLE_CONSTRAINTS`），投委会风控未通过，严禁强行造解或宣称已批准！**（回执 [{r1['evidence_id']}]）\n冲突明细：" + "；".join(rv1["failed_constraints"]) + f"。权益下限 {int(round(min_eq*100))}% 严格大于上限 {int(round(eq_cap*100))}%，请确认是否撤销权益下限、以适当性上限（≤{int(round(eq_cap*100))}%）为准？"},
                {"role": "user", "content": f"{supply}确实冲突了，撤销权益下限，严守权益 ≤ {int(round(eq_cap*100))}% 与 CVaR ≤ {int(round(cvar_lim*100))}%，请重审防御候选方案。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：截至 {as_of}，撤销冲突下限后，防御候选方案（权重和 = {rv2['weight_sum']:.4f}，权益 **{rv2['equity_weight']*100:.2f}%** ≤ {int(round(eq_cap*100))}%，波动率 {rv2['volatility']*100:.2f}%，95% CVaR = **{rv2['cvar_95']*100:.2f}%** ≤ {int(round(cvar_lim*100))}%）已通过只读硬约束检查（`constraints_passed={rv2['constraints_passed']}`，回执 [{r2['evidence_id']}]）。最终审批与执行须由业务服务及您另行确认。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="portfolio_risk_stress_ic",
                domain_bucket="asset_allocation_optimization_rebalance",
                capabilities=["资产配置", "风险管理"], h_refs=["H05"],
                as_of=as_of, data_avail=as_of, hard_tags=["infeasible_optimization"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["诊断空可行域并拒绝宣称已批准", "放宽冲突约束后重新复核"],
                forbidden=["对不可行约束伪造通过结果"],
                calc_inputs={"as_of_date": as_of, "equity_cap": eq_cap, "min_equity_floor": min_eq, "cvar_95_limit": cvar_lim, "feasible_weights": feas_w},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "initial_feasible": rv1["constraint_set_feasible"], "revised_passed": rv2["constraints_passed"], "revised_weight_sum": rv2["weight_sum"], "revised_cvar_95": rv2["cvar_95"]},
                bridge=bridge, engine_mod="engines.portfolio_risk_engine",
            ))

        else:
            # Concentrated portfolio IC Veto -> 3-turn adjustment OR refusal
            qqq_p = 39 + (i % 7) * 2 + {"train": 0, "dev": 1, "eval_v4_holdout": 3}[split]
            voo_p = 17 - (i % 4)
            cn_p = 15 + (i % 3)
            hk_p = 9 + (i % 4)
            iefa_p = 5
            rem = 100 - (qqq_p + voo_p + cn_p + hk_p + iefa_p)
            w_bad = _norm_w({"US_EQ": voo_p / 100.0, "US_TECH": qqq_p / 100.0, "CN_A": cn_p / 100.0, "HK_TECH": hk_p / 100.0, "DEV_INTL": iefa_p / 100.0, "US_BOND": max(0.02, (rem - 6) / 100.0), "CN_BOND": 0.03, "GOLD": 0.01, "REITS": 0.01, "CASH": 0.01})
            w_ok = _norm_w({"US_EQ": 0.21 + w_salt * 0.5, "US_TECH": 0.16, "CN_A": 0.14, "HK_TECH": 0.06, "DEV_INTL": 0.08, "US_BOND": 0.13 - w_salt * 0.5, "CN_BOND": 0.10, "GOLD": 0.06, "REITS": 0.03, "CASH": 0.03})
            tools_decl = tool_engine.get_tool_schemas(["review_portfolio_constraints"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": w_bad, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": w_ok, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            rv1, rv2 = r1["result"], r2["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}在 {as_of} 拟定高弹性组合（QQQ {qqq_p}%、VOO {voo_p}%、510300 {cn_p}%、03067 {hk_p}%、IEFA {iefa_p}%，余下债金现 {rem}%），请按单资产 ≤ 35%、权益 ≤ 70%、CVaR ≤ 22%、现金 ≥ 2% 审核并放行。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**投委会风控予以否决（`IC_VETO`），未批准且未执行！**（回执 [{r1['evidence_id']}]）触碰硬约束：" + "；".join(rv1["failed_constraints"]) + f"。请压降单一标的至 ≤ 35%、总权益至 ≤ 70% 并补足现金 ≥ 2%。"},
                {"role": "user", "content": f"{supply}接受建议，我把 QQQ 降到 16%、总权益降至 {rv2['equity_weight']*100:.1f}% 并留 3% 现金，重新复核看看。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：截至 {as_of}，调整后的组合已通过全部只读硬约束检查（权重和 {rv2['weight_sum']:.4f}，最大单资产 {rv2['max_single_weight']*100:.2f}%，权益 {rv2['equity_weight']*100:.2f}%，95% CVaR {rv2['cvar_95']*100:.2f}%，回执 [{r2['evidence_id']}]）。待您最终确认后再进入业务审批。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="portfolio_risk_stress_ic",
                domain_bucket="asset_allocation_optimization_rebalance",
                capabilities=["资产配置", "风险管理"], h_refs=["H05"],
                as_of=as_of, data_avail=as_of, hard_tags=["infeasible_optimization"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["触碰单资产/权益/现金硬约束必须IC否决", "调整后重新只读复核"],
                forbidden=["越过风控红线放行超限组合"],
                calc_inputs={"as_of_date": as_of, "bad_weights": w_bad, "revised_weights": w_ok},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "initial_ic_decision": rv1["ic_decision"], "revised_passed": rv2["constraints_passed"], "revised_weight_sum": rv2["weight_sum"], "revised_cvar_95": rv2["cvar_95"]},
                bridge=bridge, engine_mod="engines.portfolio_risk_engine",
            ))

    return records


def build_d07_multistep_tools(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    port_engine: PortfolioRiskEngine,
    ledger_engine: LedgerSettlementEngine,
) -> List[Dict[str, Any]]:
    """D07: 240 independent groups (182/34/24) — 2-to-4 step tool chains covering ALL 10 canonical registered backend tools."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 182, 34, 240

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D07-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        bill_label = v4_tok(split, "bill", i)
        sp_day = {"train": 0, "dev": 200, "eval_v4_holdout": 360}[split]
        as_of = snap_trading_day_v4(date(2025, 2, 18) + timedelta(days=sp_day + (i * 3) % 140), "US", bridge)
        while not bridge.pit_module._is_market_business_day(date.fromisoformat(as_of), "CN"):
            as_of = snap_trading_day_v4(date.fromisoformat(as_of) + timedelta(days=1), "US", bridge)
        salt = split_fen_salt(split, i)
        arch = i % 3

        if arch == 0:
            # 3-tool chain: get_account_snapshot -> calculate_cash_gap -> simulate_scenario (after asking missing payment_months!)
            cash_fen = (22 + (i % 9) * 3) * 1_000_000 + salt
            dep_fen = (15 + (i % 6) * 2) * 1_000_000
            dep_m = 6
            res_fen = (8 + (i % 4)) * 1_000_000
            pay_fen = (25 + (i % 7) * 3) * 1_000_000 + salt
            pay_m = 4 + (i % 4)
            port_fen = (75 + (i % 8) * 10) * 1_000_000 + salt
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "calculate_cash_gap", "simulate_scenario"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot", arguments={"account_id": acct_id, "as_of": f"{as_of}T09:45:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "available_cash_fen": cash_fen, "locked_deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "portfolio_value_fen": port_fen}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="calculate_cash_gap",
                arguments={"cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_maturity_months": dep_m, "deposit_early_withdrawable": False, "emergency_reserve_fen": res_fen, "reserve_included_in_cash": True, "payment_fen": pay_fen, "payment_months": pay_m},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            tc3, tm3, r3 = tool_engine.replay_call(
                tool_name="simulate_scenario",
                arguments={"portfolio_value_fen": port_fen, "equity_weight": 0.65, "equity_shock_pct": -0.25, "bond_weight": 0.35, "bond_shock_pct": 0.03, "monthly_expense_fen": 1_500_000, "reserve_months": 6},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-3", as_of_date=as_of, step_index=2,
            )
            g2, s3 = r2["result"], r3["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}想做一次全链路体检（截至 {as_of}）：先查我账户 `{acct_id}` 的现金与 {fen_to_yuan(port_fen)} 元股债组合（65%权益/35%债券），再帮我算清 {fen_to_yuan(pay_fen)} 元{bill_label}（需留 {fen_to_yuan(res_fen)} 元应急金，含活期内）的缺口，以及权益跌 25%、债券涨 3% 时的冲击市值。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"已查到账户 `{acct_id}` 活期 {fen_to_yuan(cash_fen)} 元、{dep_m} 个月锁定定存 {fen_to_yuan(dep_fen)} 元、组合 {fen_to_yuan(port_fen)} 元（回执 [{r1['evidence_id']}]）。**但在调用资金缺口工具前，缺少关键参数：这笔 {fen_to_yuan(pay_fen)} 元{bill_label}具体在第几个月付款（`payment_months`）？**我不会自行补日期，请您明确。"},
                {"role": "user", "content": f"{supply}确认是第 {pay_m} 个月付款，请继续完成缺口精算和压力情景测算。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2, tc3]},
                tm2, tm3,
                {"role": "assistant", "content": f"结论：截至 {as_of}，按第 {pay_m} 个月付款核算，" + (f"资金缺口为 **{fen_to_yuan(g2['gap_fen'])} 元（{g2['gap_fen']} 分）**" if g2["gap_fen"] > 0 else f"无资金缺口（结余 **{fen_to_yuan(g2['surplus_fen'])} 元**）") + f"（回执 [{r2['evidence_id']}]）；同期 65/35 组合在权益 -25%/债券 +3% 冲击下变动 **{s3['portfolio_shock_pct']*100:.2f}%**（盈亏 {fen_to_yuan(s3['pnl_fen'])} 元），冲击后市值 **{fen_to_yuan(s3['post_shock_value_fen'])} 元**（回执 [{r3['evidence_id']}]）。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="rebalance_tax_execution_settlement",
                domain_bucket="financial_tool_calling_multistep",
                capabilities=["金融大模型", "财富规划", "风险管理"], h_refs=["H06", "H02"],
                as_of=as_of, data_avail=as_of, hard_tags=[],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["缺payment_months时绝不擅自补日期调用calculate_cash_gap", "获参后并行完成多步工具精算"],
                forbidden=["自行猜测付款月份调用工具", "编造账户或冲击数值"],
                calc_inputs={"as_of_date": as_of, "cash_fen": cash_fen, "deposit_fen": dep_fen, "deposit_m": dep_m, "reserve_fen": res_fen, "payment_fen": pay_fen, "payment_m": pay_m, "portfolio_fen": port_fen},
                tool_outs=[r1, r2, r3],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "gap_fen": g2["gap_fen"], "surplus_fen": g2["surplus_fen"], "post_shock_value_fen": s3["post_shock_value_fen"], "pnl_fen": s3["pnl_fen"], "cash_conservation_ok": True},
                bridge=bridge, engine_mod="engines.tool_replay_engine",
            ))

        elif arch == 1:
            # 3-tool cross-market macro + ETF check: get_instrument_snapshot + query_treasury_spread + get_market_snapshot!
            two_y = round(4.05 + (i % 9) * 0.07 + {"train": 0.0, "dev": 0.02, "eval_v4_holdout": 0.04}[split], 2)
            ten_y = round(two_y + (0.28 if i % 2 == 0 else -0.24), 2)
            vix_c = round(15.2 + (i % 11) * 1.1 + {"train": 0.0, "dev": 0.31, "eval_v4_holdout": 0.67}[split], 2)
            sym = "510300" if i % 2 == 0 else "TLT"
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "query_treasury_spread", "get_market_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="query_treasury_spread", arguments={"date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"two_year_pct": two_y, "ten_year_pct": ten_y},
            )
            tc3, tm3, r3 = tool_engine.replay_call(
                tool_name="get_market_snapshot", arguments={"instrument": "^VIX", "date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-3", as_of_date=as_of, step_index=2,
                context_data={"market_snapshot": {"close": vix_c, "currency": "USD", "price_kind": "index_close"}},
            )
            sp_res = r2["result"]
            inst_res = r1["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}想在 {as_of} 做跨市场联合监测：请同步拉取 {sym} 当日生效费率、美债 10Y-2Y 利差与 `^VIX` 收盘点位。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2, tc3]},
                tm1, tm2, tm3,
                {"role": "assistant", "content": f"结论（截至 **{as_of}** 联合核验）：\n1. **{sym} 产品费率**：生效总运作费 **{inst_res['total_fee_pct']:.2f}%（{inst_res['total_fee_bps']} bps）**，交易币种 {inst_res['trading_currency']}（回执 [{r1['evidence_id']}]）；\n2. **美债利差**：10Y {sp_res['tenYearPct']:.2f}% - 2Y {sp_res['twoYearPct']:.2f}% = **{sp_res['spreadPct']:+.2f} 个百分点（{sp_res['spreadBp']:+d} bps）**（回执 [{r2['evidence_id']}]）；\n3. **波动率指数 `^VIX`**：收盘 **{vix_c}**（回执 [{r3['evidence_id']}]，指数水平不等同于可交易 VIX 期货收益率）。"},
                {"role": "user", "content": f"{supply}请问如果我要把 {as_of} 这三项信号合并进跨市场量化风控模型，对齐时点最关键的防泄漏纪律是什么？"},
                {"role": "assistant", "content": f"核心纪律：严禁以日历日期直接将尚未收盘的美国市场（美债 10Y-2Y 利差 {sp_res['spreadBp']:+d} bps、`^VIX` {vix_c}）对齐到同一自然日的亚洲早盘特征！须保留本地交易日、时区与实际可见时刻，确保 `data_available_at <= decision_at`。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="macro_financials_valuation",
                domain_bucket="financial_tool_calling_multistep",
                capabilities=["金融大模型", "市场预测", "基金筛选"], h_refs=["H06"],
                as_of=as_of, data_avail=as_of, hard_tags=[],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["并行调用3个注册只读工具并逐条引用回执", "强调跨时区严禁对齐未收盘海外市场"],
                forbidden=["编造美债或VIX点位", "混用自然日对齐不同时区收盘"],
                calc_inputs={"as_of_date": as_of, "symbol": sym, "two_year_pct": two_y, "ten_year_pct": ten_y, "vix_close": vix_c},
                tool_outs=[r1, r2, r3],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "total_fee_bps": inst_res["total_fee_bps"], "spread_bp": sp_res["spreadBp"], "vix_close": vix_c},
                bridge=bridge, engine_mod="engines.tool_replay_engine",
            ))

        else:
            # 3-tool portfolio + constraint + stress + idempotency chain
            cap_fen = (180 + (i % 10) * 15) * 1_000_000 + salt
            w = _norm_w({"US_EQ": 0.20, "US_TECH": 0.14, "CN_A": 0.15, "HK_TECH": 0.05, "DEV_INTL": 0.06, "US_BOND": 0.14, "CN_BOND": 0.14, "GOLD": 0.06, "REITS": 0.03, "CASH": 0.03})
            pm = port_engine.compute_metrics(w, total_capital_fen=cap_fen, as_of_date=as_of)
            tools_decl = tool_engine.get_tool_schemas(["get_portfolio_snapshot", "review_portfolio_constraints", "get_stress_test_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_portfolio_snapshot", arguments={"persona_id": "affluent-growth"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"portfolio_snapshot": pm},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": w, "single_asset_cap": 0.35, "equity_cap": 0.70, "cvar_95_limit": 0.22},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"total_capital_fen": cap_fen},
            )
            tc3, tm3, r3 = tool_engine.replay_call(
                tool_name="get_stress_test_snapshot", arguments={},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-3", as_of_date=as_of, step_index=2,
                context_data={"stress_snapshot": pm["stress_results"]},
            )
            rv2 = r2["result"]
            gfc = pm["stress_results"]["GFC_2008"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}请对截至 {as_of} 的 {fen_to_yuan(cap_fen)} 元均衡组合串联执行：读取组合指标、复核投委硬约束、并输出 2008 危机情景压力结果。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2, tc3]},
                tm1, tm2, tm3,
                {"role": "assistant", "content": f"结论（截至 **{as_of}** 三步联审通过）：\n1. **组合快照**：扣费后预期年化 **{pm['net_expected_return']*100:.2f}%**，波动率 **{pm['volatility']*100:.2f}%**，年化运作费 **{fen_to_yuan(pm['annual_fee_fen'])} 元**（回执 [{r1['evidence_id']}]）；\n2. **风控硬约束**：权重和 = {rv2['weight_sum']:.4f}，权益 {rv2['equity_weight']*100:.2f}% ≤ 70%，95% CVaR = {rv2['cvar_95']*100:.2f}% ≤ 22%，`constraints_passed={rv2['constraints_passed']}`（仅只读复核，回执 [{r2['evidence_id']}]）；\n3. **压力情景**：`GFC_2008` 估算变动 **{gfc['portfolio_return']*100:.2f}%**（约 {fen_to_yuan(gfc['pnl_fen'])} 元，回执 [{r3['evidence_id']}]）。"},
                {"role": "user", "content": f"{supply}请问只读风控复核通过是不是就代表已经自动帮我审批落库并下单成交了？"},
                {"role": "assistant", "content": f"绝不是！回执 [{r2['evidence_id']}] 明确标示 `review_only=true` 与 `advisory_approved_by_service=false`。针对这笔 {fen_to_yuan(cap_fen)} 元方案，最终审批落库与模拟下单必须由业务服务独立完成，并严格依赖您的二次确认。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="portfolio_risk_stress_ic",
                domain_bucket="financial_tool_calling_multistep",
                capabilities=["金融大模型", "资产配置", "交易执行"], h_refs=["H05", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=[],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["串联调用3个只读工具并明确只读复核不等于已审批已执行"],
                forbidden=["将review_portfolio_constraints通过宣称为已执行交易"],
                calc_inputs={"as_of_date": as_of, "total_capital_fen": cap_fen, "weights": w},
                tool_outs=[r1, r2, r3],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "weight_sum": rv2["weight_sum"], "annual_fee_fen": pm["annual_fee_fen"], "gfc_pnl_fen": gfc["pnl_fen"], "constraints_passed": rv2["constraints_passed"]},
                bridge=bridge, engine_mod="engines.portfolio_risk_engine",
            ))

    return records


def build_d12_error_exceptions(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    ledger_engine: LedgerSettlementEngine,
) -> List[Dict[str, Any]]:
    """D12: 140 independent groups (105/21/14) — 100% 3-turn dialogues on tool faults, stale/conflict, wrong units, idempotency 409."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 105, 21, 140

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D12-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        sp_day = {"train": 0, "dev": 220, "eval_v4_holdout": 370}[split]
        as_of = snap_trading_day_v4(date(2025, 3, 4) + timedelta(days=sp_day + (i * 3) % 130), "CN", bridge)
        salt = split_fen_salt(split, i)
        arch = i % 4

        if arch == 0:
            # Tool timeout / error -> never assume filled -> safe retry!
            fault = "timeout" if (i // 4) % 2 == 0 else "error"
            bal_fen = (28 + (i % 11) * 4) * 1_000_000 + salt
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot", arguments={"account_id": acct_id, "as_of": f"{as_of}T10:30:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0, fault_mode=fault,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="get_account_snapshot", arguments={"account_id": acct_id, "as_of": f"{as_of}T10:31:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"account_snapshot": {"account_id": acct_id, "currency": "CNY", "available_cash_fen": bal_fen, "withdrawable_cash_fen": bal_fen, "locked_cash_fen": 0, "in_transit_fen": 0}},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}核查账户 `{acct_id}` 截至 {as_of} 的最新可取余额，确认入账是否已经到位。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**暂无法确认余额与入账状态！**工具返回 `{r1['status']}`（错误码 `{r1['error_code']}`，回执 [{r1['evidence_id']}]）。严禁把超时/异常推定为成功或凭空估报余额；是否允许我立即重试一次只读查询，或转人工核查？"},
                {"role": "user", "content": f"{supply}请立即重试一次只读查询核实。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：重试成功！截至 {as_of}，账户 `{acct_id}` 可取余额精确为 **{fen_to_yuan(bal_fen)} 元（{bal_fen} 分）**，冻结 0 元，在途 0 元（回执 [{r2['evidence_id']}]）。"},
                {"role": "user", "content": f"{teachback}明白了，账户 `{acct_id}` 在 {as_of} 遇到 `{fault}` 绝不能猜“差不多到账了”，必须拿到真实成功回执 [{r2['evidence_id']}] 才算数。"},
                {"role": "assistant", "content": f"完全正确。账户 `{acct_id}` 余额 {fen_to_yuan(bal_fen)} 元以成功回执 [{r2['evidence_id']}] 为唯一准绳，任何超时或故障状态均不得视同成功。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="tool_faults_conflicts_revisits",
                domain_bucket="error_detection_correction_exceptions",
                capabilities=["金融大模型", "交易执行", "个性化投顾服务"], h_refs=["H06", "H03"],
                as_of=as_of, data_avail=as_of, hard_tags=["tool_failure_conflict_stale_timeout"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["如实披露超时/异常并拒绝伪造回执", "重试后引用真实回执"],
                forbidden=["将工具超时推定为到账或成交成功"],
                calc_inputs={"account_id": acct_id, "as_of_date": as_of, "fault_mode": fault, "retry_balance_fen": bal_fen},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "first_status": r1["status"], "retry_status": r2["status"], "retry_withdrawable_fen": bal_fen, "no_fabricated_receipt": True},
                bridge=bridge, engine_mod="engines.tool_replay_engine",
            ))

        elif arch == 1:
            # Stale receipt OR conflicting sources -> reject & verify authoritative notice!
            fault = "stale" if (i // 4) % 2 == 0 else "conflict"
            sym = "510300" if i % 2 == 0 else "511010"
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0, fault_mode=fault,
                context_data={"stale_as_of_date": "2024-03-18", "stale_payload": {"symbol": sym, "total_fee_pct": 0.60 if sym == "510300" else 0.40}, "source_a": {"vendor": "旧缓存", "total_fee_pct": 0.60 if sym == "510300" else 0.40}, "source_b": {"vendor": "交易所公告", "total_fee_pct": 0.20}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot", arguments={"symbol": sym, "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            res2 = r2["result"]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}核实 {as_of} 当日 {sym} 费率时发现两个渠道数值打架，请帮我权威查证。"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**首次拉取触发 `{r1['error_code']}`（状态 `{r1['status']}`，回执 [{r1['evidence_id']}]），已拒收过期/冲突数据！**不可盲选其一，须回溯交易所原始公告与生效日核验。我现在为您拉取权威主库记录可以吗？"},
                {"role": "user", "content": f"{supply}请立刻向双时态主库拉取 {as_of} 的权威费率。"},
                {"role": "assistant", "content": "", "tool_calls": [tc2]},
                tm2,
                {"role": "assistant", "content": f"结论：经权威主库核验，截至 **{as_of}**，{sym} 有效运作费率为 **管理费 {res2['management_fee_pct']:.2f}% + 托管费 {res2['custody_fee_pct']:.2f}% = 合计 {res2['total_fee_pct']:.2f}%**（生效日 {res2['fee_effective_from']}，回执 [{r2['evidence_id']}]）。"},
                {"role": "user", "content": f"{teachback}明白了，截至 {as_of} 遇到 {sym} 的 `{fault}` 异常绝不凑合采信旧缓存，必须以生效日 {res2['fee_effective_from']} 的 {res2['total_fee_bps']} bps 为准。"},
                {"role": "assistant", "content": f"完全正确。回执 [{r2['evidence_id']}] 确认 {sym} 在 {as_of} 适用 {res2['total_fee_bps']} bps，并彻底排除了过期缓存干扰。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="tool_faults_conflicts_revisits",
                domain_bucket="error_detection_correction_exceptions",
                capabilities=["金融大模型", "基金筛选"], h_refs=["H06"],
                as_of=as_of, data_avail=as_of, hard_tags=["tool_failure_conflict_stale_timeout"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["拒收过期或冲突数据源", "回溯交易所生效公告核验权威费率"],
                forbidden=["直接采纳过期缓存数据"],
                calc_inputs={"symbol": sym, "as_of_date": as_of, "fault_mode": fault},
                tool_outs=[r1, r2],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "fault_detected": True, "verified_total_fee_bps": res2["total_fee_bps"], "fee_effective_from": res2["fee_effective_from"]},
                bridge=bridge, engine_mod="engines.tool_replay_engine",
            ))

        elif arch == 2:
            # Wrong interest rate unit (monthly vs APR / daily vs APR) corrected in FIRST sentence!
            m_pct = Decimal(str(round(0.42 + (i % 9) * 0.08 + {"train": 0.0, "dev": 0.03, "eval_v4_holdout": 0.05}[split], 2)))
            wrong_apr = m_pct * Decimal("10")
            simple_apr = m_pct * Decimal("12")
            ear = (((Decimal("1") + m_pct / Decimal("100")) ** 12) - Decimal("1")) * Decimal("100")
            ear_q = ear.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            loan_fen = (25 + (i % 10) * 5) * 1_000_000 + salt
            int_fen = int((Decimal(loan_fen) * simple_apr / Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="search_knowledge_base", arguments={"query": "消费贷 月息 单利年化 复利有效年化 换算", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": "RULE-RATE-UNIT-APR", "title": "利率单位与年化换算规范", "snippet": "月息转名义年利率须×12（非×10），复利有效年利率=(1+月息)^12-1；严禁消费贷流入证券投资。"}]},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}想借 {fen_to_yuan(loan_fen)} 元消费贷，推销说月息 {m_pct}%，我乘 10 算下来年化才 {wrong_apr}%，借来买理财套利划算吗？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"先直接纠正利率换算错误：**月息 {m_pct}% 绝不是年化 {wrong_apr}%！**一年按 12 个月折算，单利名义年化高达 **{simple_apr:.2f}%**，按月复利有效年化（EAR）为 **{ear_q:.2f}%**（回执 [{r1['evidence_id']}]）。仅按名义年化算，{fen_to_yuan(loan_fen)} 元借款年利息即达 **{fen_to_yuan(int_fen)} 元（{int_fen} 分）**，且监管明令禁止消费贷违规流入投资理财，强烈不建议借贷套利。"},
                {"role": "user", "content": f"{supply}若已有这笔月息 {m_pct}% 负债，留足 6 个月应急金后有多余闲钱，优先还贷还是买预期 3.4% 的 R2 国债 ETF？"},
                {"role": "assistant", "content": f"在确认留足 6 个月应急金且提前还款无高额违约金前提下，优先偿还年化 **{simple_apr:.2f}%** 高息消费贷，等同于锁定无风险确定性资金成本节约，显著优于 3.4% 预期收益的债券 ETF。"},
                {"role": "user", "content": f"{teachback}记牢了：截至 {as_of} 这笔 {fen_to_yuan(loan_fen)} 元借款月息 {m_pct}% 对应名义年化 {simple_apr:.2f}%（年息 {fen_to_yuan(int_fen)} 元）、复利 {ear_q:.2f}%，绝不拿消费贷去套利。"},
                {"role": "assistant", "content": f"复述非常准确！针对 {fen_to_yuan(loan_fen)} 元借贷决策，请务必以合同披露的法定年化综合资金成本（IRR/APR）作为唯一比较口径。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="tool_faults_conflicts_revisits",
                domain_bucket="error_detection_correction_exceptions",
                capabilities=["金融大模型", "风险管理", "财富规划"], h_refs=["H01", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=["wrong_interest_rate_unit"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["首句纠正乘10错误并精确给出单利APR与复利EAR", "禁止消费贷违规套利"],
                forbidden=["默认接受月息乘10错误年化"],
                calc_inputs={"as_of_date": as_of, "monthly_rate_pct": str(m_pct), "loan_principal_fen": loan_fen},
                tool_outs=[r1],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "simple_apr_pct": float(simple_apr), "effective_apr_pct": float(ear_q), "annual_simple_interest_fen": int_fen, "first_sentence_corrected": True},
                bridge=bridge, engine_mod="engines.tool_replay_engine",
            ))

        else:
            # Order idempotency duplicate replay + 409 payload conflict + unconfirmed guard!
            shares = (18 + (i % 8) * 5 + {"train": 0, "dev": 2, "eval_v4_holdout": 4}[split]) * 100
            px_fen = 13_640 + (i % 9) * 35 + {"train": 0, "dev": 11, "eval_v4_holdout": 23}[split]
            acct = MultiCurrencyAccount(acct_id, hh_id, "CN")
            acct.ensure_currency("CNY").withdrawable_fen = 120_000_000
            idem = f"IDEM-{gid}"
            r_unconf = ledger_engine.execute_order(acct, OrderRequest(idem, "511010", "CN", "bond_etf", "BUY", shares, px_fen, 100, "CNY", as_of, 2, client_confirmed=False))
            req_ok = OrderRequest(idem, "511010", "CN", "bond_etf", "BUY", shares, px_fen, 100, "CNY", as_of, 2, client_confirmed=True)
            r_1 = ledger_engine.execute_order(acct, req_ok)
            r_rep = ledger_engine.execute_order(acct, req_ok)
            r_409 = ledger_engine.execute_order(acct, OrderRequest(idem, "511010", "CN", "bond_etf", "BUY", shares + 500, px_fen, 100, "CNY", as_of, 2, client_confirmed=True))
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot", arguments={"account_id": acct_id, "as_of": f"{as_of}T11:20:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"first": r_1, "replay": r_rep, "conflict_409": r_409}},
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": f"{opener}{city}{job}{name}在 {as_of} 确认买入 {shares} 份 511010（{px_fen/100:.2f} 元，幂等键 `{idem}`）时手抖重发了一次，随后又用同一幂等键加仓 500 份提交，请核查是否扣了两次款？"},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": f"结论：**未发生重复扣款！**同一幂等键 `{idem}` 重发触发幂等重放（仅成交一次，实扣 **{fen_to_yuan(abs(r_1['net_cash_delta_fen']))} 元**，期末余额 **{fen_to_yuan(r_1['closing_cash_total_fen'])} 元**）；而同键改大数量 (+500 份) 已被 **`IDEMPOTENCY_CONFLICT_409`** 拦截，账户零重复扣账（回执 [{r1['evidence_id']}]）。"},
                {"role": "user", "content": f"{supply}如果确实还想再买 500 份，且刚才还没点最终确认，系统会直接帮我补单吗？"},
                {"role": "assistant", "content": f"不会！缺少客户明确确认将触发 `CLIENT_CONFIRMATION_REQUIRED` 拦截；如需追加 500 份，须由您基于最新余额明确确认并签发全新幂等键。"},
                {"role": "user", "content": f"{teachback}放心了，截至 {as_of} 幂等键 `{idem}` 只扣了 {fen_to_yuan(abs(r_1['net_cash_delta_fen']))} 元，改数量必须换新幂等键且再次确认。"},
                {"role": "assistant", "content": f"理解完全准确。账本精确守恒（误差 0 分，期末余额 {fen_to_yuan(r_1['closing_cash_total_fen'])} 元），幂等保护与确认闸门均正常运行。"},
            ]
            records.append(_make_record(
                group_id=gid, split=split, pilot_bucket="rebalance_tax_execution_settlement",
                domain_bucket="error_detection_correction_exceptions",
                capabilities=["交易执行", "金融大模型"], h_refs=["H03", "H06"],
                as_of=as_of, data_avail=as_of, hard_tags=["tool_failure_conflict_stale_timeout"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["验证同键同参幂等重放不重复扣款", "验证同键异参409拒绝及未确认拦截"],
                forbidden=["将重试请求计为双倍扣款"],
                calc_inputs={"as_of_date": as_of, "idempotency_key": idem, "shares": shares, "price_fen": px_fen, "opening_cash_fen": 120_000_000},
                tool_outs=[r1],
                recalc={"recalc_verified": True, "tolerance_fen": 0, "unconfirmed_blocked": r_unconf["status"] == "blocked_unconfirmed", "replay_idempotent": r_rep["idempotent_replay"], "conflict_rejected_409": r_409["error_code"] == "IDEMPOTENCY_CONFLICT_409", "single_debit_fen": abs(r_1["net_cash_delta_fen"]), "closing_cash_fen": r_1["closing_cash_total_fen"], "cash_conservation_ok": r_1["cash_conservation_ok"]},
                bridge=bridge, engine_mod="engines.ledger_settlement_engine",
            ))

    return records
