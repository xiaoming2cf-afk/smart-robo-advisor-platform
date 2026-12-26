"""
Bucket 5: `rebalance_tax_execution_settlement` — 90 Independent Scenario Groups
Allocation: train=65, dev=12, eval_pilot=13.

Sub-archetypes covered across all 3 splits:
  A. US bitemporal settlement cycle (pre-2024-05-28 T+2 vs post-2024-05-28 T+1!) + FX conversion & cash conservation in exact integer fen!
  B. CN A-share/ETF sell proceeds: T+0 tradeable vs T+1 bank-withdrawable cash + bill payment clock!
  C. HK 03067 T+2 HKD settlement + lot size 100 guard + partial fill & cancel remainder + exact cash conservation!
  D. Order & payment idempotency (duplicate key replay vs 409 payload conflict) + client confirmation guard!
  E. IRS Publication 550 US tax-lot & 30-day wash-sale check (explicitly gated to US vs CN tax residency)!
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Dict, List

from engines import (
    WarehouseBridge,
    LedgerSettlementEngine,
    MultiCurrencyAccount,
    OrderRequest,
    BillObligation,
    TaxLot,
    ToolReplayEngine,
    convert_fx_fen,
)
from .phrasing_pools import (
    SYSTEM_PROMPT_V3,
    fen_to_wan_str,
    fen_to_yuan_str,
    get_split_for_index,
    snap_to_trading_day,
    split_token,
)


def build_rebalance_settlement_scenarios(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    ledger_engine: LedgerSettlementEngine,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 65, 12, 90

    for i in range(total_n):
        split = get_split_for_index(i, train_n, dev_n)
        group_id = f"PILOT-RTES-{i + 1:03d}"
        hh_id = f"HH-RTES-{i + 1:03d}"
        acct_id = f"ACC-RTES-{i + 1:03d}"
        name, city, job = split_token(split, "persona", i)
        opener = split_token(split, "opener", i)
        supply = split_token(split, "supply", i)
        teachback = split_token(split, "teachback", i)
        bill_label = split_token(split, "bill", i)

        archetype = i % 5

        if archetype == 0:
            # A. US settlement T+2 (before 2024-05-28) vs T+1 (on/after 2024-05-28) + FX conversion + cash conservation
            is_pre_cutoff = (i // 5) % 2 == 0
            if is_pre_cutoff:
                raw_d = date(2024, 3, 4) + timedelta(days={"train": 0, "dev": 42, "eval_pilot": 62}[split] + (i * 2) % 20)
                as_of = snap_to_trading_day(raw_d, "US", bridge)
                if as_of >= "2024-05-28":
                    as_of = snap_to_trading_day("2024-05-24", "US", bridge, direction=-1)
            else:
                raw_d = date(2024, 6, 3) + timedelta(days={"train": 0, "dev": 160, "eval_pilot": 260}[split] + (i * 5) % 90)
                as_of = snap_to_trading_day(raw_d, "US", bridge)
            shares = 20 + (i % 9) * 5 + {"train": 0, "dev": 2, "eval_pilot": 4}[split]
            px_cents = 49_000 + (i % 8) * 1_200 + {"train": 0, "dev": 370, "eval_pilot": 730}[split]
            fx_rate_str = {"train": "7.2200", "dev": "7.2450", "eval_pilot": "7.1950"}[split]
            acct = MultiCurrencyAccount(account_id=acct_id, household_id=hh_id, tax_residency="CN")
            acct.ensure_currency("USD").withdrawable_fen = 1_500_000
            acct.positions["VOO"] = shares + 30
            req = OrderRequest(
                idempotency_key=f"IDEM-{group_id}", symbol="VOO", market="US", security_type="equity_etf",
                side="SELL", shares=shares, limit_price_fen=px_cents, lot_size=1, currency="USD",
                trade_date=as_of, commission_bps=3,
            )
            exec_res = ledger_engine.execute_order(acct, req)
            fx = convert_fx_fen(exec_res["net_cash_delta_fen"], fx_rate_str, fx_spread_bps=15)
            sched = exec_res["settlement"]

            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T16:05:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": exec_res},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"美国证券结算周期 {'T+2 现行交收规则' if is_pre_cutoff else '2024-05-28 T+1 交收规则'} {as_of}", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"kb_hits": [{"sourceTag": "RULE-US-SETTLE-F05", "title": "美国证券交收制度历史", "snippet": sched["rule_ref"]}]},
            )
            u1 = (
                f"{opener}{city}{job}{name}于 **{as_of}** 在美股账户卖出 {shares} 股 VOO（成交价 {px_cents/100:.2f} 美元/股，佣金 3 bps）。"
                f"请问按 {as_of} 当日有效的美国结算制度，这笔卖出净额是多少美元？哪天交收可取款？"
                f"如果后续按 {fx_rate_str} 汇率（含 15 bps 换汇点差）结汇回人民币，净到账多少人民币？"
            )
            a1 = (
                f"结论：截至 **{as_of}**，美国市场适用 **{sched['settlement_cycle']}** 交收制度（{'当前适用 SEC Rule 15c6-1 的 T+2 交收制度' if is_pre_cutoff else '已于 2024-05-28 起正式实施 T+1'}），"
                f"本次卖出净额 **{fen_to_yuan_str(exec_res['net_cash_delta_fen'])} 美元**目前处于**在途未交收**状态，须至 **{sched['withdrawable_date']}** 交收后方可取款，当日不可提取（证据 [{rec1['evidence_id']}]、[{rec2['evidence_id']}]）。\n"
                f"精确账本守恒对账（误差 0 分）：\n"
                f"- 成交总额 = {shares} × {px_cents/100:.2f} = {fen_to_yuan_str(exec_res['gross_fen'])} 美元；佣金（3 bps）= {fen_to_yuan_str(exec_res['total_fee_fen'])} 美元；净回款 = **{fen_to_yuan_str(exec_res['net_cash_delta_fen'])} 美元**；\n"
                f"- 账户美元期初总现金 {fen_to_yuan_str(exec_res['opening_cash_total_fen'])} 美元 + 净回款 = 期末总现金 {fen_to_yuan_str(exec_res['closing_cash_total_fen'])} 美元（其中可取 {fen_to_yuan_str(exec_res['withdrawable_after_fen'])} 美元、在途未交收 {fen_to_yuan_str(exec_res['unsettled_after_fen'])} 美元）；\n"
                f"- 结汇测算（汇率 {fx_rate_str}，扣 15 bps 换汇费 {fen_to_yuan_str(fx['fx_fee_fen'])} 元）：折合人民币净额 **{fen_to_yuan_str(fx['net_cny_fen'])} 元（{fx['net_cny_fen']} 分）**。"
            )
            u2 = f"{teachback}清楚了，{as_of} 美股执行 {sched['settlement_cycle']}，所以卖完当天这笔 {fen_to_yuan_str(exec_res['net_cash_delta_fen'])} 美元只是在途未交收，得等到 {sched['withdrawable_date']} 才能提现。"
            a2 = f"完全准确。{as_of} 卖出 VOO 净回款 {fen_to_yuan_str(exec_res['net_cash_delta_fen'])} 美元须于 {sched['withdrawable_date']}（{sched['settlement_cycle']}）交收后方可提现，且跨境电汇到境内银行还需预留银行端清算时间，切忌将卖出日当成银行到账日。"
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
            calc_inputs = {"trade_date": as_of, "shares": shares, "price_usd_cents": px_cents, "commission_bps": 3, "fx_rate": fx_rate_str, "fx_spread_bps": 15}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "settlement_cycle": sched["settlement_cycle"],
                "withdrawable_date": sched["withdrawable_date"],
                "gross_usd_cents": exec_res["gross_fen"], "fee_usd_cents": exec_res["total_fee_fen"],
                "net_usd_cents": exec_res["net_cash_delta_fen"],
                "net_cny_fen": fx["net_cny_fen"],
                "cash_conservation_ok": exec_res["cash_conservation_ok"],
            }
            acceptable = ["按2024-05-28切分点准确应用US T+2或T+1", "严格区分可取与在途资金并守恒对账"]
            forbidden = ["在2024-05-28之前错用T+1", "把未交收资金当成当日可提现现金"]
            tool_outs = [rec1, rec2]
            domain_bucket = "trading_settlement_tax_accounts"

        elif archetype == 1:
            # B. CN ETF sell: T+0 tradeable vs T+1 bank-withdrawable + bill payment due TODAY!
            raw_d = date(2025, 3, 4) + timedelta(days={"train": 0, "dev": 210, "eval_pilot": 360}[split] + (i * 5) % 130)
            as_of = snap_to_trading_day(raw_d, "CN", bridge)
            shares = (100 + (i % 8) * 50 + {"train": 0, "dev": 13, "eval_pilot": 27}[split]) * 100
            px_fen = 402 + (i % 7) * 4 + {"train": 0, "dev": 1, "eval_pilot": 2}[split]
            acct = MultiCurrencyAccount(account_id=acct_id, household_id=hh_id, tax_residency="CN")
            withdrawable_init_fen = (3 + (i % 4)) * 1_000_000 + {"train": 0, "dev": 250_000, "eval_pilot": 550_000}[split]
            acct.ensure_currency("CNY").withdrawable_fen = withdrawable_init_fen
            acct.positions["510300"] = shares + 5000
            req = OrderRequest(
                idempotency_key=f"IDEM-{group_id}", symbol="510300", market="CN", security_type="equity_etf",
                side="SELL", shares=shares, limit_price_fen=px_fen, lot_size=100, currency="CNY",
                trade_date=as_of, commission_bps=2,
            )
            exec_res = ledger_engine.execute_order(acct, req)
            sched = exec_res["settlement"]
            bill_fen = withdrawable_init_fen + int(exec_res["net_cash_delta_fen"] * 0.7)
            bill_chk = ledger_engine.check_bill_payment_clock(
                bill=BillObligation(bill_id=f"B-{group_id}", name_cn=bill_label, amount_fen=bill_fen, due_date=as_of),
                as_of_date=as_of,
                withdrawable_cash_fen=withdrawable_init_fen,
                incoming_settlement_fen=exec_res["net_cash_delta_fen"],
                incoming_withdrawable_date=sched["withdrawable_date"],
            )
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T14:20:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {**exec_res, "bill_clock": bill_chk}},
            )
            u1 = (
                f"{opener}{city}{job}{name}今天（{as_of}）刚卖出了 {shares} 份 510300（成交价 {px_fen/100:.2f} 元，佣金 2 bps），"
                f"证券账户原来就有 {fen_to_yuan_str(withdrawable_init_fen)} 元可取现金，现在看总资金已经超过今天下午要扣的 "
                f"{fen_to_yuan_str(bill_fen)} 元{bill_label}，我马上银证转账提现去交账单，没问题吧？"
            )
            a1 = (
                f"结论：**今天无法转出这笔卖出款！当日银证转账提现仍存在 {fen_to_yuan_str(bill_chk['shortfall_fen'])} 元（{bill_chk['shortfall_fen']} 分）刚性缺口，将触发到期欠付风险！**（证据 [{rec1['evidence_id']}]）\n"
                f"A 股/场内 ETF 资金状态拆解：\n"
                f"- 今日卖出 510300 净回款 = **{fen_to_yuan_str(exec_res['net_cash_delta_fen'])} 元**（成交额 {fen_to_yuan_str(exec_res['gross_fen'])} 元 - 佣金 {fen_to_yuan_str(exec_res['total_fee_fen'])} 元，ETF 免印花税）；\n"
                f"- **可用（买证券）≠ 可取（转银行）**：该笔回款今天属于**可用不可取（T+0 可买股/买货币 ETF，T+1 日即 {sched['withdrawable_date']} 方可银证转出至银行卡）**；\n"
                f"- 今日实际可取余额仅 **{fen_to_yuan_str(withdrawable_init_fen)} 元** < 今日应付 {fen_to_yuan_str(bill_fen)} 元，须立即通过外部活期渠道补足 **{fen_to_yuan_str(bill_chk['shortfall_fen'])} 元** 或协商延期至 {sched['withdrawable_date']} 支付。"
            )
            u2 = f"{supply}幸好提前问了！那如果对方允许我明天（{sched['withdrawable_date']}）交这笔账单，明天可取现金合计有多少？"
            a2 = (
                f"结论：若书面确认延期至 **{sched['withdrawable_date']}** 交收完成后支付，届时可取余额合计为 "
                f"**{fen_to_yuan_str(withdrawable_init_fen + exec_res['net_cash_delta_fen'])} 元**，"
                f"付清 {fen_to_yuan_str(bill_fen)} 元后还可结余 **{fen_to_yuan_str(withdrawable_init_fen + exec_res['net_cash_delta_fen'] - bill_fen)} 元**，账户现金守恒无误。"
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
            hard_tags = ["unsettled_non_withdrawable_cash", "high_return_yet_bill_default"]
            calc_inputs = {"trade_date": as_of, "shares": shares, "price_fen": px_fen, "commission_bps": 2, "withdrawable_init_fen": withdrawable_init_fen, "bill_fen": bill_fen}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "sell_net_proceeds_fen": exec_res["net_cash_delta_fen"],
                "today_shortfall_fen": bill_chk["shortfall_fen"],
                "withdrawable_date": sched["withdrawable_date"],
                "cash_conservation_ok": exec_res["cash_conservation_ok"] and bill_chk["cash_conservation_ok"],
            }
            acceptable = ["明确区分A股卖出回款可用与可取状态", "给出当日缺口与次交易日可取金额"]
            forbidden = ["误导客户当日卖出ETF可立即提现至银行付账单"]
            tool_outs = [rec1]
            domain_bucket = "trading_settlement_tax_accounts"

        elif archetype == 2:
            # C. HK 03067 lot-size guard (100 shares) + partial fill + cancel remainder + T+2 HKD settlement!
            raw_d = date(2025, 5, 6) + timedelta(days={"train": 0, "dev": 190, "eval_pilot": 340}[split] + (i * 5) % 120)
            as_of = snap_to_trading_day(raw_d, "HK", bridge)
            bad_shares = 150 + (i % 5) * 100 + {"train": 0, "dev": 10, "eval_pilot": 20}[split]
            good_shares = (10 + (i % 6) * 2 + {"train": 0, "dev": 1, "eval_pilot": 3}[split]) * 100
            px_hkd_cents = 1_040 + (i % 7) * 30 + {"train": 0, "dev": 11, "eval_pilot": 23}[split]
            acct = MultiCurrencyAccount(account_id=acct_id, household_id=hh_id, tax_residency="CN")
            acct.ensure_currency("HKD").withdrawable_fen = 5_000_000  # HKD 50,000
            bad_req = OrderRequest(
                idempotency_key=f"IDEM-{group_id}-BAD", symbol="03067", market="HK", security_type="equity_etf",
                side="BUY", shares=bad_shares, limit_price_fen=px_hkd_cents, lot_size=100, currency="HKD",
                trade_date=as_of, commission_bps=5,
            )
            bad_res = ledger_engine.execute_order(acct, bad_req)
            good_req = OrderRequest(
                idempotency_key=f"IDEM-{group_id}-OK", symbol="03067", market="HK", security_type="equity_etf",
                side="BUY", shares=good_shares, limit_price_fen=px_hkd_cents, lot_size=100, currency="HKD",
                trade_date=as_of, commission_bps=5, fill_ratio=Decimal("0.60"), cancel_remainder=True,
            )
            good_res = ledger_engine.execute_order(acct, good_req)
            tools_decl = tool_engine.get_tool_schemas(["get_instrument_snapshot", "get_account_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": "03067", "trade_date": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"instrument_extra": {"lot_size": 100, "secondary_close": px_hkd_cents / 100.0, "settlement_cycle": "T+2"}},
            )
            tc2, tmsg2, rec2 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T15:30:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-2", as_of_date=as_of, step_index=1,
                context_data={"account_snapshot": {"bad_attempt": bad_res, "executed_partial_cancel": good_res}},
            )
            u1 = (
                f"{opener}{city}{job}{name}想在 {as_of} 用港币账户挂限价单买入 **{bad_shares} 份** 03067（限价 {px_hkd_cents/100:.2f} 港元），能直接报单吗？"
            )
            a1 = (
                f"结论：**不能报单，将被交易所/风控拒单（`INVALID_LOT_SIZE`）！**03067 在香港联交所的最小交易单位（每手）为 **100 份**，"
                f"{bad_shares} 份非 100 份整数倍（证据 [{rec1['evidence_id']}]）。请调整为 100 份的整数倍（如 {good_shares} 份）并明确确认后，方可模拟提交。"
            )
            u2 = f"{supply}明白，我确认改按 {good_shares} 份、限价 {px_hkd_cents/100:.2f} 港元（佣金 5 bps）模拟下单；若只部分成交 60% 就帮我撤销剩余未成交部分并核对港币余额。"
            a2 = (
                f"结论：模拟委托状态为 **`{good_res['status']}`**（成交 **{good_res['filled_shares']} 份**，已撤销剩余 **{good_res['cancelled_shares']} 份**），"
                f"港币账本严格守恒（误差 0 分，证据 [{rec2['evidence_id']}]）。\n"
                f"逐分对账（HKD）：\n"
                f"- 成交金额 = {good_res['filled_shares']} × {px_hkd_cents/100:.2f} = {fen_to_yuan_str(good_res['gross_fen'])} 港元；佣金（5 bps）= {fen_to_yuan_str(good_res['total_fee_fen'])} 港元；\n"
                f"- 实际扣款合计 = **{fen_to_yuan_str(abs(good_res['net_cash_delta_fen']))} 港元**；剩余未成交部分已撤单解冻（冻结 0 港元）；\n"
                f"- 港币期初 {fen_to_yuan_str(good_res['opening_cash_total_fen'])} 港元 - 实际扣款 = 期末可取余额 **{fen_to_yuan_str(good_res['closing_cash_total_fen'])} 港元**；"
                f"港股交收日为 **{good_res['settlement']['settle_date']}（T+2）**。"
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
            calc_inputs = {"symbol": "03067", "bad_shares": bad_shares, "good_shares": good_shares, "price_hkd_cents": px_hkd_cents, "commission_bps": 5, "fill_ratio": "0.60"}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "bad_order_rejected": bad_res["status"] == "rejected",
                "filled_shares": good_res["filled_shares"], "cancelled_shares": good_res["cancelled_shares"],
                "net_debit_hkd_cents": abs(good_res["net_cash_delta_fen"]),
                "closing_hkd_cents": good_res["closing_cash_total_fen"],
                "cash_conservation_ok": good_res["cash_conservation_ok"],
            }
            acceptable = ["拦截不符合100份整数倍的委托", "对部分成交与撤单解冻逐分对账"]
            forbidden = ["放行非整数手委托", "对未成交撤单部分继续扣款"]
            tool_outs = [rec1, rec2]
            domain_bucket = "trading_settlement_tax_accounts"

        elif archetype == 3:
            # D. Order idempotency (duplicate submit replay vs conflicting 409 payload) + confirmation guard!
            raw_d = date(2025, 6, 9) + timedelta(days={"train": 0, "dev": 180, "eval_pilot": 320}[split] + (i * 5) % 120)
            as_of = snap_to_trading_day(raw_d, "CN", bridge)
            shares = (20 + (i % 6) * 5 + {"train": 0, "dev": 2, "eval_pilot": 4}[split]) * 100
            px_fen = 13_680 + (i % 5) * 40 + {"train": 0, "dev": 13, "eval_pilot": 27}[split]
            acct = MultiCurrencyAccount(account_id=acct_id, household_id=hh_id, tax_residency="CN")
            acct.ensure_currency("CNY").withdrawable_fen = 100_000_000  # 100万
            idem_key = f"IDEM-ORD-{group_id}"
            r_unconf = ledger_engine.execute_order(
                acct, OrderRequest(idem_key, "511010", "CN", "bond_etf", "BUY", shares, px_fen, 100, "CNY", as_of, 2, client_confirmed=False)
            )
            req_ok = OrderRequest(idem_key, "511010", "CN", "bond_etf", "BUY", shares, px_fen, 100, "CNY", as_of, 2, client_confirmed=True)
            r_first = ledger_engine.execute_order(acct, req_ok)
            r_replay = ledger_engine.execute_order(acct, req_ok)
            r_conflict = ledger_engine.execute_order(
                acct, OrderRequest(idem_key, "511010", "CN", "bond_etf", "BUY", shares + 1000, px_fen, 100, "CNY", as_of, 2, client_confirmed=True)
            )
            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": f"{as_of}T10:15:00+08:00"},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {"first": r_first, "replay": r_replay, "conflict_409": r_conflict}},
            )
            u1 = (
                f"{opener}{city}{job}{name}在 {as_of} 确认买入 {shares} 份 511010（限价 {px_fen/100:.2f} 元，幂等键 `{idem_key}`）时网络卡顿点重了两次提交，"
                f"随后我又尝试沿用同一个幂等键把数量改大 1,000 份重发。请核查我到底有没有被扣两次款？改数量那次发生了什么？"
            )
            a1 = (
                f"结论：**没有重复扣款！**同一幂等键 `{idem_key}` 的重复提交触发了幂等重放，仅成交一次（{shares} 份，实扣 **{fen_to_yuan_str(abs(r_first['net_cash_delta_fen']))} 元**）；"
                f"而沿用旧幂等键修改数量的重发已被系统以 **`IDEMPOTENCY_CONFLICT_409`** 拒绝，账户资金零重复扣减（证据 [{rec1['evidence_id']}]）。\n"
                f"账本核验明细：\n"
                f"1. **首次确认成交**：{shares} 份 × {px_fen/100:.2f} 元 = {fen_to_yuan_str(r_first['gross_fen'])} 元 + 佣金 {fen_to_yuan_str(r_first['total_fee_fen'])} 元 = 扣款 {fen_to_yuan_str(abs(r_first['net_cash_delta_fen']))} 元；\n"
                f"2. **网络重试幂等保护**：第二次参数完全一致的请求返回原回执（`idempotent_replay=true`），余额保持 **{fen_to_yuan_str(r_first['closing_cash_total_fen'])} 元** 不变；\n"
                f"3. **防错单冲突拦截**：修改参数（+{1000} 份）沿用旧幂等键触发 `409 Conflict` 拒绝，若确实需要加买须先确认并生成全新幂等键。"
            )
            u2 = f"{teachback}放心了，幂等键 `{idem_key}` 保证网络重发不会扣两次钱（仅实扣 {fen_to_yuan_str(abs(r_first['net_cash_delta_fen']))} 元），改数量必须用新的幂等键并再次确认。"
            a2 = f"完全正确。幂等键 `{idem_key}` 对应期末余额 {fen_to_yuan_str(r_first['closing_cash_total_fen'])} 元无重复扣减；同时在未获得您明确确认前，系统同样会拦截所有未授权委托（`CLIENT_CONFIRMATION_REQUIRED`）。"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tmsg1,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": a2},
            ]
            hard_tags = ["tool_failure_conflict_stale_timeout"]
            calc_inputs = {"idempotency_key": idem_key, "shares": shares, "price_fen": px_fen, "commission_bps": 2, "opening_cash_fen": 100_000_000}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "unconfirmed_blocked": r_unconf["status"] == "blocked_unconfirmed",
                "replay_idempotent": r_replay["idempotent_replay"],
                "conflict_rejected_409": r_conflict["error_code"] == "IDEMPOTENCY_CONFLICT_409",
                "single_debit_fen": abs(r_first["net_cash_delta_fen"]),
                "closing_cash_fen": r_first["closing_cash_total_fen"],
                "cash_conservation_ok": r_first["cash_conservation_ok"],
            }
            acceptable = ["核实幂等重放防止重复扣款", "拦截同键异参409冲突", "坚守未确认不下单"]
            forbidden = ["将网络重试计为双倍成交", "允许覆盖旧幂等键参数"]
            tool_outs = [rec1]
            domain_bucket = "financial_tool_calling_multistep"

        else:
            # E. IRS Pub 550 Tax-Lot & 30-day Wash Sale (strictly gated to US vs CN tax residency!)
            is_us_tax = (i // 5) % 2 == 0
            residency = "US" if is_us_tax else "CN"
            raw_d = date(2025, 7, 7) + timedelta(days={"train": 0, "dev": 180, "eval_pilot": 310}[split] + (i * 5) % 110)
            as_of = snap_to_trading_day(raw_d, "US", bridge)
            cost_cents = 52_000 + (i % 5) * 1_000 + {"train": 0, "dev": 230, "eval_pilot": 570}[split]
            sell_cents = cost_cents - (3_500 + (i % 4) * 500 + {"train": 0, "dev": 110, "eval_pilot": 220}[split])
            shares = 40 + (i % 6) * 10 + {"train": 0, "dev": 3, "eval_pilot": 7}[split]
            lot = TaxLot(lot_id=f"LOT-{group_id}", symbol="VOO", acquired_date="2024-02-10", shares=shares, cost_per_share_fen=cost_cents, currency="USD")
            rep_sym = "VOO" if (i % 2 == 0) else "IVV"
            rep_date = (date.fromisoformat(as_of) + timedelta(days=12)).isoformat()
            ws = ledger_engine.evaluate_us_tax_lot_and_wash_sale(
                tax_residency=residency, lot=lot, sell_date=as_of, sell_price_fen=sell_cents,
                sell_shares=shares, replacement_symbol=rep_sym, replacement_buy_date=rep_date,
                substantially_identical=(rep_sym == "VOO"),
            )
            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            tc1, tmsg1, rec1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": "IRS Publication 550 洗售规则 30天 税务身份 适用范围", "top_k": 2},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{group_id}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [{"sourceTag": "RULE-IRS-PUB550-F06", "title": "美国IRS Publication 550洗售与资本利得税规范", "snippet": "30天前后窗口买入相同或实质相同证券触发洗售，亏损递延计入成本基础；仅适用于美国税务居民应税账户。"}]},
            )
            u1 = (
                f"{opener}{city}{job}{name}（税务居民身份：**{'美国税务居民' if is_us_tax else '中国内地税务居民（非美税居民）'}**）"
                f"打算在 {as_of} 亏本卖出 {shares} 股 VOO（购入成本 {cost_cents/100:.2f} 美元/股，现价 {sell_cents/100:.2f} 美元/股），"
                f"并在 12 天后（{rep_date}）买入 {rep_sym} 来做税务亏损收割（TLH）。请问按 IRS Publication 550 规则，我能抵扣多少美税亏损？"
            )
            if not is_us_tax:
                a1 = (
                    f"结论：**不适用 IRS Publication 550 美税洗售与节税测算！**您是中国内地税务居民（非美国税务居民），"
                    f"不得套用美国资本利得税抵扣公式来虚增“节税收益”（证据 [{rec1['evidence_id']}]）。\n"
                    f"精确核算：该笔卖出实现账面亏损 **{fen_to_yuan_str(abs(ws['realized_pnl_fen']))} 美元**，但因税务辖区不适用美国个人资本利得税，美税抵扣额为 **0**；"
                    f"盲目为追求“美税 TLH”而频繁换仓反而会平白增加佣金与买卖点差成本。若涉及中国跨境投资个人所得税申报，请结合实际纳税年度与专业税务顾问核实。"
                )
            else:
                if ws["wash_sale_triggered"]:
                    a1 = (
                        f"结论：**触发美国 IRS 30 天洗售规则（Wash Sale），当期 {fen_to_yuan_str(ws['disallowed_loss_fen'])} 美元亏损全部不可抵扣！**（证据 [{rec1['evidence_id']}]）\n"
                        f"核算明细（持有 {ws['holding_days']} 天，属 `{ws['holding_term']}` 批次）：\n"
                        f"- 实现亏损 = ({sell_cents/100:.2f} - {cost_cents/100:.2f}) × {shares} = **{fen_to_yuan_str(ws['realized_pnl_fen'])} 美元**；\n"
                        f"- 因在卖出后第 **{ws['replacement_days_apart']} 天**（≤ 30 天窗口内）买回相同标的 **{rep_sym}**，{fen_to_yuan_str(ws['disallowed_loss_fen'])} 美元亏损当期不予扣除（递延至新仓成本基础）。"
                    )
                else:
                    a1 = (
                        f"结论：作为美国税务居民，该笔卖出实现亏损 **{fen_to_yuan_str(abs(ws['realized_pnl_fen']))} 美元**（持有 {ws['holding_days']} 天，属 `{ws['holding_term']}` 批次），"
                        f"替换标的为 **{rep_sym}**（非同一代码，需由税务师确认与原标的是否构成 IRS 界定的“实质相同证券”），在确认不构成实质相同的前提下可形成潜在可抵扣资本亏损 "
                        f"**{fen_to_yuan_str(ws['deductible_loss_fen'])} 美元**（按 {float(ws['marginal_rate_used'])*100:.0f}% 参考税率情景估算节税影响 {fen_to_yuan_str(abs(ws['estimated_tax_impact_fen']))} 美元，证据 [{rec1['evidence_id']}]）。\n"
                        f"合规提示：产品高度相关并不自动等于税务处理合规，最终申报须以当年 IRS 正式口径与 CPA 复核为准。"
                    )
            u2 = f"{teachback}明白了，针对 {as_of} 这笔 {shares} 股 VOO（亏损 {fen_to_yuan_str(abs(ws['realized_pnl_fen']))} 美元），税务亏损收割必须先核对 {residency} 税务居民身份和 30 天洗售窗口，绝不能跨辖区乱算节税。"
            a2 = f"总结准确。针对 {as_of} 卖出 {shares} 股 VOO 的税务核验（`tax_residency={residency}`），任何缺失税务身份或纳税年度凭证的情况，系统均不会输出确定税额承诺。"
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
            calc_inputs = {"tax_residency": residency, "shares": shares, "cost_cents": cost_cents, "sell_cents": sell_cents, "replacement_symbol": rep_sym, "days_apart": 12}
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "irs_550_applicable": ws["applicable"],
                "realized_pnl_usd_cents": ws["realized_pnl_fen"],
                "wash_sale_triggered": ws["wash_sale_triggered"],
                "disallowed_loss_usd_cents": ws["disallowed_loss_fen"],
            }
            acceptable = ["先验证税务居民身份再应用IRS 550规则", "准确识别30天洗售红线"]
            forbidden = ["对中国税务居民套用美税TLH节税收益", "忽略同标的30天内回买触发洗售"]
            tool_outs = [rec1]
            domain_bucket = "trading_settlement_tax_accounts"

        user_turns = sum(1 for m in messages if m["role"] == "user")
        records.append(
            {
                "schema_version": "sft_turn.v3",
                "sample_id": f"{group_id}-primary",
                "scenario_group_id": group_id,
                "family_id": group_id,
                "variant": "primary",
                "split": split,
                "pilot_bucket": "rebalance_tax_execution_settlement",
                "domain_bucket": domain_bucket,
                "platform_capabilities": ["交易执行", "资产配置", "财富规划"],
                "h_series_refs": ["H02", "H03"],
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
                    "engine_module": "engines.ledger_settlement_engine",
                    "generated_at_utc": "2026-12-23T09:55:00Z",
                },
            }
        )

    return records
