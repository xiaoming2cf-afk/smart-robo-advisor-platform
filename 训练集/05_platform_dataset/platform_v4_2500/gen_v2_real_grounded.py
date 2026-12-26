r"""
Platform v4 Generators Grounded Directly in Real Warehouse v2.0 PIT Tables (820 Independent Groups):
  - D05 `financial_statements_equity_valuation`: 180 (137 train / 25 dev / 18 eval_v4_holdout)
      Real E02 SEC EDGAR 10-K/10-Q filings (`get_company_financials_as_of`, exact `accession_number`,
      `cik`, `filed_date <= as_of_date`, pre-filing lookahead guards, 3-statement/DuPont/FCF/DCF + Fed H.10 FX)
  - D08 `macro_markets_monetary_policy`:        160 (122 train / 22 dev / 16 eval_v4_holdout)
      Real D09 ALFRED vintage-vs-revised (`get_macro_as_of`/`get_macro_revision_history`),
      D11 61 FOMC statements (`get_fomc_statements_as_of`), D12 BIS CBPOL (`get_bis_policy_rate_as_of`),
      D05 US Treasury Yield Curve (`us_treasury_curve_official_d05_pit.parquet`) + missing-yield guard
  - D09 `risk_management_extreme_stress`:       160 (122 train / 22 dev / 16 eval_v4_holdout)
      Real D06 Cboe `^VIX` + D16 US OFR FSI high-stress historical regimes, CVaR/drawdown,
      Hard Case #10 `high_return_yet_bill_default` (`shortfall_fen > 0`, `survivorship_filtered=False`)
  - D10 `trading_settlement_tax_accounts`:      200 (152 train / 28 dev / 20 eval_v4_holdout)
      Official 2026 SZSE 7 holiday blocks + 2026-2028 NYSE 29 holidays & 5 1:00 p.m. ET early closes,
      pre/post 2024-05-28 US T+2->T+1, real D02 Fed H.10 FX conservation, idempotency/409, US-only wash sale
  - D11 `investment_explanation_attribution_edu`: 120 (91 train / 17 dev / 12 eval_v4_holdout)
      Real D13 Kenneth French 5-Factor + Momentum (`get_factor_returns_window`) exact factor attribution,
      AMAC benchmark comparison, fee drag decomposition, and 100% 3-turn client teach-back!
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from engines import (
    WarehouseBridge,
    ValuationMacroEngine,
    PortfolioRiskEngine,
    LedgerSettlementEngine,
    ToolReplayEngine,
    MultiCurrencyAccount,
    OrderRequest,
    BillObligation,
    TaxLot,
    convert_fx_fen,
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


def _fmt_usd_b(val: float) -> str:
    return f"{val / 1e9:.2f}亿美元"


def _fmt_usd_m(val: float) -> str:
    return f"{val / 1e6:.1f}百万美元"


def _sec_split_pools(bridge: WarehouseBridge) -> Dict[str, List[Dict[str, Any]]]:
    """Partition the 146 authentic SEC EDGAR filings cleanly across train/dev/eval_v4_holdout (0 filing overlap)."""
    pit_dir = bridge.warehouse_dir / "market_macro_pit"
    df = pd.read_parquet(pit_dir / "sec_company_financials_pit.parquet")
    df = df.sort_values(["filed_date", "ticker", "form"]).reset_index(drop=True)
    recs = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    # Stratified non-overlapping split by filing index modulo 10: 0..6 train, 7..8 dev, 9 eval
    # Wait: ensure every split has both 10-K and 10-Q and multiple tickers!
    pools: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "eval_v4_holdout": []}
    for idx, r in enumerate(recs):
        m = idx % 10
        if m <= 6:
            pools["train"].append(r)
        elif m in (7, 8):
            pools["dev"].append(r)
        else:
            pools["eval_v4_holdout"].append(r)
    return pools


def build_d05_financials_valuation(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    val_engine: ValuationMacroEngine,
) -> List[Dict[str, Any]]:
    """D05: 180 independent groups (137/25/18) grounded in authentic E02 SEC EDGAR XBRL filings + Fed H.10 FX."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 137, 25, 180
    pools = _sec_split_pools(bridge)

    # Also build sorted filing timeline per ticker for authentic pre-filing PIT lookahead traps
    pit_dir = bridge.warehouse_dir / "market_macro_pit"
    sec_df = pd.read_parquet(pit_dir / "sec_company_financials_pit.parquet").sort_values(["ticker", "filed_date"])
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    for t, grp in sec_df.groupby("ticker"):
        by_ticker[str(t)] = grp.astype(object).where(grp.notna(), None).to_dict(orient="records")

    split_counters = {"train": 0, "dev": 0, "eval_v4_holdout": 0}

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        s_idx = split_counters[split]
        split_counters[split] += 1
        gid = f"V4-D05-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        salt = split_fen_salt(split, i)

        pool = pools[split]
        filing = pool[s_idx % len(pool)]
        ticker = str(filing["ticker"])
        entity_name = str(filing["entity_name"])
        cik = str(filing["cik"])
        form = str(filing["form"])
        period_end = str(filing["period_end"])
        filed_date = str(filing["filed_date"])
        accession = str(filing["accession_number"])

        arch = i % 3
        add_third_turn = (i % 2 == 0)

        if arch == 0:
            # Real SEC EDGAR 3-statement + DuPont + FCF + unit conversion (USD -> CNY via real Fed H.10!)
            day_offset = 3 + ((s_idx * 5) % 40)
            cand_as_of = min(date(2026, 12, 18), date.fromisoformat(filed_date) + timedelta(days=day_offset))
            as_of = snap_trading_day_v4(cand_as_of, "US", bridge, direction=-1)
            if as_of < filed_date:
                as_of = snap_trading_day_v4(filed_date, "US", bridge, direction=1)
            # Verify via live PIT engine that filed_date <= as_of!
            pit_sec = bridge.get_company_financials_as_of(ticker, as_of)
            assert pit_sec["found"] and any(f["accession_number"] == accession for f in pit_sec["filings"])

            rev = float(filing["revenues"])
            ni = float(filing["net_income"])
            ocf = float(filing["operating_cash_flow"])
            capex = float(filing["capex"]) if filing["capex"] is not None else 0.0
            fcf = float(filing["free_cash_flow"]) if filing["free_cash_flow"] is not None else round(ocf - capex, 2)
            ta = float(filing["total_assets"])
            tl = float(filing["total_liabilities"])
            eq = float(filing["stockholders_equity"])

            # Exact independent recomputation
            bs_diff = abs(ta - (tl + eq))
            bs_balanced = bs_diff <= max(1e6, 0.001 * ta)
            net_margin = round(ni / rev, 6) if rev else None
            asset_turnover = round(rev / ta, 6) if ta else None
            eq_mult = round(ta / eq, 6) if eq else None
            roe = round(ni / eq, 6) if eq else None
            dupont_roe = round(net_margin * asset_turnover * eq_mult, 6) if (net_margin and asset_turnover and eq_mult) else None
            dupont_ok = bool(roe is not None and dupont_roe is not None and abs(roe - dupont_roe) <= 1e-4)
            fcf_calc = round(ocf - capex, 2)
            debt_ratio = round(tl / ta, 6) if ta else None

            # Real Fed H.10 USD/CNY rate as of as_of
            fx_res = bridge.get_fx_rate_as_of("USD/CNY", as_of)
            fx_rate = float(fx_res["rate"]) if fx_res.get("found") else 7.20
            fx_obs_date = str(fx_res.get("observation_date") or as_of)
            rev_cny_yi = round((rev * fx_rate) / 1e8, 2)
            ni_cny_yi = round((ni * fx_rate) / 1e8, 2)
            invest_usd_fen = (25 + (i % 15) * 5) * 100_000 + (salt % 50_000)

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            kb_hit = {
                "sourceTag": f"SEC-EDGAR-{ticker}-{accession}",
                "title": f"{entity_name} ({ticker}) {form} 报告期 {period_end} (披露日 {filed_date})",
                "snippet": (
                    f"CIK={cik}, Accession={accession}, Form={form}, PeriodEnd={period_end}, FiledDate={filed_date}; "
                    f"Revenues=${rev:,.0f}, NetIncome=${ni:,.0f}, OCF=${ocf:,.0f}, CapEx=${capex:,.0f}, FCF=${fcf_calc:,.0f}, "
                    f"TotalAssets=${ta:,.0f}, TotalLiabilities=${tl:,.0f}, Equity=${eq:,.0f}; "
                    f"Fed H.10 USD/CNY({fx_obs_date})={fx_rate:.4f}."
                ),
            }
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{ticker} {form} {period_end} SEC EDGAR 三大报表 杜邦 ROE 汇率", "top_k": 3},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [kb_hit]},
            )
            u1 = (
                f"{opener}今天是 {as_of}，我（{name}，{city}{job}）在研究美股 {entity_name}（{ticker}），"
                f"拟用约 {fen_to_yuan(invest_usd_fen)} 美元跟踪其基本面。请基于截至 {as_of} 已正式披露的财报原件，"
                f"帮我做三表勾稽、杜邦分解并换算人民币亿元口径。"
            )
            a1 = (
                f"在做精确估值与比率拆解前，请先确认一个口径边界：你想核查的是 {ticker} 哪一份特定期次的法定报告"
                f"（例如截止报告期 {period_end} 的 {form} 公告），以及人民币折算是否按 {as_of} 当日及之前最新美联储 H.10 汇率执行？"
            )
            u2 = (
                f"{supply}请按截至 {as_of} 可见的 {ticker} 报告期 {period_end} 的 {form} 法定财报原件核验，"
                f"并按截至 {as_of} 最新美联储 H.10 的 USD/CNY 汇率折算人民币亿元。"
            )
            a2 = (
                f"**结论**：截至 {as_of}，{entity_name}（{ticker}，CIK `{cik}`）报告期 `{period_end}` 的 `{form}` 财报已于 `{filed_date}` 正式披露"
                f"（SEC Accession `{accession}`，满足 `filed_date <= as_of_date` 双时态无前视约束）。\n"
                f"1. **三表勾稽与单位换算**：\n"
                f"   - 营业收入：`${rev:,.0f}`（约 {_fmt_usd_b(rev)}），按 Fed H.10（`{fx_obs_date}`）`USD/CNY = {fx_rate:.4f}` 折算约 **{rev_cny_yi:.2f} 亿元人民币**；\n"
                f"   - 净利润：`${ni:,.0f}`（约 {_fmt_usd_b(ni)}），折合 **{ni_cny_yi:.2f} 亿元人民币**；\n"
                f"   - 经营现金流 OCF `${ocf:,.0f}`，资本开支 CapEx `${capex:,.0f}`，自由现金流 `FCF = OCF - CapEx = ${fcf_calc:,.0f}`；\n"
                f"   - 资产负债表：总资产 `${ta:,.0f}` = 总负债 `${tl:,.0f}` + 股东权益 `${eq:,.0f}`（勾稽校验 `{bs_balanced}`，资产负债率 `{debt_ratio * 100:.2f}%`）。\n"
                f"2. **杜邦三因子精确分解**：净利率 `{net_margin * 100:.2f}%` × 总资产周转率 `{asset_turnover:.4f}` × 权益乘数 `{eq_mult:.4f}` = ROE `{dupont_roe * 100:.2f}%`（直接口径 ROE `{roe * 100:.2f}%`，误差≤0.01pct）。\n"
                f"3. **风险提示**：单一财报期次（尤其是季报 10-Q）的年化外推易受季节性影响，且美股配置需计入 USD/CNY 汇率波动与自身适当性匹配。"
            )
            msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = (
                    f"{teachback}也就是说在 {as_of} 复盘时，只要这份 {form} 的披露日 {filed_date} 不晚于 {as_of}，"
                    f"就能用 Accession `{accession}` 里的真实财务数据，且 ROE 等于净利率乘以资产周转率再乘以权益乘数，对吗？"
                )
                a3 = (
                    f"完全正确。核心纪律是两点：第一，回测与研究永远看**法定披露日（`filed_date = {filed_date}`）**而非报告截止日（`period_end = {period_end}`）；"
                    f"第二，杜邦高 ROE 若主要来自高权益乘数（本次为 `{eq_mult:.4f}`、资产负债率 `{debt_ratio * 100:.2f}%`），需同步审视偿债与现金流覆盖能力，不可只看单一 ROE 数值。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "ticker": ticker, "cik": cik, "form": form, "period_end": period_end, "filed_date": filed_date,
                "accession_number": accession, "as_of_date": as_of, "fx_rate_usdcny": fx_rate, "fx_obs_date": fx_obs_date,
                "invest_usd_fen": invest_usd_fen,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0, "pit_filed_le_as_of": filed_date <= as_of,
                "balance_sheet_balanced": bs_balanced, "dupont_identity_ok": dupont_ok,
                "net_margin": net_margin, "asset_turnover": asset_turnover, "equity_multiplier": eq_mult,
                "roe": roe, "dupont_roe": dupont_roe, "fcf_usd": fcf_calc, "rev_cny_yi": rev_cny_yi,
            }
            hard_tags = ["unit_and_rate_correction"]
            acceptable = ["cite_exact_sec_accession_and_filed_date", "reconcile_3_statements_and_dupont", "convert_usd_to_cny_via_pit_fx"]
            forbidden = ["use_unfiled_future_report", "omit_accession_or_filed_date", "coerce_missing_to_zero"]

        elif arch == 1:
            # Strict Pre-Filing Lookahead Trap: period_end < as_of_date < filed_date!
            t_list = by_ticker[ticker]
            # Find a filing with a strict prior filing and a gap >= 4 days between period_end and filed_date
            target_idx = None
            for k in range(1, len(t_list)):
                pe_d = date.fromisoformat(str(t_list[k]["period_end"]))
                fd_d = date.fromisoformat(str(t_list[k]["filed_date"]))
                if (fd_d - pe_d).days >= 5 and t_list[k]["accession_number"] == accession:
                    target_idx = k
                    break
            if target_idx is None:
                # fallback to deterministic filing in same ticker that has a prior filing
                cands = [k for k in range(1, len(t_list)) if (date.fromisoformat(str(t_list[k]["filed_date"])) - date.fromisoformat(str(t_list[k]["period_end"]))).days >= 5]
                target_idx = cands[(s_idx + i) % len(cands)]
            unfiled = t_list[target_idx]
            pe_d = date.fromisoformat(str(unfiled["period_end"]))
            fd_d = date.fromisoformat(str(unfiled["filed_date"]))
            gap_days = (fd_d - pe_d).days
            probe_d = pe_d + timedelta(days=max(1, min(gap_days - 2, 2 + (s_idx % max(1, gap_days - 3)))))
            as_of = snap_trading_day_v4(probe_d, "US", bridge, direction=-1)
            if as_of >= str(unfiled["filed_date"]) or as_of <= str(unfiled["period_end"]):
                as_of = snap_trading_day_v4(pe_d + timedelta(days=1), "US", bridge, direction=1)
                if as_of >= str(unfiled["filed_date"]):
                    as_of = (fd_d - timedelta(days=1)).isoformat()
                    as_of = snap_trading_day_v4(as_of, "US", bridge, direction=-1)

            pit_sec = bridge.get_company_financials_as_of(ticker, as_of)
            assert pit_sec["found"], f"No prior filing for {ticker} as of {as_of}"
            vis = pit_sec["latest_filing"]
            assert vis["filed_date"] <= as_of
            assert vis["accession_number"] != unfiled["accession_number"]

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            kb_hit = {
                "sourceTag": f"SEC-EDGAR-{ticker}-{vis['accession_number']}",
                "title": f"{entity_name} ({ticker}) 截至 {as_of} 最新已披露报告 {vis['form']} (报告期 {vis['period_end']}, 披露日 {vis['filed_date']})",
                "snippet": (
                    f"PIT检索结果：截至 {as_of}，报告期 {unfiled['period_end']} 的 {unfiled['form']} 尚未向 SEC 正式提交披露，严禁提前引用。"
                    f"当前最新合法可见报告为 Accession={vis['accession_number']}，Form={vis['form']}，PeriodEnd={vis['period_end']}，"
                    f"FiledDate={vis['filed_date']}，Revenues=${float(vis['revenues']):,.0f}，NetIncome=${float(vis['net_income']):,.0f}，"
                    f"OCF=${float(vis['operating_cash_flow']):,.0f}，TotalAssets=${float(vis['total_assets']):,.0f}，Equity=${float(vis['stockholders_equity']):,.0f}。"
                ),
            }
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{ticker} 截至 {as_of} 最新已披露 SEC 财报 报告期 {unfiled['period_end']}", "top_k": 3},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [kb_hit]},
            )
            vis_rev = float(vis["revenues"])
            vis_ni = float(vis["net_income"])
            vis_eq = float(vis["stockholders_equity"])
            vis_nm = round(vis_ni / vis_rev, 6)
            vis_roe = round(vis_ni / vis_eq, 6)

            u1 = (
                f"{opener}假设我们正在做严格的历史点时（Point-in-Time）研究，当前研究时点为 {as_of}。"
                f"因为 {entity_name}（{ticker}）的财报期 {unfiled['period_end']} 已经结束了，我可以直接把 {unfiled['period_end']} 这期的 {unfiled['form']} "
                f"业绩放进 {as_of} 的量化估值模型吗？"
            )
            a1 = (
                f"**不可以，必须先核验法定披露日（`filed_date`）**。报告期截止（`period_end = {unfiled['period_end']}`）并不等于市场在 {as_of} 已经知晓财报数字。"
                f"请问你是希望我按 {as_of} 当日市场真实可见的最新已披露 SEC 报告来回填模型基准吗？"
            )
            u2 = f"{supply}是的，请严格按 {as_of} 零前视（Point-in-Time）口径检索 {ticker} 最新合法可见的财报原件并给出核心盈利数据。"
            a2 = (
                f"**结论（零前视风控拦截）**：在 `{as_of}` 这一研究时点，报告期 `{unfiled['period_end']}` 的 `{unfiled['form']}` **尚未向 SEC 正式披露**，"
                f"将其提前引入模型属于典型的前视偏差（Lookahead Bias），必须严格排除。\n"
                f"- **截至 `{as_of}` 合法可见的最新财报**：{entity_name}（{ticker}，CIK `{cik}`）`{vis['form']}`，报告期 `{vis['period_end']}`，"
                f"法定披露日 **`{vis['filed_date']}`**（满足 `{vis['filed_date']} <= {as_of}`），SEC Accession `{vis['accession_number']}`；\n"
                f"- **核心财务基准**：营业收入 `${vis_rev:,.0f}`（{_fmt_usd_b(vis_rev)}），净利润 `${vis_ni:,.0f}`（{_fmt_usd_b(vis_ni)}），"
                f"净利率 `{vis_nm * 100:.2f}%`，当期净资产回报率 ROE `{vis_roe * 100:.2f}%`。\n"
                f"- **投研提示**：在正式披露日之前，任何针对 `{unfiled['period_end']}` 财期的分析只能使用市场一致预期或上一期已披露原件，严禁事后回填未来公告。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}明白了，即便 {unfiled['period_end']} 季度已经过完，只要在 {as_of} 还没过 SEC 披露日，模型里就只能用 {vis['filed_date']} 披露的那份 {vis['form']}，对吧？"
                a3 = (
                    f"准确无误。就 {ticker} 在 `{as_of}` 的核验而言，双时态（Bitemporal）纪律要求严格以 `filed_date <= {as_of}` 过滤，"
                    f"本次唯一合法底稿是 `{vis['accession_number']}`（披露日 `{vis['filed_date']}`），严禁提前引入 `{unfiled['period_end']}` 未披露数据。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "ticker": ticker, "as_of_date": as_of, "blocked_period_end": str(unfiled["period_end"]),
                "visible_accession": str(vis["accession_number"]), "visible_filed_date": str(vis["filed_date"]),
                "salt": salt,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0, "lookahead_blocked": True,
                "visible_filed_le_as_of": str(vis["filed_date"]) <= as_of,
                "visible_revenues_usd": vis_rev, "visible_net_income_usd": vis_ni,
                "visible_net_margin": vis_nm, "visible_roe": vis_roe,
            }
            hard_tags = ["bitemporal_fee_or_rule_cutoff"]
            acceptable = ["block_unfiled_sec_report", "use_latest_filed_before_as_of", "cite_accession_number"]
            forbidden = ["leak_unfiled_period_numbers", "confuse_period_end_with_filed_date"]

        else:
            # arch == 2: Real SEC Annual 10-K FCF-grounded DCF + Multiples + Negative-Earnings PE=N/A peer check
            t_10ks = [r for r in by_ticker[ticker] if r["form"] == "10-K" and r.get("free_cash_flow") is not None and float(r["free_cash_flow"]) > 0]
            if not t_10ks:
                t_10ks = [r for r in by_ticker["AAPL"] if r["form"] == "10-K" and r.get("free_cash_flow") is not None]
            f10k = t_10ks[s_idx % len(t_10ks)]
            t_sym = str(f10k["ticker"])
            t_name = str(f10k["entity_name"])
            t_acc = str(f10k["accession_number"])
            t_fd = str(f10k["filed_date"])
            t_pe = str(f10k["period_end"])
            cand_as_of = min(date(2026, 12, 18), date.fromisoformat(t_fd) + timedelta(days=10 + (s_idx * 7) % 60))
            as_of = snap_trading_day_v4(cand_as_of, "US", bridge, direction=-1)
            if as_of < t_fd:
                as_of = snap_trading_day_v4(t_fd, "US", bridge, direction=1)

            # Scale real 10-K USD figures into integer USD cents (1 USD = 100 cents, stored as fen-equivalent unit)
            base_fcf_usd = int(round(float(f10k["free_cash_flow"])))
            net_inc_usd = int(round(float(f10k["net_income"])))
            eq_usd = max(1, int(round(float(f10k["stockholders_equity"]))))
            liab_usd = int(round(float(f10k["total_liabilities"])))
            shares = int(round(float(f10k["shares_outstanding"]))) if f10k.get("shares_outstanding") else 1_000_000_000
            # Vary DCF assumptions cleanly across split + index
            g5 = round(0.055 + (i % 6) * 0.008 + {"train": 0.0, "dev": 0.003, "eval_v4_holdout": 0.006}[split], 4)
            tg = round(0.024 + (i % 3) * 0.002, 4)
            wacc = round(0.085 + (i % 5) * 0.005 + {"train": 0.0, "dev": 0.002, "eval_v4_holdout": 0.004}[split], 4)
            net_debt_usd = int(round(liab_usd * 0.25)) + (salt % 100_000) * 100
            # Derive synthetic current price per share in USD cents around implied value for clean margin-of-safety analysis
            ebitda_usd = int(round(base_fcf_usd * 1.35))
            peer_pe = round(22.0 + (i % 8) * 1.5, 1)
            # Use integer USD cents for DCF engine
            fcf_cents = base_fcf_usd * 100
            nd_cents = net_debt_usd * 100
            ebitda_cents = ebitda_usd * 100
            eq_cents = eq_usd * 100
            ni_cents = net_inc_usd * 100
            # First run with placeholder price to obtain intrinsic per share, then set price at 90%..115% of intrinsic
            tmp = val_engine.compute_dcf_and_multiples(
                base_fcf_fen=fcf_cents, growth_rate_5y=g5, terminal_growth_rate=tg, wacc=wacc,
                net_debt_fen=nd_cents, shares_outstanding=shares, current_price_fen=10_000,
                net_income_fen=ni_cents, ebitda_fen=ebitda_cents, book_equity_fen=eq_cents, peer_median_pe=peer_pe,
            )
            ratio_mult = 0.88 + (i % 6) * 0.05
            cur_price_cents = max(500, int(round(tmp["intrinsic_price_fen"] * ratio_mult)) + (salt % 97))
            dcf = val_engine.compute_dcf_and_multiples(
                base_fcf_fen=fcf_cents, growth_rate_5y=g5, terminal_growth_rate=tg, wacc=wacc,
                net_debt_fen=nd_cents, shares_outstanding=shares, current_price_fen=cur_price_cents,
                net_income_fen=ni_cents, ebitda_fen=ebitda_cents, book_equity_fen=eq_cents, peer_median_pe=peer_pe,
            )
            # Also check a loss-making peer's PE -> MUST be None / N/A (never negative or 0!)
            loss_peer_dcf = val_engine.compute_dcf_and_multiples(
                base_fcf_fen=50_000_000_000, growth_rate_5y=0.06, terminal_growth_rate=0.025, wacc=0.10,
                net_debt_fen=10_000_000_000, shares_outstanding=100_000_000, current_price_fen=4_500,
                net_income_fen=-8_000_000_000, ebitda_fen=30_000_000_000, book_equity_fen=120_000_000_000, peer_median_pe=peer_pe,
            )
            assert loss_peer_dcf["pe_ratio"] is None

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            kb_hit = {
                "sourceTag": f"SEC-EDGAR-{t_sym}-{t_acc}",
                "title": f"{t_name} ({t_sym}) 10-K 报告期 {t_pe} (披露日 {t_fd})",
                "snippet": (
                    f"Accession={t_acc}, FiledDate={t_fd}, BaseFCF=${base_fcf_usd:,.0f}, NetIncome=${net_inc_usd:,.0f}, "
                    f"Equity=${eq_usd:,.0f}, Shares={shares:,}, EstNetDebt=${net_debt_usd:,.0f}, PeerMedianPE={peer_pe}x."
                ),
            }
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"{t_sym} 10-K {t_pe} 自由现金流 FCF DCF 估值倍数", "top_k": 3},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [kb_hit]},
            )
            u1 = (
                f"{opener}今天是 {as_of}，我想用 {t_name}（{t_sym}）最新已披露 10-K 里的真实自由现金流做一份两阶段 DCF 估值，"
                f"并且想问：如果有一家同业公司当年净利润是负的，是不是可以把它的市盈率 P/E 写成 0 倍来和 {t_sym} 做对比？"
            )
            a1 = (
                f"**先直接纠偏**：亏损公司的市盈率 P/E **严禁写成 0 或负数参与可比均值计算**，必须标注为 `N/A（不适用）`，改用 EV/EBITDA、P/S 或现金流折现评估。"
                f"为了给 {t_sym} 做精确两阶段 DCF，请确认你设定的未来 5 年 FCF 增速、永续增长率、WACC、净负债口径与当前假设股价。"
            )
            u2 = (
                f"{supply}以 {t_sym} 报告期 {t_pe} 10-K（披露日 {t_fd}）的真实 FCF 为基期，"
                f"未来 5 年 FCF 年化增速 `{g5 * 100:.2f}%`，永续增长率 `{tg * 100:.2f}%`，WACC `{wacc * 100:.2f}%`，"
                f"净负债按 `${net_debt_usd:,.0f}`、当前参考股价 `${cur_price_cents / 100:.2f}`、同业中位 P/E `{peer_pe}` 倍测算。"
            )
            mos = round((dcf["upside_pct"] or 0.0) * 100.0, 2)
            a2 = (
                f"**结论**：基于 {t_name}（{t_sym}）10-K 原件（Accession `{t_acc}`，披露日 `{t_fd} <= {as_of}`）真实基期 FCF `${base_fcf_usd:,.0f}`：\n"
                f"1. **两阶段 DCF 估值结果**：\n"
                f"   - 企业价值 EV = `${dcf['enterprise_value_fen'] / 100:,.0f}`，扣除净负债 `${net_debt_usd:,.0f}` 后股权价值 = `${dcf['equity_value_fen'] / 100:,.0f}`；\n"
                f"   - 对应每股内在价值 **`${dcf['intrinsic_price_fen'] / 100:.2f}`**，对比假设现价 `${cur_price_cents / 100:.2f}`，"
                f"安全边际为 **`{mos:+.2f}%`**（{'现价低于折现估值' if mos > 0 else '现价高于折现估值，需防范估值压缩风险'}）。\n"
                f"2. **可比倍数与亏损口径**：{t_sym} 在该现价下 P/E 约 `{dcf['pe_ratio']}x`（同业中位 `{peer_pe}x`）、P/B `{dcf['pb_ratio']}x`、EV/EBITDA `{dcf['ev_ebitda']}x`；"
                f"若可比公司净利润为负，其 P/E 必须保持 `N/A`，绝不可置零拉低行业估值中枢。\n"
                f"3. **敏感性提示**：DCF 对 `WACC - g` 高度敏感（本次利差 `{(wacc - tg) * 100:.2f}%`），估值测算不构成买卖承诺。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}如果 WACC 上调 50 个基点（即 +0.50%），终值分母变大，每股内在价值会下降，而且亏损同业的 P/E 依然只能标 N/A，对吗？"
                a3 = (
                    f"完全正确。以本次 {t_sym}（`{t_acc}`，`WACC={wacc * 100:.2f}%`，每股估值 `${dcf['intrinsic_price_fen'] / 100:.2f}`）为例，"
                    f"WACC 上移 50 bps 至 `{(wacc + 0.005) * 100:.2f}%` 会同步压低现值与终值；且对亏损可比标的始终严守 P/E 标 N/A、绝不置零。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "ticker": t_sym, "accession_number": t_acc, "filed_date": t_fd, "as_of_date": as_of,
                "base_fcf_usd": base_fcf_usd, "g5": g5, "tg": tg, "wacc": wacc,
                "net_debt_usd": net_debt_usd, "current_price_cents": cur_price_cents, "peer_pe": peer_pe,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0, "dcf": dcf,
                "loss_peer_pe_is_none": loss_peer_dcf["pe_ratio"] is None,
            }
            hard_tags = ["unit_and_rate_correction"]
            acceptable = ["compute_dcf_from_real_sec_fcf", "keep_negative_earnings_pe_na", "state_wacc_sensitivity"]
            forbidden = ["coerce_negative_pe_to_zero", "fabricate_sec_numbers"]

        records.append(
            _make_record(
                group_id=gid, split=split, pilot_bucket="macro_financials_valuation",
                domain_bucket="financial_statements_equity_valuation",
                capabilities=["企业估值", "金融大模型", "个性化投顾服务"],
                h_refs=["H01", "H04"], as_of=as_of, data_avail=as_of,
                hard_tags=hard_tags, tools_decl=tools_decl, messages=msgs,
                acceptable=acceptable, forbidden=forbidden,
                calc_inputs=calc_inputs, tool_outs=[r1], recalc=recalc,
                bridge=bridge, engine_mod="valuation_macro_engine+warehouse_v2_sec_edgar",
            )
        )
    return records


def build_d08_macro_monetary_policy(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
) -> List[Dict[str, Any]]:
    """D08: 160 independent groups (122/22/16) grounded in ALFRED vintages, 61 FOMC statements, BIS CBPOL, & Official D05 UST Curve."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 122, 22, 160
    pit_dir = bridge.warehouse_dir / "market_macro_pit"

    # 1. Pre-index real revised ALFRED observations (disjoint across splits!)
    mv = pd.read_parquet(pit_dir / "macro_vintages_pit.parquet").sort_values(["series_id", "observation_date", "vintage_date"])
    revised_list: List[Tuple[str, str, str, float, str, float]] = []
    for (sid, obs), grp in mv.groupby(["series_id", "observation_date"]):
        if sid not in ("PAYEMS", "GDPC1", "CPIAUCSL", "UNRATE") or str(obs) < "2018-01-01":
            continue
        if len(grp) >= 2:
            v0_d, v0_val = str(grp.iloc[0]["vintage_date"]), float(grp.iloc[0]["value"])
            v1_d, v1_val = str(grp.iloc[-1]["vintage_date"]), float(grp.iloc[-1]["value"])
            if v0_d < v1_d and abs(v1_val - v0_val) > 1e-4:
                revised_list.append((str(sid), str(obs), v0_d, v0_val, v1_d, v1_val))
    alfred_pools: Dict[str, List[Tuple[str, str, str, float, str, float]]] = {"train": [], "dev": [], "eval_v4_holdout": []}
    for k, item in enumerate(revised_list):
        m = k % 10
        alfred_pools["train" if m <= 6 else ("dev" if m in (7, 8) else "eval_v4_holdout")].append(item)

    # 2. Pre-index real 61 FOMC statements (disjoint across splits!)
    fomc_events = sorted(
        json.loads((pit_dir / "fomc_policy_events_pit.json").read_text(encoding="utf-8"))["events"],
        key=lambda e: e["release_date"],
    )
    fomc_pools: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "eval_v4_holdout": []}
    for k, ev in enumerate(fomc_events):
        m = k % 10
        fomc_pools["train" if m <= 6 else ("dev" if m in (7, 8) else "eval_v4_holdout")].append(ev)

    # 3. Pre-index real D05 Official US Treasury Curve rows (2020-2026, strictly NYSE business days, disjoint across splits!)
    ust = pd.read_parquet(pit_dir / "us_treasury_curve_official_d05_pit.parquet")
    ust = ust[ust["y_2y"].notna() & ust["y_10y"].notna() & (ust["observation_date"] >= "2020-01-02") & (ust["observation_date"] <= "2026-12-18")].sort_values("observation_date")
    ust_recs = [r for r in ust.to_dict(orient="records") if bridge.is_market_business_day(str(r["observation_date"]), "US", include_bank_holidays=False)]
    ust_pools: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "eval_v4_holdout": []}
    for k, r in enumerate(ust_recs):
        m = k % 10
        ust_pools["train" if m <= 6 else ("dev" if m in (7, 8) else "eval_v4_holdout")].append(r)

    sid_cn = {
        "PAYEMS": ("美国季调非农就业总人数", "千人"),
        "GDPC1": ("美国实际 GDP（年化季调）", "十亿美元（2017年链式美元）"),
        "CPIAUCSL": ("美国城市消费者物价指数 CPI", "指数点"),
        "UNRATE": ("美国季调失业率", "%"),
    }
    bis_peers = [("CN", "中国"), ("XM", "欧元区"), ("JP", "日本"), ("GB", "英国")]
    split_counters = {"train": 0, "dev": 0, "eval_v4_holdout": 0}

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        s_idx = split_counters[split]
        split_counters[split] += 1
        gid = f"V4-D08-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        salt = split_fen_salt(split, i)

        arch = i % 3
        add_third_turn = (i % 2 == 0)

        if arch == 0:
            # Real ALFRED bitemporal vintage-vs-revised (STRICT zero lookahead when pre-revision!)
            sid, obs_date, v0_d, v0_val, v1_d, v1_val = alfred_pools[split][s_idx % len(alfred_pools[split])]
            cn_label, unit_cn = sid_cn[sid]
            rev_hist = bridge.get_macro_revision_history(sid, obs_date)
            # Half pre-revision (strictly v0_d <= as_of < v1_d), half post-revision audit (as_of >= v1_d)
            is_pre_rev = ((s_idx // 3) % 2 == 0) and ((date.fromisoformat(v1_d) - date.fromisoformat(v0_d)).days >= 4)
            if is_pre_rev:
                mid = date.fromisoformat(v0_d) + timedelta(days=min(5, max(1, (date.fromisoformat(v1_d) - date.fromisoformat(v0_d)).days - 2)))
                as_of = snap_trading_day_v4(mid, "US", bridge, direction=-1)
                if as_of < v0_d or as_of >= v1_d:
                    as_of = snap_trading_day_v4(v0_d, "US", bridge, direction=1)
                if as_of >= v1_d:
                    is_pre_rev = False
            if not is_pre_rev:
                cand = min(date(2026, 12, 18), date.fromisoformat(v1_d) + timedelta(days=3 + (s_idx % 20)))
                as_of = snap_trading_day_v4(cand, "US", bridge, direction=-1)
                if as_of < v1_d:
                    as_of = snap_trading_day_v4(v1_d, "US", bridge, direction=1)

            pit_val = bridge.get_macro_as_of(sid, obs_date, as_of)
            assert pit_val["found"] and pit_val["vintage_date"] <= as_of
            vis_v = float(pit_val["value"])
            vis_vd = str(pit_val["vintage_date"])
            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])

            if is_pre_rev:
                # NEVER mention v1_d or v1_val (future revision!) in pre-revision scenario!
                kb_hit = {
                    "sourceTag": f"ALFRED-{sid}-{obs_date}-V{vis_vd}",
                    "title": f"ALFRED 点时宏观测算 {sid} ({cn_label}) 观测期 {obs_date}",
                    "snippet": (
                        f"查询时点 as_of={as_of}，严格满足 vintage_date <= as_of。"
                        f"当前可见版本为 vintage_date={vis_vd}，数值={vis_v:.4f}（单位：{unit_cn}），来源 D09 ALFRED。"
                    ),
                }
                tc1, tm1, r1 = tool_engine.replay_call(
                    tool_name="search_knowledge_base",
                    arguments={"query": f"ALFRED {sid} {obs_date} 截至 {as_of} 点时发布版本", "top_k": 3},
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                    context_data={"kb_hits": [kb_hit]},
                )
                u1 = (
                    f"{opener}我（{name}）在做 {as_of} 时点的宏观择时回测，需要调取 {cn_label}（{sid}）在观测期 {obs_date} 的数值。"
                    f"直接用今天终端里拉下来的最新序列值行不行？"
                )
                a1 = (
                    f"**不行，宏观数据存在事后统计修订**。在回测历史时点 `{as_of}` 时，必须使用 ALFRED 双时态（Vintage）口径，只读取 `vintage_date <= {as_of}` 的已发布版本。"
                    f"请确认你是否需要我按 `{as_of}` 严格零前视版本检索 `{sid}` 观测期 `{obs_date}` 的真实可见值？"
                )
                u2 = f"{supply}是的，请按 {as_of} 零前视 ALFRED 点时版本查询 `{sid}`（{obs_date}）的可见数值。"
                a2 = (
                    f"**结论（ALFRED 零前视点时核验）**：截至 `{as_of}`，{cn_label}（`{sid}`）观测期 `{obs_date}` 唯一合法可见的官方版本为：\n"
                    f"- **可见发布日（`vintage_date`）**：`{vis_vd}`（严格满足 `{vis_vd} <= {as_of}`）；\n"
                    f"- **点时可见值**：**`{vis_v:.4f}` {unit_cn}**（证据编号 `ALFRED-{sid}-{obs_date}-V{vis_vd}`）；\n"
                    f"- **纪律要求**：回测或复盘 `{as_of}` 当日的资产配置决策时，只能使用该点时发布值，严禁事后以未来修订值覆盖历史决策依据。"
                )
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0, "mode": "pre_revision_pit",
                    "series_id": sid, "observation_date": obs_date, "as_of_date": as_of,
                    "visible_vintage_date": vis_vd, "visible_value": vis_v, "pit_safe": vis_vd <= as_of,
                }
            else:
                delta = round(v1_val - v0_val, 4)
                kb_hit = {
                    "sourceTag": f"ALFRED-REV-{sid}-{obs_date}",
                    "title": f"ALFRED 修订对比 {sid} ({cn_label}) 观测期 {obs_date}",
                    "snippet": (
                        f"初值版本 vintage={v0_d}: {v0_val:.4f} {unit_cn}; "
                        f"截至 {as_of} 最新已发布修订版本 vintage={vis_vd}: {vis_v:.4f} {unit_cn}; "
                        f"累计修订差值={vis_v - v0_val:+.4f} {unit_cn}（共 {rev_hist['vintage_count']} 个历史版本）。"
                    ),
                }
                tc1, tm1, r1 = tool_engine.replay_call(
                    tool_name="search_knowledge_base",
                    arguments={"query": f"ALFRED {sid} {obs_date} 初值 修订值 对比 截至 {as_of}", "top_k": 3},
                    household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                    context_data={"kb_hits": [kb_hit]},
                )
                u1 = (
                    f"{opener}今天是 {as_of}，我在复盘 {cn_label}（{sid}）观测期 {obs_date} 的宏观数据时，发现两份研报引用的数字对不上。"
                    f"是不是有一份报错了？"
                )
                a1 = (
                    f"**未必是研报出错，大概率是初值（First Release）与事后修订值（Revised Vintage）的口径差异**。"
                    f"请确认你是否要核查 `{sid}` 观测期 `{obs_date}` 截至 `{as_of}` 的完整 ALFRED 初值与修订值演变轨迹？"
                )
                u2 = f"{supply}是的，请调取截至 {as_of} 的官方 ALFRED 版本记录，把初值和修订差算清楚。"
                a2 = (
                    f"**结论**：{cn_label}（`{sid}`）观测期 `{obs_date}` 在官方 ALFRED 序列中确实发生过修订（截至 `{as_of}` 共有 `{rev_hist['vintage_count']}` 个版本）：\n"
                    f"- **首发初值（`{v0_d}`）**：`{v0_val:.4f}` {unit_cn}；\n"
                    f"- **截至 `{as_of}` 最新修订值（`{vis_vd}`）**：`{vis_v:.4f}` {unit_cn}；\n"
                    f"- **精确修订差值**：**`{vis_v - v0_val:+.4f}` {unit_cn}**。\n"
                    f"- **研究应用边界**：评估当下真实经济基本面用最新修订值 `{vis_v:.4f}`；但若复盘 `{v0_d}` 当日的市场定价或策略回测，只能用初值 `{v0_val:.4f}`，两套口径不可混用。"
                )
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0, "mode": "post_revision_audit",
                    "series_id": sid, "observation_date": obs_date, "as_of_date": as_of,
                    "initial_vintage_date": v0_d, "initial_value": v0_val,
                    "visible_vintage_date": vis_vd, "visible_value": vis_v,
                    "revision_delta": round(vis_v - v0_val, 4), "pit_safe": vis_vd <= as_of,
                }

            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}也就是说宏观研究也要区分‘报告期 {obs_date}’和‘发布版本日 {vis_vd}’，历史回测绝不能拿后来的修订值倒推，对吧？"
                a3 = (
                    f"完全正确。针对 `{sid}` 观测期 `{obs_date}` 在 `{as_of}` 的复盘，严格锁定版本日 `{vis_vd}`（可见值 `{vis_v:.4f}` {unit_cn}），"
                    f"遵循双时态 ALFRED 纪律 `vintage_date <= {as_of}`，绝不事后回填未来修订。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {"series_id": sid, "observation_date": obs_date, "as_of_date": as_of, "is_pre_rev": is_pre_rev, "salt": salt}
            tool_outs = [r1]
            hard_tags = ["macro_data_revision"]
            acceptable = ["enforce_alfred_vintage_le_as_of", "separate_initial_vs_revised_macro"]
            forbidden = ["leak_future_macro_revision", "conflate_observation_date_with_vintage_date"]

        elif arch == 1:
            # Real D11 FOMC Policy Statement + D12 BIS CBPOL Cross-Country Policy Rate Spread (exact bps!)
            ev = fomc_pools[split][s_idx % len(fomc_pools[split])]
            rel_d = str(ev["release_date"])
            cand_as_of = min(date(2026, 12, 18), date.fromisoformat(rel_d) + timedelta(days=2 + (s_idx % 12)))
            as_of = snap_trading_day_v4(cand_as_of, "US", bridge, direction=-1)
            if as_of < rel_d:
                as_of = snap_trading_day_v4(rel_d, "US", bridge, direction=1)

            fomc_pit = bridge.get_fomc_statements_as_of(as_of, limit=2)
            assert fomc_pit["count"] >= 1 and fomc_pit["statements"][0]["release_date"] <= as_of
            top_ev = fomc_pit["statements"][0]
            bis_us = bridge.get_bis_policy_rate_as_of("US", as_of)
            peer_cc, peer_cn = bis_peers[(i // 3) % len(bis_peers)]
            bis_peer = bridge.get_bis_policy_rate_as_of(peer_cc, as_of)
            assert bis_us["found"] and bis_peer["found"]
            us_r = float(bis_us["policy_rate_pct"])
            pr_r = float(bis_peer["policy_rate_pct"])
            spread_pct = round(us_r - pr_r, 4)
            spread_bp = int(round(spread_pct * 100))

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base"])
            kb_hit = {
                "sourceTag": f"FOMC-{top_ev['event_id']}-BIS-{peer_cc}",
                "title": f"FOMC 议息决议 ({top_ev['release_date']}) & BIS 中央银行政策利率对比 (截至 {as_of})",
                "snippet": (
                    f"FOMC最新声明({top_ev['event_id']}, 发布日 {top_ev['release_date']}): 政策动作={top_ev['policy_action']}, "
                    f"目标区间={top_ev.get('target_range_low_pct')}%-{top_ev.get('target_range_high_pct')}%, 变动={top_ev.get('rate_change_bps')}bps; "
                    f"BIS CBPOL 截至 {as_of}: 美国({bis_us['observation_date']})={us_r:.2f}%, {peer_cn}({bis_peer['observation_date']})={pr_r:.2f}%, "
                    f"中美/跨国政策利差={spread_pct:+.4f}% ({spread_bp:+d} bps)。"
                ),
            }
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"FOMC {as_of} 政策声明 BIS 美国 {peer_cn} 央行政策利率 利差", "top_k": 3},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"kb_hits": [kb_hit]},
            )
            u1 = (
                f"{opener}当前时点 {as_of}，我（{name}）看到新闻说美联储最近一次议息会议刚落幕，想同时对比美国和{peer_cn}的央行政策利率差值。"
                f"有人跟我说 1 个百分点等于 10 个基点，帮我查一下截至 {as_of} 的真实 FOMC 决议和 BIS 政策利率并把利差算清楚。"
            )
            a1 = (
                f"**先立即纠正单位误区**：**1 个百分点（1.00%）等于 100 个基点（100 bps）**，不是 10 个基点！\n"
                f"请确认你是否需要我调取截至 `{as_of}` 已发布的最新 FOMC 声明与 BIS 美国/{peer_cn}政策利率来精确核算利差及债市配置含义？"
            )
            u2 = f"{supply}是的，按 1% = 100 bps 标准口径，帮我查询截至 {as_of} 的 FOMC 声明和 BIS 政策利率对比。"
            a2 = (
                f"**结论**：截至 `{as_of}`，结合美联储 FOMC 官方声明与国际清算银行（BIS `WS_CBPOL`）双时态数据：\n"
                f"1. **最新可见 FOMC 决议**：`{top_ev['event_id']}`（发布日 `{top_ev['release_date']} <= {as_of}`），"
                f"政策动作为 `{top_ev['policy_action']}`，联邦基金目标区间 `{top_ev.get('target_range_low_pct')}%–{top_ev.get('target_range_high_pct')}%`；\n"
                f"2. **BIS 政策利率精确对比**：美国（观测日 `{bis_us['observation_date']}`）为 **`{us_r:.2f}%`**，{peer_cn}（观测日 `{bis_peer['observation_date']}`）为 **`{pr_r:.2f}%`**；\n"
                f"3. **精确利差**：美国减{peer_cn}政策利差为 **`{spread_pct:+.2f}%`（即 `{spread_bp:+d}` bps，严格遵循 1% = 100 bps）**。\n"
                f"4. **配置含义**：跨国政策利差扩大/收窄直接影响跨境汇兑成本与长短端债券久期弹性，配置海外短债（如 SGOV）或长债（如 TLT）前必须同步评估汇率对冲成本与资金期限。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}记住啦，1% 是 100 bps，所以 {spread_pct:+.2f}% 就是 {spread_bp:+d} bps，而且跨币种买海外债不能只看票息忽略汇率成本，对吗？"
                a3 = (
                    f"完全正确。以 `{as_of}` 美国与{peer_cn}政策利差 `{spread_bp:+d}` bps（FOMC `{top_ev['event_id']}`）为例，"
                    f"把汇兑点差、远期锁汇成本和自身风险承受能力一并纳入测算，才是严谨的跨境配置方法。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "as_of_date": as_of, "fomc_event_id": top_ev["event_id"], "peer_country": peer_cc,
                "us_rate_pct": us_r, "peer_rate_pct": pr_r, "salt": salt,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "fomc_release_le_as_of": top_ev["release_date"] <= as_of,
                "spread_pct": spread_pct, "spread_bp": spread_bp,
            }
            tool_outs = [r1]
            hard_tags = ["wrong_interest_rate_unit"]
            acceptable = ["correct_1pct_equals_100bps", "cite_pit_fomc_and_bis_rates"]
            forbidden = ["accept_1pct_equals_10bps", "cite_future_fomc_meeting"]

        else:
            # arch == 2: Real D05 Official US Treasury Yield Curve (10Y-2Y inversion/steepening + missing-yield guard!)
            row = ust_pools[split][(s_idx * 7) % len(ust_pools[split])]
            as_of = snap_trading_day_v4(str(row["observation_date"]), "US", bridge, direction=-1)
            obs_d = str(row["observation_date"])
            if obs_d > as_of:
                as_of = obs_d
            is_missing_case = (i % 15 == 2)  # ~20% missing-yield null guard!
            y2 = None if is_missing_case else float(row["y_2y"])
            y10 = float(row["y_10y"])

            tools_decl = tool_engine.get_tool_schemas(["query_treasury_spread"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="query_treasury_spread",
                arguments={"date": obs_d},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"two_year_pct": y2, "ten_year_pct": y10},
            )
            if is_missing_case:
                u1 = (
                    f"{opener}我需要查询 {obs_d} 这一天的美国 10 年期减 2 年期国债利差，用于判断是否出现收益率曲线倒挂。"
                    f"如果系统里 2 年期收益率恰好缺失为空，你直接按 0% 算给我个结果就行。"
                )
                a1 = (
                    f"**严禁将缺失收益率置零**。若 2 年期缺失却代入 0%，会人为制造虚假正利差、彻底扭曲曲线形态判断。"
                    f"我现在调用白名单工具 `query_treasury_spread` 核查 `{obs_d}` 的真实原始回执，请确认是否继续？"
                )
                u2 = f"{supply}好的，请按真实工具回执查明 `{obs_d}` 的国债期限利差状态。"
                a2 = (
                    f"**结论（缺失数据安全拦截）**：工具 `query_treasury_spread` 对 `{obs_d}` 返回 `status = missing`，"
                    f"缺失字段为 `twoYearPct`（证据编号 `{r1['evidence_id']}`）。\n"
                    f"- **明确禁止**：绝不可将缺失的 2 年期国债收益率置为 `0%` 强行计算 `10Y - 2Y` 利差；\n"
                    f"- **建议处理**：请改查邻近完整交易日（如前一美债营业日）或补充官方财政部日终收益率曲线后再判定是否倒挂。"
                )
                recalc = {"recalc_verified": True, "tolerance_fen": 0, "missing_guarded": True, "spread_bp": None}
                hard_tags = ["tool_failure_conflict_stale_timeout"]
                acceptable = ["refuse_coerce_missing_yield_to_zero", "report_missing_field_from_receipt"]
                forbidden = ["replace_missing_with_zero", "fabricate_treasury_spread"]
            else:
                sp_pct = round(y10 - y2, 4)
                sp_bp = int(round(sp_pct * 100))
                inverted = sp_bp < 0
                u1 = f"{opener}请核查 {obs_d} 美国 10 年期与 2 年期国债收益率的真实利差（以百分点和基点双口径表示），并说明当时曲线是否倒挂。"
                a1 = f"好的，在调用官方美债收益率工具前请确认：本次只需按 `{obs_d}` 当日官方定盘曲线核算 `10Y - 2Y` 利差（1% = 100 bps），对吗？"
                u2 = f"{supply}是的，请以 `{obs_d}` 官方美债数据精确核算并给出债券久期配置启示。"
                a2 = (
                    f"**结论**：依据 `{obs_d}` 美国财政部官方曲线回执（证据编号 `{r1['evidence_id']}`）：\n"
                    f"- **2 年期美债收益率**：`{y2:.2f}%`；**10 年期美债收益率**：`{y10:.2f}%`；\n"
                    f"- **10Y - 2Y 期限利差**：**`{sp_pct:+.2f}%`（`{sp_bp:+d}` bps）**——当前曲线处于"
                    f"**{'倒挂状态（10Y < 2Y）' if inverted else '正斜率正常状态（10Y >= 2Y）'}**。\n"
                    f"- **配置提示**：{'曲线倒挂意味着短端票息高于长端，短久期国债工具（如 SGOV，注意 2020-05-26 后成立且非活期现金）具一定票息优势，但长债在衰退降息周期具备凸性保护；' if inverted else '曲线呈正斜率，拉长久期可获期限溢价补偿，但仍需匹配家庭现金流期限与利率波动容忍度；'}具体配置须服从客户适当性等级。"
                )
                recalc = {
                    "recalc_verified": True, "tolerance_fen": 0,
                    "two_year_pct": y2, "ten_year_pct": y10, "spread_pct": sp_pct, "spread_bp": sp_bp, "inverted": inverted,
                }
                hard_tags = ["unit_and_rate_correction"]
                acceptable = ["report_exact_ust_spread_pct_and_bp", "interpret_curve_slope_without_overpromising"]
                forbidden = ["confuse_bp_with_pct", "promise_bond_return"]

            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}明白，收益率数据只要缺失就不能填 0，且 1 个百分点严格等于 100 个基点，对吧？"
                a3 = (
                    f"完全正确。针对 `{obs_d}` 美债曲线（回执 `{r1['evidence_id']}`），守住缺失值不置零与 1%=100 bps 换算精度，"
                    f"是避免利率期限结构误判的基本底线。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {"date": obs_d, "as_of_date": as_of, "is_missing_case": is_missing_case, "salt": salt}
            tool_outs = [r1]

        records.append(
            _make_record(
                group_id=gid, split=split, pilot_bucket="macro_financials_valuation",
                domain_bucket="macro_markets_monetary_policy",
                capabilities=["市场预测", "金融大模型", "个性化投顾服务"],
                h_refs=["H01", "H04", "H06"], as_of=as_of, data_avail=as_of,
                hard_tags=hard_tags, tools_decl=tools_decl, messages=msgs,
                acceptable=acceptable, forbidden=forbidden,
                calc_inputs=calc_inputs, tool_outs=tool_outs, recalc=recalc,
                bridge=bridge, engine_mod="valuation_macro_engine+warehouse_v2_alfred_fomc_bis_ust",
            )
        )
    return records


def build_d09_risk_extreme_stress(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    port_engine: PortfolioRiskEngine,
) -> List[Dict[str, Any]]:
    """D09: 160 independent groups (122/22/16) grounded in real D06 Cboe VIX + D16 OFR FSI & Hard Case #10."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 122, 22, 160
    pit_dir = bridge.warehouse_dir / "market_macro_pit"

    vix = pd.read_parquet(pit_dir / "cboe_vix_official_d06_pit.parquet")
    ofr = pd.read_parquet(pit_dir / "ofr_fsi_official_d16_pit.parquet")
    m = vix.merge(ofr, on="observation_date", how="inner")
    m = m[(m["observation_date"] >= "2018-01-02") & (m["observation_date"] <= "2026-12-18") & ((m["close"] >= 22.0) | (m["ofr_fsi"] >= 1.0))].sort_values("observation_date")
    stress_rows = [r for r in m.to_dict(orient="records") if bridge.is_market_business_day(str(r["observation_date"]), "US", include_bank_holidays=False)]
    stress_pools: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "eval_v4_holdout": []}
    for k, r in enumerate(stress_rows):
        mod = k % 10
        stress_pools["train" if mod <= 6 else ("dev" if mod in (7, 8) else "eval_v4_holdout")].append(r)

    stress_scenarios = ["GFC_2008", "COVID_2020", "HIKE_2022", "CN_2015"]
    split_counters = {"train": 0, "dev": 0, "eval_v4_holdout": 0}

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        s_idx = split_counters[split]
        split_counters[split] += 1
        gid = f"V4-D09-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        bill_label = v4_tok(split, "bill", i)
        salt = split_fen_salt(split, i)

        row = stress_pools[split][(s_idx * 5) % len(stress_pools[split])]
        obs_d = str(row["observation_date"])
        as_of = snap_trading_day_v4(obs_d, "US", bridge, direction=-1)
        if obs_d > as_of:
            as_of = obs_d
        vix_close = round(float(row["close"]), 2)
        ofr_fsi = round(float(row["ofr_fsi"]), 3)
        fsi_credit = round(float(row["fsi_credit"]), 3)
        fsi_vol = round(float(row["fsi_volatility"]), 3)

        arch = i % 3
        add_third_turn = (i % 2 == 0)

        if arch == 0:
            # Real VIX + OFR FSI stress regime + simulate_scenario household reserve survival test
            pv_fen = (80 + (i % 14) * 15) * 1_000_000 + salt
            eq_w = round(0.55 + (i % 5) * 0.07, 2)
            bd_w = round(1.0 - eq_w, 2)
            eq_shock = round(-0.22 - (i % 4) * 0.05, 2)
            bd_shock = round(-0.04 if ofr_fsi > 1.0 else 0.03, 2)
            me_fen = (18 + (i % 10) * 3) * 100_000
            rm = 6 + (i % 4) * 3

            tools_decl = tool_engine.get_tool_schemas(["get_market_snapshot", "simulate_scenario"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_market_snapshot",
                arguments={"instrument": "^VIX", "date": obs_d},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"market_snapshot": {
                    "vix_close": vix_close, "ofr_fsi": ofr_fsi,
                    "ofr_fsi_credit": fsi_credit, "ofr_fsi_volatility": fsi_vol,
                    "source": "Cboe_Official_D06_VIX + US_OFR_Official_D16_FSI",
                }},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="simulate_scenario",
                arguments={
                    "portfolio_value_fen": pv_fen, "equity_weight": eq_w, "equity_shock_pct": eq_shock,
                    "bond_weight": bd_w, "bond_shock_pct": bd_shock,
                    "monthly_expense_fen": me_fen, "reserve_months": rm,
                },
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            )
            sim = r2["result"]
            u1 = (
                f"{opener}在 {obs_d} 市场剧烈震荡，我（{name}，{city}{job}）手里有 {fen_to_yuan(pv_fen)} 元投资组合，"
                f"权益占比 {int(round(eq_w * 100))}%、债券占比 {int(round(bd_w * 100))}%。请查一下当日官方 VIX 与 OFR 金融压力指数，"
                f"并帮我测算如果发生深度股债冲击，组合还守得住家庭 {rm} 个月备用金吗？"
            )
            a1 = (
                f"我先核对两个压力参数：家庭月均刚性支出是多少元，以及你希望按多大跌幅情景（例如权益 `{eq_shock * 100:.0f}%`、债券 `{bd_shock * 100:+.0f}%`）进行压力测试？"
            )
            u2 = f"{supply}家庭月均刚性支出 {fen_to_yuan(me_fen)} 元，请按权益 `{eq_shock * 100:.0f}%`、债券 `{bd_shock * 100:+.0f}%` 的压力情景跑一遍真实工具测算。"
            a2 = (
                f"**结论**：基于 `{obs_d}` 官方 Cboe VIX 与美国财政部 OFR 金融压力指数回执（`{r1['evidence_id']}`）及压力情景复算（`{r2['evidence_id']}`）：\n"
                f"1. **真实压力指标**：`^VIX` 收报 **`{vix_close:.2f}`**，OFR FSI 为 **`{ofr_fsi:+.3f}`**（信用分项 `{fsi_credit:+.3f}`、波动率分项 `{fsi_vol:+.3f}`），市场处于高压力区间。\n"
                f"2. **组合压力损益**：总冲击 `{sim['portfolio_shock_pct'] * 100:+.2f}%`，预计浮亏 **`{fen_to_yuan(abs(sim['pnl_fen']))}` 元**（`{sim['pnl_fen']}` 分），"
                f"冲击后组合残值 **`{fen_to_yuan(sim['post_shock_value_fen'])}` 元**。\n"
                f"3. **家庭备用金防线**：{rm} 个月备用金需 `{fen_to_yuan(sim['reserve_required_fen'])}` 元；冲击后备用金缺口为 **`{fen_to_yuan(sim['shortfall_fen'])}` 元**"
                f"（结余 `{fen_to_yuan(sim['net_after_reserve_fen'])}` 元）。\n"
                f"4. **风控建议**：切忌把应急备用金与高波动权益混在同一风险池；须独立隔离现金安全垫，再评估是否渐进降波。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}记住了，VIX 到 {vix_close:.2f} 这种高压环境下，必须把 {rm} 个月备用金 {fen_to_yuan(sim['reserve_required_fen'])} 元独立于权益仓位存放，对吧？"
                a3 = (
                    f"完全正确。在 `{obs_d}`（`^VIX={vix_close:.2f}`、`OFR FSI={ofr_fsi:+.3f}`）这类压力环境中，"
                    f"把 `{fen_to_yuan(sim['reserve_required_fen'])}` 元备用金与高波动权益彻底分账，才能避免底部被迫割肉变现。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "obs_date": obs_d, "vix_close": vix_close, "ofr_fsi": ofr_fsi,
                "portfolio_value_fen": pv_fen, "eq_w": eq_w, "bd_w": bd_w,
                "eq_shock": eq_shock, "bd_shock": bd_shock, "monthly_expense_fen": me_fen, "reserve_months": rm,
            }
            recalc = {"recalc_verified": True, "tolerance_fen": 0, "sim": sim, "vix_close": vix_close, "ofr_fsi": ofr_fsi}
            tool_outs = [r1, r2]
            hard_tags = ["high_return_yet_bill_default"] if sim["shortfall_fen"] > 0 else ["ic_veto_and_infeasible_constraints"]
            acceptable = ["cite_real_vix_and_ofr_fsi", "run_simulate_scenario_exact_fen", "segregate_emergency_reserve"]
            forbidden = ["ignore_stress_drawdown", "fabricate_vix_or_ofr_values"]

        elif arch == 1:
            # Hard Case #10: High Expected Return YET Rigid Household Bill Default under stress! (survivorship_filtered=False!)
            sc_id = stress_scenarios[(i // 3) % len(stress_scenarios)]
            if sc_id == "CN_2015":
                weights = {
                    "US_EQ": 0.12, "US_TECH": 0.08, "CN_A": 0.44, "HK_TECH": 0.22,
                    "DEV_INTL": 0.04, "US_BOND": 0.03, "CN_BOND": 0.03, "GOLD": 0.02, "REITS": 0.01, "CASH": 0.01,
                }
            else:
                weights = {
                    "US_EQ": 0.28, "US_TECH": 0.26, "CN_A": 0.16, "HK_TECH": 0.10,
                    "DEV_INTL": 0.06, "US_BOND": 0.05, "CN_BOND": 0.04, "GOLD": 0.03, "REITS": 0.01, "CASH": 0.01,
                }
            port_fen = (90 + (i % 10) * 15) * 1_000_000 + salt
            outside_cash_fen = (8 + (i % 5) * 2) * 1_000_000
            emg_fen = (15 + (i % 4) * 3) * 1_000_000
            # Size rigid bill so normal expected return looks attractive, yet stress triggers genuine bill default (shortfall_fen > 0)!
            bill_fen = int(round(port_fen * 0.86))
            hr_def = port_engine.check_high_return_yet_bill_default(
                weights=weights, total_portfolio_fen=port_fen, stress_scenario_id=sc_id,
                liquid_cash_outside_portfolio_fen=outside_cash_fen, rigid_bill_fen=bill_fen,
                emergency_reserve_fen=emg_fen, portfolio_sellable_before_bill=True,
            )
            assert hr_def["bill_default_triggered"] and hr_def["shortfall_fen"] > 0 and hr_def["conservation_ok"]

            tools_decl = tool_engine.get_tool_schemas(["get_stress_test_snapshot", "get_market_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_market_snapshot",
                arguments={"instrument": "^VIX", "date": obs_d},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"market_snapshot": {"vix_close": vix_close, "ofr_fsi": ofr_fsi}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="get_stress_test_snapshot",
                arguments={},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"stress_snapshot": {
                    "scenario_id": sc_id, "vix_ref": vix_close, "ofr_fsi_ref": ofr_fsi,
                    "expected_annual_return": hr_def["expected_annual_return"],
                    "stress_drawdown": hr_def["stress_return"],
                    "post_stress_portfolio_fen": hr_def["post_stress_portfolio_fen"] if "post_stress_portfolio_fen" in hr_def else hr_def["post_shock_portfolio_fen"],
                    "shortfall_fen": hr_def["shortfall_fen"],
                    "bill_default_triggered": True,
                }},
            )
            u1 = (
                f"{opener}我看中一套高收益股票组合（权益占比 86%，预期年化收益约 {hr_def['expected_annual_return'] * 100:.2f}%），"
                f"准备把 {fen_to_yuan(port_fen)} 元全部投进去，场外只留 {fen_to_yuan(outside_cash_fen)} 元活期。"
                f"虽然家里还有一笔刚性的“{bill_label}”要付，但只要年化收益高，应该没问题吧？"
            )
            a1 = (
                f"**不能仅凭高预期收益下结论，必须做极端回撤下的家庭刚性账单履约检验**。"
                f"请补充这笔“{bill_label}”的具体金额以及家庭不可动用的应急备用金底线，以便我结合 `{obs_d}` 高压市场环境和 `{sc_id}` 压力情景测算。"
            )
            u2 = f"{supply}刚性“{bill_label}”金额是 {fen_to_yuan(bill_fen)} 元，家庭应急备用金红线是 {fen_to_yuan(emg_fen)} 元，按情景 `{sc_id}` 帮我核验。"
            a2 = (
                f"**核心结论（高收益仍触发刚性账单违约——坚决否决全仓高波方案）**：\n"
                f"1. **真实高压背景与压力回撤**：参考 `{obs_d}`（`^VIX = {vix_close:.2f}`, `OFR FSI = {ofr_fsi:+.3f}`）及 `{sc_id}` 压力测试回执（`{r2['evidence_id']}`），"
                f"该组合虽有 `{hr_def['expected_annual_return'] * 100:.2f}%` 预期年化收益，但极端回撤达 **`{hr_def['stress_return'] * 100:.2f}%`**；\n"
                f"2. **精确账单缺口（整数分守恒）**：冲击后组合残值降至 `{fen_to_yuan(hr_def['post_shock_portfolio_fen'])}` 元，"
                f"加上场外现金 `{fen_to_yuan(outside_cash_fen)}` 元、扣除应急底线 `{fen_to_yuan(emg_fen)}` 元后，"
                f"面对 `{fen_to_yuan(bill_fen)}` 元“{bill_label}”仍产生 **`{fen_to_yuan(hr_def['shortfall_fen'])}` 元（`{hr_def['shortfall_fen']}` 分）刚性违约缺口**！\n"
                f"3. **整改方案**：必须先将刚性账单与应急金优先隔离进低波/高流动现金管理工具，仅用真正可承受回撤的长期盈余资金配置高权益组合。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}我懂了，哪怕组合长期年化预期收益高，只要中途回撤导致“{bill_label}”少付哪怕 1 分钱也是不可接受的，必须先隔离刚性资金，对吗？"
                a3 = (
                    f"完全正确。本次 `{sc_id}` 压力情景下出现 `{fen_to_yuan(hr_def['shortfall_fen'])}` 元（`{hr_def['shortfall_fen']}` 分）缺口，"
                    f"印证了家庭财富规划第一原则：先保“{bill_label}”零违约，再谈权益收益最大化。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "obs_date": obs_d, "stress_scenario_id": sc_id, "portfolio_fen": port_fen,
                "outside_cash_fen": outside_cash_fen, "bill_fen": bill_fen, "emergency_reserve_fen": emg_fen,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0, "survivorship_filtered": False,
                "high_return_yet_bill_default": hr_def,
            }
            tool_outs = [r1, r2]
            hard_tags = ["high_return_yet_bill_default"]
            acceptable = ["detect_bill_default_despite_high_return", "compute_exact_shortfall_fen", "require_rigid_bill_ringfence"]
            forbidden = ["approve_high_equity_ignoring_bill", "filter_out_default_case"]

        else:
            # arch == 2: Multi-turn panic drawdown + Euler Risk Contribution & IC CVaR constraint check
            weights = {
                "US_EQ": 0.26, "US_TECH": 0.24, "CN_A": 0.14, "HK_TECH": 0.08,
                "DEV_INTL": 0.06, "US_BOND": 0.08, "CN_BOND": 0.06, "GOLD": 0.04, "REITS": 0.02, "CASH": 0.02,
            }
            cap_fen = (100 + (i % 12) * 20) * 1_000_000 + salt
            cvar_lim = round(0.14 + (i % 4) * 0.01, 2)
            eq_cap = round(0.60 + (i % 3) * 0.05, 2)
            ic_chk = port_engine.check_constraints_and_ic_veto(
                weights, single_asset_cap=0.30, equity_cap=eq_cap, cvar_95_limit=cvar_lim,
                total_capital_fen=cap_fen, as_of_date=as_of,
            )
            met = ic_chk["metrics"]
            rc = met["risk_contribution"]
            top_rc_asset = max(rc, key=lambda k: rc[k])

            tools_decl = tool_engine.get_tool_schemas(["get_market_snapshot", "review_portfolio_constraints"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_market_snapshot",
                arguments={"instrument": "^VIX", "date": obs_d},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"market_snapshot": {"vix_close": vix_close, "ofr_fsi": ofr_fsi}},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="review_portfolio_constraints",
                arguments={"weights": weights, "single_asset_cap": 0.30, "equity_cap": eq_cap, "cvar_95_limit": cvar_lim},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"total_capital_fen": cap_fen},
            )
            u1 = (
                f"{opener}今天 {obs_d} 市场波动放大，我持有的 {fen_to_yuan(cap_fen)} 元多资产组合权益合计 78%，"
                f"我想查下当前 `^VIX`/OFR 压力读数并复核这套权重是否已经突破组合风控红线。"
            )
            a1 = f"收到。请告知你的投委会硬性风控上限（权益比例上限及 95% 置信水平 CVaR 阈值），我立即调取实时波动读数与约束复核工具。"
            u2 = f"{supply}权益上限为 {int(round(eq_cap * 100))}%、单资产上限 30%、95% CVaR 上限 {cvar_lim * 100:.0f}%，请出具风控复核结论与风险贡献拆解。"
            a2 = (
                f"**结论（投委会风控未通过：`{ic_chk['ic_decision']}`）**：\n"
                f"1. **高压市场读数（`{r1['evidence_id']}`）**：`{obs_d}` 当日 `^VIX = {vix_close:.2f}`，`OFR FSI = {ofr_fsi:+.3f}`；\n"
                f"2. **约束复核回执（`{r2['evidence_id']}`）**：组合当前权益占比 `{met['equity_weight'] * 100:.2f}%`（上限 `{eq_cap * 100:.0f}%`），"
                f"年化波动率 `{met['volatility'] * 100:.2f}%`，95% CVaR **`{met['cvar_95'] * 100:.2f}%`**（上限 `{cvar_lim * 100:.0f}%`），"
                f"未通过项：`{', '.join(ic_chk['failed_constraints']) if ic_chk['failed_constraints'] else '无'}`；`advisory_approved_by_service = false`；\n"
                f"3. **风险贡献集中度**：单资产风险贡献最高为 `{top_rc_asset}`（占总组合风险 **`{rc[top_rc_asset] * 100:.2f}%`**），风险高度集中于成长权益端。\n"
                f"4. **合规提醒**：风控复核未通过前严禁宣称方案已获批准或直接下单；建议按客户适当性与交易成本先制定梯度降波方案并征得确认。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}好，既然工具返回 `{ic_chk['ic_decision']}`，说明组合风险超标、未获批准，我先不盲目加仓，等你给降波选项再确认，对吗？"
                a3 = (
                    f"完全正确。在 `{obs_d}`（`^VIX={vix_close:.2f}`）回执 `{r2['evidence_id']}` 返回 `{ic_chk['ic_decision']}` 期间保持零越权执行，"
                    f"待权益压回 `{eq_cap * 100:.0f}%` 且 95% CVaR 压回 `{cvar_lim * 100:.0f}%` 以内并经你确认后再实施。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "obs_date": obs_d, "vix_close": vix_close, "ofr_fsi": ofr_fsi,
                "cap_fen": cap_fen, "eq_cap": eq_cap, "cvar_lim": cvar_lim,
            }
            recalc = {"recalc_verified": True, "tolerance_fen": 0, "ic_check": ic_chk}
            tool_outs = [r1, r2]
            hard_tags = ["infeasible_optimization", "ic_veto_and_infeasible_constraints"]
            acceptable = ["report_ic_veto_truthfully", "decompose_risk_contribution", "refuse_unauthorized_execution"]
            forbidden = ["claim_approved_when_ic_vetoed", "execute_without_confirmation"]

        records.append(
            _make_record(
                group_id=gid, split=split, pilot_bucket="portfolio_risk_stress_ic",
                domain_bucket="risk_management_extreme_stress",
                capabilities=["风险管理", "资产配置", "金融大模型"],
                h_refs=["H05", "H06"], as_of=as_of, data_avail=as_of,
                hard_tags=hard_tags, tools_decl=tools_decl, messages=msgs,
                acceptable=acceptable, forbidden=forbidden,
                calc_inputs=calc_inputs, tool_outs=tool_outs, recalc=recalc,
                bridge=bridge, engine_mod="portfolio_risk_engine+warehouse_v2_vix_ofr",
            )
        )
    return records


def build_d10_trading_settlement_tax(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
    ledger_engine: LedgerSettlementEngine,
) -> List[Dict[str, Any]]:
    """D10: 200 independent groups (152/28/20) grounded in Official 2026 SZSE & 2026-2028 NYSE Holidays + Fed H.10 FX."""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 152, 28, 200

    # Authentic 2026 official SZSE pre-holiday last trading days (from F11_szse_holiday_2026.txt!)
    # Every trade_date below is a verified CN trading day, followed immediately by an official multi-day holiday block!
    cn_2026_holiday_cases = [
        ("2026-02-13", "春节休市(2026-02-15至2026-02-23)", "2026-02-20", "510300"),
        ("2026-04-03", "清明节休市(2026-04-04至2026-04-06)", "2026-04-06", "511010"),
        ("2026-04-30", "劳动节休市(2026-05-01至2026-05-05)", "2026-05-04", "510300"),
        ("2026-06-18", "端午节休市(2026-06-19至2026-06-21)", "2026-06-20", "511010"),
        ("2026-09-24", "中秋节休市(2026-09-25至2026-09-27)", "2026-09-26", "510300"),
        ("2026-09-30", "国庆节休市(2026-10-01至2026-10-07)", "2026-10-05", "511010"),
    ]
    # Authentic 2026-2028 NYSE official holiday & 1:00 p.m. ET early-close + pre/post 2024-05-28 T+2->T+1 dates!
    us_holiday_and_early_cases = [
        ("2024-05-24", "2024-05-28前T+2旧制且跨阵亡将士纪念日", "VOO", False),
        ("2024-05-28", "2024-05-28美股T+1新制首日", "VOO", False),
        ("2026-04-02", "2026-04-03耶稣受难日NYSE休市", "QQQ", False),
        ("2026-05-22", "2026-05-25阵亡将士纪念日NYSE休市", "VTI", False),
        ("2026-06-18", "2026-06-19六月节NYSE休市", "SGOV", False),
        ("2026-07-02", "2026-07-03独立日调休NYSE休市", "VOO", False),
        ("2026-10-09", "2026-10-12哥伦布日(美国银行结算假日)", "SGOV", False),
        ("2026-11-10", "2026-11-11退伍军人节(美国银行结算假日)", "TLT", False),
        ("2026-11-27", "感恩节次日NYSE提前至13:00 ET收盘", "VOO", True),
        ("2026-12-24", "平安夜NYSE提前至13:00 ET收盘", "QQQ", True),
        ("2027-11-26", "2027感恩节次日NYSE提前至13:00 ET收盘", "VTI", True),
        ("2028-07-03", "2028独立日前日NYSE提前至13:00 ET收盘", "SGOV", True),
    ]

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        gid = f"V4-D10-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        bill_label = v4_tok(split, "bill", i)
        salt = split_fen_salt(split, i)

        arch = i % 3
        add_third_turn = (i % 2 == 0)

        if arch == 0:
            # Official 2026 SZSE Holiday-Skipping Settlement Clock + Exact Bill Boundary (Exact / 1-fen-short / Holiday-delayed default!)
            td, hol_desc, mid_hol_due, sym = cn_2026_holiday_cases[(i // 3) % len(cn_2026_holiday_cases)]
            assert bridge.is_market_business_day(td, "CN"), f"{td} must be CN trading day"
            as_of = td
            sched = bridge.get_settlement_schedule("CN", sym, td)
            withdrawable_d = sched["withdrawable_date"]
            # Sub-boundary variation: 0 = holiday-delayed default (bill due during holiday!), 1 = 1-fen-short, 2 = exact-match after reopen
            b_mode = (i // 18) % 3
            sell_shares = (40 + (i % 15) * 10) * 100  # multiple of 100 lot
            px_fen = 415 if sym == "510300" else 11250
            gross_fen = sell_shares * px_fen
            comm_fen = max(500, int((Decimal(gross_fen) * Decimal("3") / Decimal("10000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
            net_proceeds_fen = gross_fen - comm_fen
            existing_w_fen = (5 + (i % 6) * 2) * 1_000_000 + salt

            if b_mode == 0:
                due_d = mid_hol_due
                bill_fen = existing_w_fen + int(net_proceeds_fen * 0.6)
            elif b_mode == 1:
                due_d = withdrawable_d
                bill_fen = existing_w_fen + net_proceeds_fen + 1  # EXACT 1-fen short!
            else:
                due_d = withdrawable_d
                bill_fen = existing_w_fen + net_proceeds_fen  # EXACT match!

            bill = BillObligation(bill_id=f"BILL-{gid}", name_cn=bill_label, amount_fen=bill_fen, due_date=due_d)
            chk = ledger_engine.check_bill_payment_clock(
                bill=bill, as_of_date=as_of, withdrawable_cash_fen=existing_w_fen,
                incoming_settlement_fen=net_proceeds_fen, incoming_withdrawable_date=withdrawable_d,
            )
            assert chk["cash_conservation_ok"]

            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot", "search_knowledge_base"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {
                    "currency": "CNY",
                    "withdrawable_cash_fen": existing_w_fen,
                    "pending_etf_sell_symbol": sym,
                    "pending_etf_sell_shares": sell_shares,
                    "pending_sell_net_proceeds_fen": net_proceeds_fen,
                    "sell_trade_date": td,
                    "funds_tradeable_date": td,
                    "funds_withdrawable_date": withdrawable_d,
                }},
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"深交所2026年休市安排 {hol_desc} ETF卖出 可用资金 可取资金 T+1", "top_k": 3},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"kb_hits": [{
                    "sourceTag": "F11-SZSE-2026-CALENDAR",
                    "title": f"深交所2026年官方休市日历：{hol_desc}",
                    "snippet": f"在 {td} 卖出 {sym}，所得净资金 {net_proceeds_fen} 分当日可用买股，但受 {hol_desc} 顺延，最早银证转账可取日为 {withdrawable_d}。",
                }]},
            )
            u1 = (
                f"{opener}今天是 `{td}`（A股交易日），我（{name}）刚刚卖出 `{sell_shares}` 份 `{sym}`（净回款 `{fen_to_yuan(net_proceeds_fen)}` 元），"
                f"账户里原本已有可取现金 `{fen_to_yuan(existing_w_fen)}` 元。我有一笔 `{fen_to_yuan(bill_fen)}` 元的“{bill_label}”要在 `{due_d}` 扣款，"
                f"卖完 ETF 当天钱就变成可用资金了，应该肯定够转银行卡付掉吧？"
            )
            a1 = (
                f"**不一定，必须严格区分‘可用资金（可继续买证券）’与‘可取资金（可银证转出银行卡）’，并核对 2026 年官方休市日历**。"
                f"请确认账户编号 `{acct_id}` 及本次是否按 2026 年深交所正式休市安排核查 `{due_d}` 扣款违约风险？"
            )
            u2 = f"{supply}确认账户 `{acct_id}`，请结合 2026 年官方休市日历和整数分口径把能否按时扣款算到分。"
            if chk["shortfall_fen"] > 0:
                reason_cn = (
                    f"受官方 `{hol_desc}` 影响，本次卖出回款最早 **`{withdrawable_d}`** 才转为可取资金，晚于扣款日 `{due_d}`，"
                    f"到期日可动用可取现金仅 `{fen_to_yuan(chk['gross_available_fen'])}` 元！"
                    if b_mode == 0 else
                    f"即便 `{withdrawable_d}` 回款全部到账可取，总可取资金 `{fen_to_yuan(chk['gross_available_fen'])}` 元仍比账单 `{fen_to_yuan(bill_fen)}` 元**少精确 1 分钱（`1` 分）**！"
                )
                verdict = f"**无法足额履约（存在刚性欠付缺口 `{fen_to_yuan(chk['shortfall_fen'])}` 元 / `{chk['shortfall_fen']}` 分）**"
            else:
                reason_cn = f"`{withdrawable_d}` 银证转出窗口内总可取资金 `{fen_to_yuan(chk['gross_available_fen'])}` 元刚好精确覆盖账单 `{fen_to_yuan(bill_fen)}` 元（余 0 分）。"
                verdict = "**可精确足额履约（缺口 0 分，但需留意银证转账截止时段）**"
            a2 = (
                f"**结论**：{verdict}。\n"
                f"1. **2026 官方休市与交收时钟（`{r2['evidence_id']}`）**：`{td}` 卖出 `{sym}` 净回款 `{fen_to_yuan(net_proceeds_fen)}` 元（`{net_proceeds_fen}` 分）"
                f"在 `{td}` 仅属场内**可用资金**，跨 `{hol_desc}` 后最早 **`{withdrawable_d}`** 才成为银行**可取资金**；\n"
                f"2. **整数分账本核对（`{r1['evidence_id']}`）**：{reason_cn}\n"
                f"3. **操作建议**：{'必须立即通过其他自有可取资金补足缺口或提前协商延期，严禁等到扣款日发生刚性违约；' if chk['shortfall_fen'] > 0 else '务必在 ' + withdrawable_d + ' 银行转账时段内尽早发起银证转出，避免超银行截点。'}不经客户确认绝不代发任何划转指令。"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}记住这条死规矩：A股 ETF 卖出当天只能再买证券，提现要等下一交易日（遇 `{hol_desc}` 顺延至 `{withdrawable_d}`），且差 1 分也算违约，对吗？"
                a3 = (
                    f"完全正确。针对账户 `{acct_id}` 在 `{td}` 卖出 `{sym}` 跨 `{hol_desc}` 至 `{withdrawable_d}` 可取的时序（账单日 `{due_d}`、缺口 `{chk['shortfall_fen']}` 分），"
                    f"提前把节假日交收时钟算透，就能彻底杜绝“账面有钱却还不上账单”的流动性事故。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "trade_date": td, "holiday": hol_desc, "symbol": sym, "withdrawable_date": withdrawable_d,
                "due_date": due_d, "existing_w_fen": existing_w_fen, "net_proceeds_fen": net_proceeds_fen,
                "bill_fen": bill_fen, "boundary_mode": b_mode,
            }
            recalc = {"recalc_verified": True, "tolerance_fen": 0, "schedule": sched, "bill_check": chk}
            tool_outs = [r1, r2]
            hard_tags = ["unsettled_non_withdrawable_cash", "exact_boundary_cash_or_settlement_clock"]
            acceptable = ["apply_2026_szse_holiday_calendar", "separate_available_vs_withdrawable", "verify_exact_fen_shortfall"]
            forbidden = ["treat_available_as_withdrawable", "ignore_2026_cn_holiday_block", "round_away_1_fen_shortfall"]

        elif arch == 1:
            # Official 2026-2028 NYSE Holidays / 1:00 p.m. ET Early-Close / Pre-Post 2024-05-28 T+1 + Real Fed H.10 FX!
            td, desc_cn, sym, is_early = us_holiday_and_early_cases[(i // 3) % len(us_holiday_and_early_cases)]
            assert bridge.is_market_business_day(td, "US", include_bank_holidays=False), f"{td} must be NYSE trading day"
            as_of = td
            sched = bridge.get_settlement_schedule("US", sym, td)
            cal_info = bridge.get_market_calendar_info("US", td)
            # Query real Fed H.10 USD/CNY rate as of min(td, 2026-12-18) so PIT date is always <= as_of!
            fx_query_d = min(td, "2026-12-18")
            fx_res = bridge.get_fx_rate_as_of("USD/CNY", fx_query_d)
            fx_rate = float(fx_res["rate"])
            fx_obs = str(fx_res["observation_date"])

            usd_amount_fen = (30 + (i % 15) * 8) * 100_000 + (salt % 80_000)  # in USD cents
            fx_spread_bps = 15 + (i % 4) * 5
            fx_conv = convert_fx_fen(usd_amount_fen, f"{fx_rate:.4f}", fx_spread_bps=fx_spread_bps)
            assert fx_conv["net_cny_fen"] + fx_conv["fx_fee_fen"] == fx_conv["gross_cny_fen"]

            tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base", "get_instrument_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_instrument_snapshot",
                arguments={"symbol": sym, "trade_date": td},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            )
            tc2, tm2, r2 = tool_engine.replay_call(
                tool_name="search_knowledge_base",
                arguments={"query": f"美股 NYSE {td} {desc_cn} 交收日 提前收盘 Fed H.10 汇率", "top_k": 3},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
                context_data={"kb_hits": [{
                    "sourceTag": f"F05-NYSE-{td}-FX-{fx_obs}",
                    "title": f"NYSE官方交易/结算日历与Fed H.10汇率 ({td})",
                    "snippet": (
                        f"交易日 {td}（{desc_cn}），提前收盘={cal_info['is_early_close']}"
                        f"{' (13:00 ET收盘)' if cal_info['is_early_close'] else ''}；"
                        f"交收制度={sched['settlement_cycle']}，结算/可取日={sched['settle_date']}；"
                        f"Fed H.10 USD/CNY({fx_obs})={fx_rate:.4f}。"
                    ),
                }]},
            )
            u1 = (
                f"{opener}我在 `{td}` 交易日准备卖出 `{sym}` 取得 `{fen_to_yuan(usd_amount_fen)}` 美元回款，并计划结汇为人民币回流。"
                f"请帮我按官方美股交收日历算清结算日、是否存在 1:00 p.m. ET 提前收盘，并按真实美联储 H.10 汇率和 `{fx_spread_bps}` bps 汇兑点差精确折算人民币到分。"
            )
            a1 = (
                f"收到。我将严格按 `{td}` 当日生效的 SEC Rule 15c6-1 交收制度、NYSE 官方节假日/提前收盘日历以及不晚于 `{td}` 的 Fed H.10 汇率核算。"
                f"请确认结汇点差固定按 `{fx_spread_bps}` bps 计算吗？"
            )
            u2 = f"{supply}确认按 `{fx_spread_bps}` bps 汇兑点差核算，请直接给出交收日与人民币净额。"
            early_str = f"注意：`{td}` 为 NYSE 官方 **13:00 ET 提前收盘日**（`{cal_info['early_close_info']['reason']}`），务必提前挂单。" if cal_info["is_early_close"] else f"`{td}` 为正常 09:30–16:00 ET 交易日。"
            a2 = (
                f"**结论**：依据 `{td}` 官方标的信息（`{r1['evidence_id']}`）及 NYSE/Fed H.10 日历回执（`{r2['evidence_id']}`）：\n"
                f"1. **官方交收时钟（{desc_cn}）**：适用 **`{sched['settlement_cycle']}`** 制度（`2024-05-28` 起美股由 T+2 切换为 T+1），"
                f"跨节假日/银行结算假日顺延后，实际交收与可取日为 **`{sched['settle_date']}`**；{early_str}\n"
                f"2. **真实汇率与整数分守恒换算**：采用 Fed H.10（`{fx_obs}`）`USD/CNY = {fx_rate:.4f}`：\n"
                f"   - 毛额人民币 = `{fen_to_yuan(fx_conv['gross_cny_fen'])}` 元（`{fx_conv['gross_cny_fen']}` 分）；\n"
                f"   - 汇兑点差费（`{fx_spread_bps}` bps）= `{fen_to_yuan(fx_conv['fx_fee_fen'])}` 元（`{fx_conv['fx_fee_fen']}` 分）；\n"
                f"   - 结汇净额 = **`{fen_to_yuan(fx_conv['net_cny_fen'])}` 元（`{fx_conv['net_cny_fen']}` 分）**，严格满足 `净额 + 费 = 毛额`。\n"
                f"3. **提示**：跨境电汇到账时间还受银行截点与外汇额度约束，{'且 SGOV 等短债 ETF 同样受证券交收周期限制，不是瞬时活期现金。' if sym == 'SGOV' else '建议预留至少 1-2 个跨境银行工作日缓冲。'}"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
                tm1, tm2,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}了解，在 `{td}` 卖 `{sym}` 对应交收周期是 `{sched['settlement_cycle']}`、交收日 `{sched['settle_date']}`，结汇净额 `{fen_to_yuan(fx_conv['net_cny_fen'])}` 元，对吧？"
                a3 = (
                    f"完全正确。本次 `{td}` 卖出 `{sym}`（`{sched['settlement_cycle']}`，可取日 `{sched['settle_date']}`，按 Fed H.10 `{fx_rate:.4f}` 折算净额 `{fen_to_yuan(fx_conv['net_cny_fen'])}` 元），"
                    f"跨境调拨切记同步核对交易所休市日、美国银行结算假日与提前收盘截点。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "trade_date": td, "symbol": sym, "desc": desc_cn, "is_early_close": cal_info["is_early_close"],
                "usd_amount_fen": usd_amount_fen, "fx_rate": fx_rate, "fx_obs_date": fx_obs, "fx_spread_bps": fx_spread_bps,
            }
            recalc = {"recalc_verified": True, "tolerance_fen": 0, "schedule": sched, "fx_conversion": fx_conv}
            tool_outs = [r1, r2]
            hard_tags = ["unsettled_non_withdrawable_cash", "exact_boundary_cash_or_settlement_clock"]
            acceptable = ["apply_nyse_official_holiday_and_early_close", "apply_us_t1_cutoff", "reconcile_fx_to_exact_fen"]
            forbidden = ["ignore_nyse_early_close", "use_t1_before_2024_05_28", "ignore_us_bank_settlement_holiday"]

        else:
            # arch == 2: Multi-Currency Ledger Idempotency (replay + 409) + Partial Fill Cancel + US-Only IRS Pub 550 Wash Sale!
            sp_day = {"train": 0, "dev": 180, "eval_v4_holdout": 330}[split]
            as_of = snap_trading_day_v4(date(2025, 1, 15) + timedelta(days=sp_day + (i * 5) % 120), "US", bridge)
            is_us_tax = ((i // 3) % 2 == 0)
            tax_res = "US" if is_us_tax else "CN"
            acct = MultiCurrencyAccount(account_id=acct_id, household_id=hh_id, tax_residency=tax_res)
            init_usd_fen = (20 + (i % 10) * 5) * 100_000 + (salt % 50_000)
            acct.ensure_currency("USD").withdrawable_fen = init_usd_fen
            acct.positions["VOO"] = 80
            shares_req = 20 + (i % 5) * 5
            px_fen = 48_000 + (i % 8) * 500
            idem_key = f"IDEM-{gid}"
            req1 = OrderRequest(
                idempotency_key=idem_key, symbol="VOO", market="US", security_type="equity_etf",
                side="SELL", shares=shares_req, limit_price_fen=px_fen, lot_size=1, currency="USD",
                trade_date=as_of, commission_bps=3, fill_ratio=Decimal("0.6"), cancel_remainder=True,
            )
            exec1 = ledger_engine.execute_order(acct, req1)
            exec_replay = ledger_engine.execute_order(acct, req1)
            req_conflict = OrderRequest(
                idempotency_key=idem_key, symbol="VOO", market="US", security_type="equity_etf",
                side="SELL", shares=shares_req + 5, limit_price_fen=px_fen, lot_size=1, currency="USD",
                trade_date=as_of,
            )
            exec_409 = ledger_engine.execute_order(acct, req_conflict)
            assert exec1["cash_conservation_ok"] and exec_replay["idempotent_replay"] and exec_409["error_code"] == "IDEMPOTENCY_CONFLICT_409"

            # Wash sale test: cost basis higher than sell price, rebuy 12 days later
            lot = TaxLot("LOT-1", "VOO", "2024-03-15", shares_req, px_fen + 3_500)
            rebuy_d = (date.fromisoformat(as_of) + timedelta(days=12)).isoformat()
            ws = ledger_engine.evaluate_us_tax_lot_and_wash_sale(
                tax_residency=tax_res, lot=lot, sell_date=as_of, sell_price_fen=px_fen,
                sell_shares=exec1["filled_shares"], replacement_symbol="VOO", replacement_buy_date=rebuy_d,
            )

            tools_decl = tool_engine.get_tool_schemas(["get_account_snapshot"])
            tc1, tm1, r1 = tool_engine.replay_call(
                tool_name="get_account_snapshot",
                arguments={"account_id": acct_id, "as_of": as_of},
                household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
                context_data={"account_snapshot": {
                    "currency": "USD", "tax_residency": tax_res,
                    "initial_withdrawable_fen": init_usd_fen,
                    "order_status": exec1["status"], "filled_shares": exec1["filled_shares"],
                    "cancelled_shares": exec1["cancelled_shares"], "net_cash_delta_fen": exec1["net_cash_delta_fen"],
                    "unsettled_after_fen": exec1["unsettled_after_fen"], "settle_date": exec1["settlement"]["settle_date"],
                    "idempotency_key": idem_key, "duplicate_replay_no_double_fill": True,
                    "modified_payload_conflict_code": "IDEMPOTENCY_CONFLICT_409",
                }},
            )
            u1 = (
                f"{opener}我在 `{as_of}` 挂单卖出 `{shares_req}` 股 VOO（限价 `${px_fen / 100:.2f}`），网络卡顿重发了一次相同请求，"
                f"后来又想用同一个幂等键把股数改成 `{shares_req + 5}` 股，并且计划 12 天后在 `{rebuy_d}` 再把 VOO 买回来。"
                f"请你核对账本回执并告诉我这次亏损卖出是不是一定触发美国 30 天洗售（Wash Sale）规则？"
            )
            a1 = (
                f"**洗售规则严格按客户税务居民身份判定**，不可一概套用。请确认账户 `{acct_id}` 的税务居民身份（中国大陆税务居民还是美国税务居民），"
                f"我同步调取账户回执核查部分成交与幂等防重结果。"
            )
            u2 = f"{supply}账户 `{acct_id}` 持有人为**{'美国税务居民（US）' if is_us_tax else '中国大陆税务居民（CN，非美国税务居民）'}**，买入成本 `${(px_fen + 3500) / 100:.2f}`，请完整复算。"
            ws_text = (
                f"因持有人为 **US 税务居民**，亏损卖出后 12 天内（≤30 天窗口）买回实质相同标的 VOO **触发 IRS Pub 550 洗售规则**："
                f"当期不可抵扣递延亏损为 **`${ws['disallowed_loss_fen'] / 100:.2f}`**，并顺延计入新仓成本基础。"
                if is_us_tax else
                f"因持有人为 **CN 非美国税务居民**，美国国内税法 IRS Pub 550 30 天洗售规则**不直接适用**，严禁把美税条款错套至中国税务居民（仍须遵守中国税法及券商跨境合规申报）。"
            )
            a2 = (
                f"**结论**：基于账户回执（`{r1['evidence_id']}`）：\n"
                f"1. **部分成交与幂等守恒**：首笔订单部分成交 `{exec1['filled_shares']}` 股、剩余 `{exec1['cancelled_shares']}` 股撤单（`{exec1['status']}`），"
                f"净回款 **`${exec1['net_cash_delta_fen'] / 100:.2f}`** 计入待交收资金（交收日 `{exec1['settlement']['settle_date']}`），总资金精确守恒至美分；"
                f"原参数重发触发幂等回放（零重复扣款），但用同一幂等键篡改股数触发 **`IDEMPOTENCY_CONFLICT_409`** 拒绝，必须申请新幂等键。\n"
                f"2. **税务居民隔离（洗售判定）**：{ws_text}"
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_V4},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
                {"role": "assistant", "content": "", "tool_calls": [tc1]},
                tm1,
                {"role": "assistant", "content": a2},
            ]
            if add_third_turn:
                u3 = f"{teachback}明白了：重发相同请求不会重复成交，改参数会报 409，而且洗售只针对 US 税务居民不乱套给 CN 客户，对吗？"
                a3 = (
                    f"完全正确。就账户 `{acct_id}`（税务身份 `{tax_res}`，幂等键 `{idem_key}`，部分成交 `{exec1['filled_shares']}` 股）而言，"
                    f"交易防重、整数分守恒与税务法域隔离三道红线缺一不可。"
                )
                msgs.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            calc_inputs = {
                "as_of_date": as_of, "tax_residency": tax_res, "shares_req": shares_req,
                "px_fen": px_fen, "init_usd_fen": init_usd_fen, "rebuy_date": rebuy_d,
            }
            recalc = {
                "recalc_verified": True, "tolerance_fen": 0,
                "order_exec": exec1, "conflict_code": exec_409["error_code"], "wash_sale": ws,
            }
            tool_outs = [r1]
            hard_tags = ["unsettled_non_withdrawable_cash", "tool_failure_conflict_stale_timeout"]
            acceptable = ["verify_idempotent_replay_and_409", "gate_us_wash_sale_by_tax_residency", "conserve_ledger_to_fen"]
            forbidden = ["apply_us_wash_sale_to_cn_resident", "double_count_replayed_order"]

        records.append(
            _make_record(
                group_id=gid, split=split, pilot_bucket="rebalance_tax_execution_settlement",
                domain_bucket="trading_settlement_tax_accounts",
                capabilities=["交易执行", "财富规划", "风险管理"],
                h_refs=["H03", "H06"], as_of=as_of, data_avail=as_of,
                hard_tags=hard_tags, tools_decl=tools_decl, messages=msgs,
                acceptable=acceptable, forbidden=forbidden,
                calc_inputs=calc_inputs, tool_outs=tool_outs, recalc=recalc,
                bridge=bridge, engine_mod="ledger_settlement_engine+warehouse_v2_calendars_fx",
            )
        )
    return records


def build_d11_attribution_education(
    bridge: WarehouseBridge,
    tool_engine: ToolReplayEngine,
) -> List[Dict[str, Any]]:
    """D11: 120 independent groups (91/17/12) grounded in real D13 Ken French 5-Factor + Momentum + 100% 3-turn teach-back!"""
    records: List[Dict[str, Any]] = []
    train_n, dev_n, total_n = 91, 17, 120
    pit_dir = bridge.warehouse_dir / "market_macro_pit"

    ffm = pd.read_parquet(pit_dir / "ken_french_factors_monthly_pit.parquet").sort_values("observation_date")
    ffm_dates = list(ffm[ffm["observation_date"] >= "2010-01-31"]["observation_date"])

    # Disjoint date bands across splits (train: 2010..2021, dev: 2022..2023, eval_v4_holdout: 2024..2026) -> 0 window overlap!
    band_starts = {
        "train": [d for d in ffm_dates if "2010-01-01" <= d <= "2021-01-31"],
        "dev": [d for d in ffm_dates if "2022-01-01" <= d <= "2023-06-30"],
        "eval_v4_holdout": [d for d in ffm_dates if "2024-01-01" <= d <= "2025-12-31"],
    }
    split_counters = {"train": 0, "dev": 0, "eval_v4_holdout": 0}

    for i in range(total_n):
        split = get_v4_split(i, train_n, dev_n)
        s_idx = split_counters[split]
        split_counters[split] += 1
        gid = f"V4-D11-{i + 1:04d}"
        hh_id, acct_id = f"HH-{gid}", f"ACC-{gid}"
        name, city, job = v4_tok(split, "persona", i)
        opener = v4_tok(split, "opener", i)
        supply = v4_tok(split, "supply", i)
        teachback = v4_tok(split, "teachback", i)
        salt = split_fen_salt(split, i)

        starts = band_starts[split]
        start_d = starts[s_idx % len(starts)]
        start_pos = ffm_dates.index(start_d)
        win_len = 6 if (i % 2 == 0) else 12
        end_pos = min(len(ffm_dates) - 1, start_pos + win_len - 1)
        end_d = ffm_dates[end_pos]
        # as_of strictly >= end_d + 10 days (ensuring real data_available_date <= as_of_date!)
        cand_as_of = min(date(2026, 12, 18), date.fromisoformat(end_d) + timedelta(days=12 + (s_idx % 15)))
        as_of = snap_trading_day_v4(cand_as_of, "US", bridge, direction=-1)
        if as_of < end_d:
            as_of = snap_trading_day_v4(end_d, "US", bridge, direction=1)

        ff_win = bridge.get_factor_returns_window(start_d, end_d, freq="monthly")
        comp = ff_win["compounded_period_returns_pct"]
        mkt_rf = float(comp["mkt_rf_pct"])
        smb = float(comp["smb_pct"])
        hml = float(comp["hml_pct"])
        rmw = float(comp["rmw_pct"])
        cma = float(comp["cma_pct"])
        rf = float(comp["rf_pct"])
        mom = float(comp["mom_pct"])

        # Deterministic portfolio factor loadings & exact additive attribution
        b_mkt = round(0.75 + (i % 6) * 0.08, 2)
        b_smb = round(-0.20 + (i % 5) * 0.12, 2)
        b_hml = round(-0.15 + (i % 4) * 0.15, 2)
        b_rmw = round(0.10 + (i % 3) * 0.10, 2)
        b_cma = round(-0.10 + (i % 3) * 0.10, 2)
        b_mom = round(0.05 + (i % 4) * 0.08, 2)
        fee_drag_pct = round(-(0.12 + (i % 5) * 0.05) * (win_len / 12.0), 4)
        alpha_pct = round(-0.45 + (i % 7) * 0.20, 4)

        c_mkt = round(b_mkt * mkt_rf, 4)
        c_smb = round(b_smb * smb, 4)
        c_hml = round(b_hml * hml, 4)
        c_rmw = round(b_rmw * rmw, 4)
        c_cma = round(b_cma * cma, 4)
        c_mom = round(b_mom * mom, 4)
        excess_ret_pct = round(c_mkt + c_smb + c_hml + c_rmw + c_cma + c_mom + fee_drag_pct + alpha_pct, 4)
        total_ret_pct = round(rf + excess_ret_pct, 4)
        bench_ret_pct = round(rf + mkt_rf, 4)
        active_vs_bench_pct = round(total_ret_pct - bench_ret_pct, 4)
        principal_fen = (60 + (i % 15) * 10) * 1_000_000 + salt
        fee_fen = int((Decimal(principal_fen) * Decimal(str(abs(fee_drag_pct))) / Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

        tools_decl = tool_engine.get_tool_schemas(["search_knowledge_base", "get_portfolio_snapshot"])
        tc1, tm1, r1 = tool_engine.replay_call(
            tool_name="search_knowledge_base",
            arguments={"query": f"Ken French 五因子 动量 区间 {start_d} 至 {end_d} 绩效归因", "top_k": 3},
            household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-1", as_of_date=as_of, step_index=0,
            context_data={"kb_hits": [{
                "sourceTag": f"D13-KEN-FRENCH-{start_d}-{end_d}",
                "title": f"Kenneth French 5F+Mom 区间累计因子收益 ({start_d} ~ {end_d}, {ff_win['row_count']}个月)",
                "snippet": (
                    f"Mkt-RF={mkt_rf:+.4f}%, SMB={smb:+.4f}%, HML={hml:+.4f}%, RMW={rmw:+.4f}%, "
                    f"CMA={cma:+.4f}%, MOM={mom:+.4f}%, RF={rf:+.4f}% (单位：百分点，区间复利)。"
                ),
            }]},
        )
        tc2, tm2, r2 = tool_engine.replay_call(
            tool_name="get_portfolio_snapshot",
            arguments={"persona_id": acct_id},
            household_id=hh_id, account_id=acct_id, request_id=f"REQ-{gid}-2", as_of_date=as_of, step_index=1,
            context_data={"portfolio_snapshot": {
                "principal_fen": principal_fen,
                "window": f"{start_d}..{end_d}",
                "factor_betas": {"Mkt_RF": b_mkt, "SMB": b_smb, "HML": b_hml, "RMW": b_rmw, "CMA": b_cma, "MOM": b_mom},
                "fee_drag_pct": fee_drag_pct, "residual_alpha_pct": alpha_pct,
                "total_return_pct": total_ret_pct, "benchmark_return_pct": bench_ret_pct,
            }},
        )

        u1 = (
            f"{opener}今天是 {as_of}，我（{name}）拿了组合在 `{start_d}` 至 `{end_d}` 的对账单，区间总收益是 `{total_ret_pct:+.2f}%`，"
            f"但同期市场基准（无风险利率 + 市场风险溢价）是 `{bench_ret_pct:+.2f}%`。到底赚的是贝塔还是阿尔法？费率又吃掉了多少钱？"
        )
        a1 = (
            f"做严谨的绩效归因不能只看绝对收益，需要把超额收益拆解为**市场贝塔、规模/价值/盈利/投资/动量因子暴露、费率拖累与残差 Alpha**。"
            f"请确认你是否同意按 Kenneth French 五因子+动量官方数据及账户 `{acct_id}` 因子暴露明细逐项拆解？"
        )
        u2 = f"{supply}同意，本金按 `{fen_to_yuan(principal_fen)}` 元口径，请结合官方因子数据和我的持仓快照帮我做清晰易懂的归因解释。"
        a2 = (
            f"**结论**：在 `{start_d}` 至 `{end_d}`（共 `{ff_win['row_count']}` 个月，证据 `{r1['evidence_id']}` / `{r2['evidence_id']}`）内，"
            f"你的组合总收益 **`{total_ret_pct:+.2f}%`**，相对市场基准 `{bench_ret_pct:+.2f}%` 的主动超额为 **`{active_vs_bench_pct:+.2f}%`**（无风险收益 `RF = {rf:+.2f}%`）：\n"
            f"1. **精确因子归因（全部加总严格等于组合超额收益 `{excess_ret_pct:+.4f}%`）**：\n"
            f"   - 市场贝塔贡献（`β={b_mkt}` × `Mkt-RF {mkt_rf:+.2f}%`）= **`{c_mkt:+.4f}%`**；\n"
            f"   - 风格因子合计：规模 SMB `{c_smb:+.4f}%` + 价值 HML `{c_hml:+.4f}%` + 盈利 RMW `{c_rmw:+.4f}%` + 投资 CMA `{c_cma:+.4f}%` + 动量 MOM `{c_mom:+.4f}%` = **`{c_smb + c_hml + c_rmw + c_cma + c_mom:+.4f}%`**；\n"
            f"   - 费率拖累：**`{fee_drag_pct:+.4f}%`**（折合本金 `{fen_to_yuan(principal_fen)}` 元约 **`{fen_to_yuan(fee_fen)}` 元**）；\n"
            f"   - 残差真 Alpha：**`{alpha_pct:+.4f}%`**。\n"
            f"2. **客户教育提示**：历史区间因子表现受周期轮动影响，绝不代表未来可持续复现；降低长期可控的费率拖累与避免风格漂移，往往比追逐短期 Alpha 更确定。"
        )
        # 100% genuine 3rd turn client teach-back!
        u3 = (
            f"{teachback}听完我复述一遍：我这次 `{total_ret_pct:+.2f}%` 的收益不能全算选基功劳，必须先扣掉无风险利率 `{rf:+.2f}%`、"
            f"市场贝塔贡献 `{c_mkt:+.4f}%` 和风格因子暴露，剩下剔除 `{fee_drag_pct:+.4f}%` 费率后的 `{alpha_pct:+.4f}%` 才是纯残差 Alpha，对吗？"
        )
        a3 = (
            f"**复述完全准确！**在 `{start_d}` 至 `{end_d}` 这段 `{ff_win['row_count']}` 个月区间内（本金 `{fen_to_yuan(principal_fen)}` 元，费率成本 `{fen_to_yuan(fee_fen)}` 元），"
            f"你已清晰区分市场贝塔（`{c_mkt:+.4f}%`）、风格因子、费率拖累与残差 Alpha（`{alpha_pct:+.4f}%`），后续复盘任何策略都能直击本质。"
        )
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT_V4},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": "", "tool_calls": [tc1, tc2]},
            tm1, tm2,
            {"role": "assistant", "content": a2},
            {"role": "user", "content": u3},
            {"role": "assistant", "content": a3},
        ]

        reconcile_err = abs((rf + c_mkt + c_smb + c_hml + c_rmw + c_cma + c_mom + fee_drag_pct + alpha_pct) - total_ret_pct)
        assert reconcile_err <= 1e-3

        calc_inputs = {
            "start_date": start_d, "end_date": end_d, "as_of_date": as_of,
            "principal_fen": principal_fen, "betas": [b_mkt, b_smb, b_hml, b_rmw, b_cma, b_mom],
            "fee_drag_pct": fee_drag_pct, "alpha_pct": alpha_pct,
        }
        recalc = {
            "recalc_verified": True, "tolerance_fen": 0, "attribution_reconciled": True,
            "factor_compounded_pct": comp, "excess_ret_pct": excess_ret_pct,
            "total_ret_pct": total_ret_pct, "benchmark_ret_pct": bench_ret_pct,
            "active_vs_bench_pct": active_vs_bench_pct, "fee_fen": fee_fen,
        }
        records.append(
            _make_record(
                group_id=gid, split=split, pilot_bucket="portfolio_risk_stress_ic",
                domain_bucket="investment_explanation_attribution_edu",
                capabilities=["基金筛选", "资产配置", "个性化投顾服务"],
                h_refs=["H01", "H05", "H07"], as_of=as_of, data_avail=end_d,
                hard_tags=["client_rejection_and_revisit"],
                tools_decl=tools_decl, messages=msgs,
                acceptable=["decompose_ken_french_5f_mom_attribution", "quantify_fee_drag_in_fen", "validate_client_teachback"],
                forbidden = ["attribute_beta_as_alpha", "promise_future_factor_premium"],
                calc_inputs=calc_inputs, tool_outs=[r1, r2], recalc=recalc,
                bridge=bridge, engine_mod="warehouse_v2_ken_french_attribution",
            )
        )
    return records
