"""
Aurelia Wealth · 曜金智投 — Live Portfolio-Grounded Advisory Chat Endpoint (`POST /api/agents/chat`).

Returns structured Chinese private-wealth advice 100% compatible with the frontend `CopilotMessage`
contract (`summaryCn`, `contentCn`, `metrics`, `methodologyNoteCn`, `actions`), backed by live
SciPy optimization, stress testing, rebalance/TLH calculations, and optional BYOK LLM prose.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from ..data_universe import (
    ASSET_MAP,
    CLIENT_PERSONAS,
    TRADITIONAL_ACTIVE_TER,
    get_risk_tier_meta,
    vector_to_weights_dict,
    weights_dict_to_vector,
)
from ..quant_service import (
    compute_black_litterman,
    compute_portfolio_metrics,
    compute_rebalance_and_tlh,
    compute_risk_parity,
    evaluate_stress_scenarios,
)
from .llm_client import ResolvedLLMConfig, generate_llm_prose


async def run_advisory_chat(
    payload: Dict[str, Any],
    llm_config: ResolvedLLMConfig,
) -> Dict[str, Any]:
    """Generates live portfolio-grounded institutional advisory response with executable Action Cards."""
    message = str(payload.get("query") or payload.get("message") or payload.get("prompt") or "请诊断我当前的投资组合健康度。")
    persona_id = str(payload.get("personaId") or "affluent-growth")
    persona = CLIENT_PERSONAS.get(persona_id, CLIENT_PERSONAS["affluent-growth"])

    risk_score = float(payload.get("riskScore") or persona["riskDnaScore"])
    total_capital = float(payload.get("totalCapitalCny") or persona["defaultCapitalCny"])
    marginal_tax_rate = float(payload.get("marginalTaxRate") or 0.20)
    active_engine = str(payload.get("activeEngine") or persona["preferredEngine"])

    curr_w = vector_to_weights_dict(
        weights_dict_to_vector(payload.get("currentWeights") or persona["seededCurrentWeights"])
    )
    tgt_w = vector_to_weights_dict(
        weights_dict_to_vector(payload.get("targetWeights") or persona["seededTargetWeights"])
    )

    tier = get_risk_tier_meta(risk_score)
    curr_m = compute_portfolio_metrics(curr_w)
    tgt_m = compute_portfolio_metrics(tgt_w)
    rebal = compute_rebalance_and_tlh(
        current_weights=curr_w,
        target_weights=tgt_w,
        total_capital=total_capital,
        marginal_tax_rate=marginal_tax_rate,
        persona_id=persona_id,
    )
    stress = evaluate_stress_scenarios(curr_w, total_capital)
    stress_map = {s["scenarioId"]: s for s in stress}
    rp = compute_risk_parity(respect_box_constraints=True)
    bl = compute_black_litterman(risk_dna_score=risk_score)

    q = message.lower()
    actions: List[Dict[str, Any]] = []
    metrics_badges: List[Dict[str, str]] = []

    if any(k in q for k in ("税", "tlh", "节税", "亏损", "洗售", "tax")):
        summary_cn = (
            f"实时税务扫描识别出 {len(rebal['tlhSwaps'])} 笔可收割浮亏批次，"
            f"在 30 天防洗售护栏下预计即刻锁定节税 Alpha ¥{rebal['totalTaxSavingsCny']:,}。"
        )
        swap_text = "\n".join(
            f"- **{s['sellTicker']} → {s['buySubstituteTicker']}**（相关性 $r={s['correlation']:.3f}$）："
            f"浮亏 ¥{s['unrealizedLossCny']:,}，按 {marginal_tax_rate*100:.0f}% 税率节税 **¥{s['estimatedTaxSavingsCny']:,}**。"
            for s in rebal["tlhSwaps"]
        ) or "- 当前账户无显著浮亏批次，建议维持现有税务成本基础。"
        content_cn = (
            f"### 税务亏损收割（TLH）实时诊断\n\n"
            f"针对您的 **¥{total_capital:,.0f}** 全球 ETF 账户，Python 量化税务引擎已完成全批次穿透：\n\n"
            f"{swap_text}\n\n"
            f"通过买入不同指数/发行方的高相关替代 ETF，组合保持近 100% 市场敞口不踏空，同时合法规避 30 天洗售规则。"
        )
        metrics_badges = [
            {"labelCn": "预计当年节税", "value": f"¥{rebal['totalTaxSavingsCny']:,}", "tone": "emerald"},
            {"labelCn": "可换仓批次", "value": f"{len(rebal['tlhSwaps'])} 笔", "tone": "gold"},
            {"labelCn": "边际税率口径", "value": f"{marginal_tax_rate*100:.0f}%", "tone": "sapphire"},
            {"labelCn": "洗售隔离期", "value": "30 天", "tone": "neutral"},
        ]
        actions.append(
            {
                "id": f"act-{uuid.uuid4().hex[:6]}",
                "type": "HARVEST_TAX_LOSS",
                "labelCn": f"一键执行 TLH 节税换仓（+¥{rebal['totalTaxSavingsCny']:,}）",
                "descriptionCn": "卖出浮亏批次并同步买入高相关防洗售替代 ETF，锁定税务 Alpha。",
                "impactBadgeCn": f"节税 ¥{rebal['totalTaxSavingsCny']:,}",
            }
        )
    elif any(k in q for k in ("压力", "危机", "2008", "2022", "滞胀", "回撤", "跌", "风险", "stress")):
        gfc = stress_map["GFC_2008"]
        hike = stress_map["HIKE_2022"]
        stag = stress_map["STAGFLATION"]
        summary_cn = (
            f"极端情景穿透显示：2008 危机预计回撤 {gfc['portfolioReturn']*100:.1f}%（跑赢 60/40 基准 {gfc['defensiveAlphaBps']:+d} bps），"
            f"2022 股债双杀回撤 {hike['portfolioReturn']*100:.1f}%，滞胀情景 {stag['portfolioReturn']*100:.1f}%。"
        )
        content_cn = (
            f"### 极端宏观压力测试与下行防线拆解\n\n"
            f"- **2008 全球金融危机**：组合预估回撤 **`{gfc['portfolioReturn']*100:.1f}%`**（约 `¥{gfc['estimatedPnlCny']:,}`），"
            f"最佳避风港为 `{gfc['bestContributor']['ticker']}`（贡献 `{gfc['bestContributor']['contribution']*100:+.2f}%`），"
            f"最大拖累为 `{gfc['worstContributor']['ticker']}`。\n"
            f"- **2022 激进加息股债双杀**：预估回撤 **`{hike['portfolioReturn']*100:.1f}%`**，跑赢传统 60/40 `{hike['defensiveAlphaBps']:+d} bps`。\n"
            f"- **高通胀滞胀情景**：预估波动 **`{stag['portfolioReturn']*100:.1f}%`**。\n\n"
            f"若希望进一步压缩尾部回撤，建议切换至全天候风险平价模型（年化波动率仅 **`{rp['metrics']['volatility']*100:.2f}%`**，夏普 **`{rp['metrics']['sharpe']:.2f}`**）。"
        )
        metrics_badges = [
            {"labelCn": "2008 危机回撤", "value": f"{gfc['portfolioReturn']*100:.1f}%", "tone": "crimson"},
            {"labelCn": "2022 双杀回撤", "value": f"{hike['portfolioReturn']*100:.1f}%", "tone": "gold"},
            {"labelCn": "95% 年化 CVaR", "value": f"{curr_m['cvar95']*100:.1f}%", "tone": "sapphire"},
            {"labelCn": "全天候替代波动", "value": f"{rp['metrics']['volatility']*100:.2f}%", "tone": "emerald"},
        ]
        actions.extend(
            [
                {
                    "id": f"act-{uuid.uuid4().hex[:6]}",
                    "type": "APPLY_RISK_PARITY",
                    "labelCn": "一键切换至全天候风险平价（ERC）",
                    "descriptionCn": f"将组合年化波动率平滑降至 {rp['metrics']['volatility']*100:.2f}%，均衡十大资产风险预算。",
                    "impactBadgeCn": f"波动 {rp['metrics']['volatility']*100:.1f}%",
                },
                {
                    "id": f"act-{uuid.uuid4().hex[:6]}",
                    "type": "NAVIGATE_SIMULATION",
                    "labelCn": "前往动态闭环仿真沙盒注入危机演练",
                    "descriptionCn": "在 Markov+GARCH 仿真器中亲自检验危机体制下智能体的防御表现。",
                    "impactBadgeCn": "Markov+GARCH",
                },
            ]
        )
    elif any(k in q for k in ("再平衡", "漂移", "调仓", "超配", "rebalance", "drift")):
        summary_cn = (
            f"当前组合总漂移度 {rebal['totalDrift']*100:.2f}%（最大单项偏离 {rebal['maxAbsDrift']*100:.2f}%），"
            f"建议执行 {len(rebal['orders'])} 笔拆单调仓，预估滑点仅 {rebal['weightedExecutionCostBps']:.1f} bps。"
        )
        order_lines = "\n".join(
            f"- **{o['action']} {o['ticker']}**（{o['nameCn']}）：`¥{o['amountCny']:,}`，权重 `{o['preWeight']*100:.1f}% → {o['postWeight']*100:.1f}%`（滑点 `{o['executionCostBps']:.1f} bps`）"
            for o in rebal["orders"][:5]
        )
        content_cn = (
            f"### 持仓漂移审计与低摩擦再平衡方案\n\n"
            f"您的持仓因前期资产涨跌分化已产生 `{rebal['totalDrift']*100:.2f}%` 的结构偏离，执行纪律再平衡预计将组合夏普比率"
            f"从 `{rebal['sharpeBefore']:.2f}` 提升至 **`{rebal['sharpeAfter']:.2f}`**（`{rebal['sharpeDelta']:+.3f}`）：\n\n"
            f"{order_lines}\n\n"
            f"全部调仓预估双边换手 `¥{rebal['totalTurnoverCny']:,}`，总交易成本 `¥{rebal['totalExecutionCostCny']:,.0f}`。"
        )
        metrics_badges = [
            {"labelCn": "组合总漂移", "value": f"{rebal['totalDrift']*100:.2f}%", "tone": "gold"},
            {"labelCn": "夏普提升", "value": f"{rebal['sharpeDelta']:+.3f}", "tone": "emerald"},
            {"labelCn": "预估执行滑点", "value": f"{rebal['weightedExecutionCostBps']:.1f} bps", "tone": "sapphire"},
            {"labelCn": "调仓指令数", "value": f"{len(rebal['orders'])} 笔", "tone": "neutral"},
        ]
        actions.append(
            {
                "id": f"act-{uuid.uuid4().hex[:6]}",
                "type": "APPLY_REBALANCE",
                "labelCn": f"一键执行智能再平衡（{len(rebal['orders'])} 笔）",
                "descriptionCn": "高抛超配资产、低吸低配资产，将持仓漂移精确归零并写入审计账本。",
                "impactBadgeCn": f"夏普 {rebal['sharpeDelta']:+.2f}",
            }
        )
    else:
        ter_diff_bps = round((TRADITIONAL_ACTIVE_TER - curr_m["weightedTer"]) * 10000)
        summary_cn = (
            f"{persona['nameCn']}（{tier['code']} {tier['nameCn']}）当前组合预期净年化 {curr_m['expectedReturn']*100:.2f}%、"
            f"夏普 {curr_m['sharpe']:.2f}、加权费率仅 {curr_m['weightedTer']*100:.2f}%；存在 {rebal['totalDrift']*100:.1f}% 仓位漂移及 ¥{rebal['totalTaxSavingsCny']:,} 节税空间。"
        )
        content_cn = (
            f"### 曜金虚拟 CIO 实时组合体检报告\n\n"
            f"已接入 Python SciPy 量化后端对您的 **¥{total_capital:,.0f}** 账户（当前引擎 `{active_engine}`）完成实时演算：\n\n"
            f"1. **风险收益效率**：当前预期净年化收益 **`{curr_m['expectedReturn']*100:.2f}%`**，波动率 **`{curr_m['volatility']*100:.2f}%`**，"
            f"夏普比率 **`{curr_m['sharpe']:.2f}`**，跨资产分散化比率 `DR = {curr_m['diversificationRatio']:.2f}x`。\n"
            f"2. **买方费率优势**：底层全球 ETF 综合 TER 仅 **`{curr_m['weightedTer']*100:.2f}%`**，较传统主动基金（1.50%）每年省下 **`{ter_diff_bps} bps`** 隐性费率。\n"
            f"3. **即时优化抓手**：当前漂移 `{rebal['totalDrift']*100:.2f}%`（再平衡后目标夏普 `{tgt_m['sharpe']:.2f}`），"
            f"叠加 Black-Litterman 观点后夏普可达 **`{bl['metrics']['sharpe']:.2f}`**，同时存在 **`¥{rebal['totalTaxSavingsCny']:,}`** 的即刻 TLH 节税 Alpha。"
        )
        metrics_badges = [
            {"labelCn": "预期净年化", "value": f"{curr_m['expectedReturn']*100:.2f}%", "tone": "gold"},
            {"labelCn": "当前夏普", "value": f"{curr_m['sharpe']:.2f}", "tone": "sapphire"},
            {"labelCn": "总漂移度", "value": f"{rebal['totalDrift']*100:.2f}%", "tone": "crimson" if rebal["totalDrift"] >= 0.05 else "gold"},
            {"labelCn": "可收割节税", "value": f"¥{rebal['totalTaxSavingsCny']:,}", "tone": "emerald"},
        ]
        actions.extend(
            [
                {
                    "id": f"act-{uuid.uuid4().hex[:6]}",
                    "type": "APPLY_REBALANCE",
                    "labelCn": "执行纪律再平衡归零漂移",
                    "descriptionCn": f"消除 {rebal['totalDrift']*100:.1f}% 持仓偏移，优化风险调整收益。",
                    "impactBadgeCn": f"夏普 {rebal['sharpeDelta']:+.2f}",
                },
                {
                    "id": f"act-{uuid.uuid4().hex[:6]}",
                    "type": "APPLY_BL_OPTIMAL",
                    "labelCn": "应用 Black-Litterman 宏观观点方案",
                    "descriptionCn": f"融合全球宏观视图，夏普比率提升至 {bl['metrics']['sharpe']:.2f}。",
                    "impactBadgeCn": f"夏普 {bl['metrics']['sharpe']:.2f}",
                },
            ]
        )

    mode = "deterministic-quant"
    if llm_config.enabled:
        llm_reply = await generate_llm_prose(
            llm_config,
            system_prompt="你是 Aurelia Wealth 曜金智投虚拟 CIO。回答必须严格基于给定的 Python 量化实算数据，禁止捏造数字，保持瑞士私人银行专业克制中文口吻。",
            user_prompt=(
                f"用户问题：{message}\n"
                f"真实量化快照：客户 {persona['nameCn']} ({tier['code']})，总资产 ¥{total_capital:,.0f}，"
                f"当前净预期年化 {curr_m['expectedReturn']*100:.2f}%，波动率 {curr_m['volatility']*100:.2f}%，"
                f"夏普 {curr_m['sharpe']:.2f}，漂移 {rebal['totalDrift']*100:.2f}%，TLH 可节税 ¥{rebal['totalTaxSavingsCny']:,}，"
                f"2008 危机回撤 {stress_map['GFC_2008']['portfolioReturn']*100:.1f}%。\n"
                f"请用专业 Markdown 分点回答用户问题。"
            ),
        )
        if llm_reply:
            content_cn = llm_reply
            mode = "llm-enhanced"

    return {
        "id": f"msg-{uuid.uuid4().hex[:10]}",
        "role": "assistant",
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "summaryCn": summary_cn,
        "contentCn": content_cn,
        "metrics": metrics_badges,
        "methodologyNoteCn": "数据由 Aurelia Python SciPy SLSQP 量化引擎与风险压力模型实时演算，历史模拟不代表未来收益保证。",
        "actions": actions,
    }
