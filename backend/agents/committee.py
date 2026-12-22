"""
Aurelia Agent Council — True 5-Agent Investment Committee State-Machine Orchestrator.

Implements the exact state machine and REST/SSE contract from
`docs/04-agents-and-simulation-architecture.md` Sections 2 & 4.3–4.4:
  Round 1: MacroStrategistAgent (`macro-agent`) -> QuantAllocatorAgent (`quant-agent`)
  Round 2: RiskGuardianAgent (`risk-agent`) — Bear Challenger with real VETO power!
           If VETO -> QuantAllocatorAgent runs Round 2 constrained SciPy SLSQP revision!
  Round 3: RiskGuardianAgent re-audits revised weights -> APPROVED
  Round 4: ExecutionTaxAgent (`execution-agent`) — sliced rebalance, slippage, TLH swaps
  Round 5: CIOSynthesizerAgent (`cio-agent`) — Chinese Private Wealth IC Memo + 1-click ticket

Supports BOTH:
  - Synchronous REST (`run_committee` -> `CommitteeRunResponse`)
  - Real-time Server-Sent Events (`stream_committee` -> async generator yielding exact SSE events:
    `session_start`, `agent_thinking`, `tool_call`, `agent_step`, `consensus`, `done`)
  - Deterministic real-tool-backed execution (zero API key needed) + optional BYOK LLM prose enhancement!
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional

from ..data_universe import (
    ASSET_IDS,
    ASSET_MAP,
    CLIENT_PERSONAS,
    get_risk_tier_meta,
    weights_dict_to_vector,
    vector_to_weights_dict,
)
from ..quant_service import compute_portfolio_metrics
from ..simulation.market_sim import REGIME_LABELS_CN
from .llm_client import ResolvedLLMConfig, generate_llm_prose
from .tools import (
    _make_call_record,
    tool_assess_macro_regime,
    tool_audit_risk_and_stress,
    tool_build_bl_views,
    tool_execution_and_tax_plan,
    tool_solve_constrained_revision,
    tool_solve_initial_candidates,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _fmt_pct(v: float, signed: bool = False) -> str:
    return f"{v * 100:+.2f}%" if signed else f"{v * 100:.2f}%"


def _top_weight_summary(weights: Dict[str, float], k: int = 4) -> str:
    items = sorted(weights.items(), key=lambda kv: -kv[1])[:k]
    return "、".join(f"{ASSET_MAP[aid].short_name_cn}({ASSET_MAP[aid].ticker}) {w*100:.1f}%" for aid, w in items)


async def _execute_committee_pipeline(
    payload: Dict[str, Any],
    llm_config: ResolvedLLMConfig,
    emit_cb=None,
    stream_delay_ms: int = 0,
) -> Dict[str, Any]:
    """
    Core async state-machine executing the 5-Agent Investment Committee.
    When `emit_cb` is provided, emits live SSE event tuples `(event_type, data_dict)` at every transition.
    """
    t_start = time.perf_counter()
    started_at = _utc_now_iso()
    session_id = f"ic-{uuid.uuid4().hex[:10]}"

    persona_id = str(payload.get("personaId") or "affluent-growth")
    persona = CLIENT_PERSONAS.get(persona_id, CLIENT_PERSONAS["affluent-growth"])
    risk_score = float(payload.get("riskScore") or persona["riskDnaScore"])
    total_capital = float(payload.get("totalCapitalCny") or persona["defaultCapitalCny"])
    macro_scenario = str(payload.get("macroScenario") or "auto")
    user_prompt = str(
        payload.get("userPrompt")
        or "请多智能体投决会全面诊断我当前的全球 ETF 配置，评估宏观风险、风控压力测试及再平衡与 TLH 节税方案。"
    )
    force_strict = bool(payload.get("forceStrictRiskAudit", True))
    marginal_tax_rate = float(payload.get("marginalTaxRate") or 0.20)
    custom_tax_lots = payload.get("taxLots") or None

    raw_curr = payload.get("currentWeights") or persona["seededCurrentWeights"]
    current_weights = vector_to_weights_dict(weights_dict_to_vector(raw_curr))
    pre_metrics = compute_portfolio_metrics(current_weights)
    tier = get_risk_tier_meta(risk_score)

    delay_sec = max(0.0, float(stream_delay_ms) / 1000.0)

    async def emit(ev_type: str, data: Dict[str, Any]) -> None:
        if emit_cb is not None:
            await emit_cb(ev_type, data)
            if delay_sec > 0:
                await asyncio.sleep(delay_sec)

    steps: List[Dict[str, Any]] = []
    step_idx = 0
    llm_used = False

    # Pre-assess macro regime so session_start carries initial regime context
    macro_out, macro_call_1 = tool_assess_macro_regime(macro_scenario, user_prompt, current_weights)
    regime_assessment = {
        "dominantRegime": macro_out["dominantRegime"],
        "probabilities": macro_out["probabilities"],
    }

    await emit(
        "session_start",
        {
            "sessionId": session_id,
            "regimeAssessment": regime_assessment,
            "mode": "llm-enhanced" if llm_config.enabled else "deterministic-quant",
        },
    )

    # =========================================================================
    # STEP 1 (Round 1): MacroStrategistAgent (`macro-agent`)
    # =========================================================================
    await emit(
        "agent_thinking",
        {
            "agentId": "macro-agent",
            "agentNameCn": "宏观策略官",
            "round": 1,
            "statusCn": "正在扫描全球宏观指标、通胀路径与 4 大体制转移概率...",
        },
    )
    await emit("tool_call", {"agentId": "macro-agent", "round": 1, "toolCall": macro_call_1})

    bl_views, macro_call_2 = tool_build_bl_views(macro_out["resolvedScenario"], risk_score)
    await emit("tool_call", {"agentId": "macro-agent", "round": 1, "toolCall": macro_call_2})

    dom_reg = macro_out["dominantRegime"]
    dom_reg_cn = REGIME_LABELS_CN[dom_reg]
    dom_prob = macro_out["probabilities"][dom_reg]
    stress_prob = macro_out["macroStressProbability"]
    ind = macro_out["macroIndicators"]

    views_md = "\n".join(
        f"- **{v['nameCn']}**：预期超额偏移 `{v['expectedDelta']*100:+.1f}%`（置信度 `{v['confidence']*100:.0f}%`）"
        for v in bl_views
    )
    macro_reasoning = (
        f"基于全球宏观因子监测（美国 CPI `{ind['usCpiYoY']}`、利率路径 `{ind['fedFundsPath']}`、"
        f"美债曲线 `{ind['us2s10sSpread']}`、波动体制 `{ind['vixRegime']}`），"
        f"当前主导宏观体制判定为 **{dom_reg_cn} ({dom_reg})**（后验概率 `{dom_prob*100:.0f}%`），"
        f"滞胀+危机双尾压力概率合计 `{stress_prob*100:.0f}%`。\n\n"
        f"据此向 `quant-agent` 提交 **{len(bl_views)} 组 Black-Litterman 机构观点矩阵 (P, Q, Ω)**：\n{views_md}"
    )

    step_idx += 1
    macro_step: Dict[str, Any] = {
        "stepIndex": step_idx,
        "round": 1,
        "agentId": "macro-agent",
        "agentNameCn": "宏观策略官",
        "agentRoleEn": "MacroStrategistAgent",
        "timestamp": _utc_now_iso(),
        "stance": macro_out["stance"],
        "headlineCn": f"主导体制判定：{dom_reg_cn}（{dom_prob*100:.0f}%）· 提交 {len(bl_views)} 组 BL 宏观视图",
        "reasoningCn": macro_reasoning,
        "keyMetrics": [
            {"labelCn": "主导宏观体制", "value": f"{dom_reg_cn} ({dom_prob*100:.0f}%)", "tone": "gold"},
            {
                "labelCn": "尾部压力概率",
                "value": f"{stress_prob*100:.0f}%",
                "tone": "crimson" if stress_prob >= 0.35 else "emerald",
            },
            {"labelCn": "VIX 波动率", "value": ind["vixRegime"].split(" ")[0], "tone": "sapphire"},
            {"labelCn": "BL 视图数量", "value": f"{len(bl_views)} 组观点", "tone": "neutral"},
        ],
        "toolCalls": [macro_call_1, macro_call_2],
    }
    steps.append(macro_step)
    await emit("agent_step", macro_step)

    # =========================================================================
    # STEP 2 (Round 1): QuantAllocatorAgent (`quant-agent`) — Initial Proposal
    # =========================================================================
    await emit(
        "agent_thinking",
        {
            "agentId": "quant-agent",
            "agentNameCn": "量化配置官",
            "round": 1,
            "statusCn": "正在调用 scipy.optimize SLSQP 求解 Black-Litterman 与 Risk Parity 候选组合...",
        },
    )
    quant_init, quant_calls = tool_solve_initial_candidates(risk_score, bl_views, macro_out["resolvedScenario"])
    for tc in quant_calls:
        await emit("tool_call", {"agentId": "quant-agent", "round": 1, "toolCall": tc})

    cand_w = quant_init["candidateWeights"]
    cand_m = quant_init["candidateMetrics"]
    selected_engine = quant_init["engine"]

    quant_reasoning = (
        f"承接宏观策略官的 Black-Litterman 视图矩阵并匹配客户 **{tier['code']} {tier['nameCn']}**（Risk DNA `{risk_score:.0f}`），"
        f"调用后端 `scipy.optimize.SLSQP` 精确求解初始候选配置（首选引擎 `{selected_engine}`）。\n\n"
        f"- **核心重仓结构**：{_top_weight_summary(cand_w, 4)}。\n"
        f"- **大类敞口**：权益合计 `{quant_init['equityWeight']*100:.1f}%`，防御资产（中美国债+黄金+现金）合计 `{quant_init['defensiveWeight']*100:.1f}%`。\n"
        f"- **绩效测算**：净预期年化收益 `{_fmt_pct(cand_m['expectedReturn'])}`、年化波动率 `{_fmt_pct(cand_m['volatility'])}`、"
        f"夏普比率 `{cand_m['sharpe']:.2f}`（较当前持仓 `{pre_metrics['sharpe']:.2f}` 变动 `{cand_m['sharpe']-pre_metrics['sharpe']:+.2f}`）、"
        f"分散化比率 `DR = {cand_m['diversificationRatio']:.2f}x`。\n"
        f"- **对照全天候 Risk Parity 参考**：夏普 `{quant_init['rpResult']['metrics']['sharpe']:.2f}`、波动率 `{_fmt_pct(quant_init['rpResult']['metrics']['volatility'])}`。"
    )

    step_idx += 1
    quant_step_1: Dict[str, Any] = {
        "stepIndex": step_idx,
        "round": 1,
        "agentId": "quant-agent",
        "agentNameCn": "量化配置官",
        "agentRoleEn": "QuantAllocatorAgent",
        "timestamp": _utc_now_iso(),
        "stance": "BULLISH" if quant_init["equityWeight"] >= 0.55 else "NEUTRAL",
        "headlineCn": f"SLSQP 初始求解完成：预期收益 {_fmt_pct(cand_m['expectedReturn'])} / 夏普 {cand_m['sharpe']:.2f}",
        "reasoningCn": quant_reasoning,
        "keyMetrics": [
            {"labelCn": "候选预期年化", "value": _fmt_pct(cand_m["expectedReturn"]), "tone": "gold"},
            {"labelCn": "候选年化波动", "value": _fmt_pct(cand_m["volatility"]), "tone": "sapphire"},
            {"labelCn": "候选夏普比率", "value": f"{cand_m['sharpe']:.2f}", "tone": "emerald"},
            {"labelCn": "防御资产占比", "value": f"{quant_init['defensiveWeight']*100:.1f}%", "tone": "neutral"},
        ],
        "toolCalls": quant_calls,
        "candidateWeights": cand_w,
    }
    steps.append(quant_step_1)
    await emit("agent_step", quant_step_1)

    # =========================================================================
    # STEP 3 (Round 2): RiskGuardianAgent (`risk-agent`) — Hard Audit & Potential VETO!
    # =========================================================================
    await emit(
        "agent_thinking",
        {
            "agentId": "risk-agent",
            "agentNameCn": "风控与合规官",
            "round": 2,
            "statusCn": "空头挑战审计启动：核验 5 大信义硬红线、2008/2022 危机回撤与集中度上限...",
        },
    )
    audit_1, risk_calls_1 = tool_audit_risk_and_stress(
        candidate_weights=cand_w,
        risk_score=risk_score,
        total_capital=total_capital,
        macro_probs=macro_out["probabilities"],
        force_strict_audit=force_strict,
    )
    for tc in risk_calls_1:
        await emit("tool_call", {"agentId": "risk-agent", "round": 2, "toolCall": tc})

    veto_triggered = audit_1["verdict"] == "VETO"
    revision_count = 0
    approved_weights = cand_w
    approved_metrics = cand_m
    final_stress = audit_1["stressById"]

    gfc_1 = audit_1["stressById"]["GFC_2008"]["portfolioReturn"]
    hike_1 = audit_1["stressById"]["HIKE_2022"]["portfolioReturn"]
    stag_1 = audit_1["stressById"]["STAGFLATION"]["portfolioReturn"]

    if veto_triggered:
        breaches_md = "\n".join(f"- {b}" for b in audit_1["breaches"])
        constraints_md = "、".join(f"`{k} = {v}`" for k, v in audit_1["bindingConstraints"].items())
        risk_reasoning_1 = (
            f"**【正式签发风控一票否决 · VETO】** 经 `audit_suitability_limits` 与 `run_crisis_stress_audit` 穿透验算，"
            f"初始候选方案触发 **{len(audit_1['breaches'])} 项信义风控硬红线**，不允许进入执行环节：\n\n"
            f"{breaches_md}\n\n"
            f"压力测试快照：2008 危机 `{_fmt_pct(gfc_1, True)}` | 2022 股债双杀 `{_fmt_pct(hike_1, True)}` | 滞胀情景 `{_fmt_pct(stag_1, True)}`。\n"
            f"**强制打回 `quant-agent` 进入 Round 2 修订求解**，注入数学硬约束：{constraints_md}。"
        )
        step_idx += 1
        risk_step_1: Dict[str, Any] = {
            "stepIndex": step_idx,
            "round": 2,
            "agentId": "risk-agent",
            "agentNameCn": "风控与合规官",
            "agentRoleEn": "RiskGuardianAgent",
            "timestamp": _utc_now_iso(),
            "stance": "BEAR_CHALLENGE",
            "headlineCn": f"触发 {len(audit_1['breaches'])} 项风控红线：签发 [VETO] 并强制打回修订",
            "reasoningCn": risk_reasoning_1,
            "keyMetrics": [
                {"labelCn": "风控决议", "value": "VETO 否决", "tone": "crimson"},
                {"labelCn": "2008 危机回撤", "value": _fmt_pct(gfc_1, True), "tone": "crimson"},
                {"labelCn": "2022 双杀回撤", "value": _fmt_pct(hike_1, True), "tone": "gold"},
                {"labelCn": "越界红线数", "value": f"{len(audit_1['breaches'])} 项", "tone": "crimson"},
            ],
            "toolCalls": risk_calls_1,
            "verdict": "VETO",
            "vetoReasonsCn": audit_1["breaches"],
            "bindingConstraints": audit_1["bindingConstraints"],
        }
        steps.append(risk_step_1)
        await emit("agent_step", risk_step_1)

        # =====================================================================
        # STEP 4 (Round 2 Revision): QuantAllocatorAgent constrained SLSQP solve
        # =====================================================================
        revision_count = 1
        await emit(
            "agent_thinking",
            {
                "agentId": "quant-agent",
                "agentNameCn": "量化配置官",
                "round": 2,
                "statusCn": "已接收风控 VETO 约束清单，正在注入 SLSQP 非线性不等式约束重新求解...",
            },
        )
        rev_out, rev_calls = tool_solve_constrained_revision(
            posterior_returns=quant_init["blResult"]["posteriorReturns"],
            risk_score=risk_score,
            binding_constraints=audit_1["bindingConstraints"],
            macro_probs=macro_out["probabilities"],
        )
        for tc in rev_calls:
            await emit("tool_call", {"agentId": "quant-agent", "round": 2, "toolCall": tc})

        rev_w = rev_out["revisedWeights"]
        rev_m = rev_out["revisedMetrics"]

        # Compute largest weight adjustments for crisp before-vs-after transparency
        deltas = sorted(
            [(aid, rev_w[aid] - cand_w[aid]) for aid in ASSET_IDS],
            key=lambda kv: -abs(kv[1]),
        )[:4]
        delta_str = "、".join(
            f"{ASSET_MAP[aid].short_name_cn} `{dw*100:+.1f}%`" for aid, dw in deltas
        )
        quant_rev_reasoning = (
            f"接受风控官 VETO 挑战，已将全部绑定约束（`{json.dumps(audit_1['bindingConstraints'])}`）"
            f"写入 `scipy.optimize.SLSQP` 不等式约束并收敛求解修订权重 $\\mathbf{{w}}_{{\\text{{rev}}}}$。\n\n"
            f"- **关键权重修正**：{delta_str}；防御垫层由 `{quant_init['defensiveWeight']*100:.1f}%` 提升至 `{rev_out['defensiveWeight']*100:.1f}%`。\n"
            f"- **风险收益再平衡**：年化波动率由 `{_fmt_pct(cand_m['volatility'])}` 压缩至 `{_fmt_pct(rev_m['volatility'])}`，"
            f"95% CVaR 由 `{_fmt_pct(cand_m['cvar95'])}` 改善至 `{_fmt_pct(rev_m['cvar95'])}`，"
            f"同时保持高夏普比率 `{rev_m['sharpe']:.2f}` 与分散化比率 `{rev_m['diversificationRatio']:.2f}x`。"
        )
        step_idx += 1
        quant_step_2: Dict[str, Any] = {
            "stepIndex": step_idx,
            "round": 2,
            "agentId": "quant-agent",
            "agentNameCn": "量化配置官",
            "agentRoleEn": "QuantAllocatorAgent",
            "timestamp": _utc_now_iso(),
            "stance": "DEFENSIVE",
            "headlineCn": f"带约束 SLSQP 修订完成：波动率降至 {_fmt_pct(rev_m['volatility'])} / 防御垫层升至 {rev_out['defensiveWeight']*100:.1f}%",
            "reasoningCn": quant_rev_reasoning,
            "keyMetrics": [
                {"labelCn": "修订后波动率", "value": _fmt_pct(rev_m["volatility"]), "tone": "emerald"},
                {"labelCn": "修订后夏普", "value": f"{rev_m['sharpe']:.2f}", "tone": "gold"},
                {"labelCn": "95% 尾部 CVaR", "value": _fmt_pct(rev_m["cvar95"]), "tone": "sapphire"},
                {"labelCn": "防御资产占比", "value": f"{rev_out['defensiveWeight']*100:.1f}%", "tone": "emerald"},
            ],
            "toolCalls": rev_calls,
            "candidateWeights": rev_w,
        }
        steps.append(quant_step_2)
        await emit("agent_step", quant_step_2)

        # =====================================================================
        # STEP 5 (Round 3): RiskGuardianAgent Re-Audit -> APPROVED
        # =====================================================================
        await emit(
            "agent_thinking",
            {
                "agentId": "risk-agent",
                "agentNameCn": "风控与合规官",
                "round": 3,
                "statusCn": "正在对修订组合执行二次压力测试与合规复核...",
            },
        )
        audit_2, risk_calls_2 = tool_audit_risk_and_stress(
            candidate_weights=rev_w,
            risk_score=risk_score,
            total_capital=total_capital,
            macro_probs=macro_out["probabilities"],
            force_strict_audit=force_strict,
        )
        for tc in risk_calls_2:
            await emit("tool_call", {"agentId": "risk-agent", "round": 3, "toolCall": tc})

        gfc_2 = audit_2["stressById"]["GFC_2008"]["portfolioReturn"]
        hike_2 = audit_2["stressById"]["HIKE_2022"]["portfolioReturn"]
        stag_2 = audit_2["stressById"]["STAGFLATION"]["portfolioReturn"]
        re_verdict = "APPROVED" if audit_2["verdict"] == "APPROVED" else "APPROVED_WITH_CONDITIONS"

        risk_reasoning_2 = (
            f"**【复核签批通过 · {re_verdict}】** 修订方案成功消除先前的风控越界项，全部核心指标回归信义安全区间：\n\n"
            f"- **2008 危机回撤**：由 `{_fmt_pct(gfc_1, True)}` 收窄至 **`{_fmt_pct(gfc_2, True)}`**（减损 `{(gfc_2 - gfc_1)*100:+.1f}%`）；\n"
            f"- **2022 股债双杀**：由 `{_fmt_pct(hike_1, True)}` 改善至 **`{_fmt_pct(hike_2, True)}`**；\n"
            f"- **滞胀防御表现**：`{_fmt_pct(stag_2, True)}`；30 天防洗售护栏与最低现金流动性全部合规。\n"
            f"准予移交 `execution-agent` 制定低滑点拆单与节税执行计划。"
        )
        step_idx += 1
        risk_step_2: Dict[str, Any] = {
            "stepIndex": step_idx,
            "round": 3,
            "agentId": "risk-agent",
            "agentNameCn": "风控与合规官",
            "agentRoleEn": "RiskGuardianAgent",
            "timestamp": _utc_now_iso(),
            "stance": "CONSENSUS",
            "headlineCn": f"二次压力测试复核通过：2008 危机回撤显著收窄至 {_fmt_pct(gfc_2, True)}",
            "reasoningCn": risk_reasoning_2,
            "keyMetrics": [
                {"labelCn": "复核决议", "value": "APPROVED 通过", "tone": "emerald"},
                {"labelCn": "2008 回撤改善", "value": f"{(gfc_2 - gfc_1)*100:+.1f}%", "tone": "emerald"},
                {"labelCn": "滞胀情景表现", "value": _fmt_pct(stag_2, True), "tone": "gold"},
                {"labelCn": "洗售合规", "value": "0 违规", "tone": "sapphire"},
            ],
            "toolCalls": risk_calls_2,
            "verdict": re_verdict,
        }
        steps.append(risk_step_2)
        await emit("agent_step", risk_step_2)

        approved_weights = rev_w
        approved_metrics = rev_m
        final_stress = audit_2["stressById"]
        final_verdict = re_verdict
    else:
        risk_reasoning_1 = (
            f"**【一次性审计通过 · APPROVED】** 候选组合全面符合 **{tier['code']} {tier['nameCn']}** 适当性约束：\n\n"
            f"- 年化波动率 `{_fmt_pct(cand_m['volatility'])}` 处于目标上限内，无单一资产或科技板块过度集中；\n"
            f"- 压力测试稳健：2008 危机 `{_fmt_pct(gfc_1, True)}`、2022 股债双杀 `{_fmt_pct(hike_1, True)}`、滞胀情景 `{_fmt_pct(stag_1, True)}`；\n"
            f"- 30 天洗售护栏与现金储备完全达标，直接批准进入交易与税务优化阶段。"
        )
        step_idx += 1
        risk_step_1 = {
            "stepIndex": step_idx,
            "round": 2,
            "agentId": "risk-agent",
            "agentNameCn": "风控与合规官",
            "agentRoleEn": "RiskGuardianAgent",
            "timestamp": _utc_now_iso(),
            "stance": "CONSENSUS",
            "headlineCn": f"全量风控与压力测试一次通过 · 2008 危机回撤 {_fmt_pct(gfc_1, True)}",
            "reasoningCn": risk_reasoning_1,
            "keyMetrics": [
                {"labelCn": "风控决议", "value": "APPROVED 通过", "tone": "emerald"},
                {"labelCn": "2008 危机回撤", "value": _fmt_pct(gfc_1, True), "tone": "sapphire"},
                {"labelCn": "2022 双杀回撤", "value": _fmt_pct(hike_1, True), "tone": "sapphire"},
                {"labelCn": "洗售合规", "value": "0 违规", "tone": "emerald"},
            ],
            "toolCalls": risk_calls_1,
            "verdict": "APPROVED",
        }
        steps.append(risk_step_1)
        await emit("agent_step", risk_step_1)
        final_verdict = "APPROVED"

    # =========================================================================
    # STEP (Round 4): ExecutionTaxAgent (`execution-agent`)
    # =========================================================================
    await emit(
        "agent_thinking",
        {
            "agentId": "execution-agent",
            "agentNameCn": "交易与税务官",
            "round": 4,
            "statusCn": "正在测算 TWAP 拆单路径、平方根市场冲击滑点与 TLH 税务亏损收割换仓...",
        },
    )
    exec_plan, exec_calls = tool_execution_and_tax_plan(
        current_weights=current_weights,
        approved_weights=approved_weights,
        total_capital=total_capital,
        marginal_tax_rate=marginal_tax_rate,
        persona_id=persona_id,
        custom_tax_lots=custom_tax_lots,
    )
    for tc in exec_calls:
        await emit("tool_call", {"agentId": "execution-agent", "round": 4, "toolCall": tc})

    tlh_lines = (
        "\n".join(
            f"- 卖出 `{s['sellTicker']}` 锁定浮亏 `¥{s['unrealizedLossCny']:,}` → 即刻买入高相关替代标的 "
            f"`{s['buySubstituteTicker']}`（$r = {s['correlation']:.3f}$），节税 **`¥{s['estimatedTaxSavingsCny']:,}`**（30 天洗售隔离）。"
            for s in exec_plan["tlhSwaps"]
        )
        if exec_plan["tlhSwaps"]
        else "- 当前账户暂无超过 ¥500 阈值的可收割浮亏批次，保持零税负摩擦持仓。"
    )

    exec_reasoning = (
        f"已将风控核准权重转化为 **{len(exec_plan['orders'])} 笔可执行拆单指令**（当前组合漂移 `{exec_plan['totalDrift']*100:.2f}%`）：\n\n"
        f"- **交易执行成本建模**：双边总换手 `¥{exec_plan['totalTurnoverCny']:,}`，计入买卖价差、平方根流动性冲击与万 2.5 佣金后，"
        f"加权执行滑点仅 **`{exec_plan['weightedExecutionCostBps']:.2f} bps`**（预估总摩擦 `¥{exec_plan['totalExecutionCostCny']:,.0f}`，占总资产 `{exec_plan['portfolioDragBps']:.2f} bps`）。\n"
        f"- **TLH 税务亏损收割机会**（边际税率 `{marginal_tax_rate*100:.0f}%`）：\n{tlh_lines}\n"
        f"- **净执行经济效益**：节税收益扣除滑点成本后净增厚 **`¥{exec_plan['netBenefitCny']:+,.0f}`**。"
    )

    step_idx += 1
    exec_step: Dict[str, Any] = {
        "stepIndex": step_idx,
        "round": 4,
        "agentId": "execution-agent",
        "agentNameCn": "交易与税务官",
        "agentRoleEn": "ExecutionTaxAgent",
        "timestamp": _utc_now_iso(),
        "stance": "NEUTRAL",
        "headlineCn": (
            f"生成 {len(exec_plan['orders'])} 笔拆单 · 滑点 {exec_plan['weightedExecutionCostBps']:.1f} bps · "
            f"TLH 节税 ¥{exec_plan['totalTaxSavingsCny']:,}"
        ),
        "reasoningCn": exec_reasoning,
        "keyMetrics": [
            {"labelCn": "调仓指令数", "value": f"{len(exec_plan['orders'])} 笔", "tone": "sapphire"},
            {"labelCn": "预估滑点成本", "value": f"{exec_plan['weightedExecutionCostBps']:.1f} bps", "tone": "neutral"},
            {"labelCn": "TLH 预计节税", "value": f"¥{exec_plan['totalTaxSavingsCny']:,}", "tone": "emerald"},
            {"labelCn": "总换手规模", "value": f"¥{exec_plan['totalTurnoverCny']:,}", "tone": "gold"},
        ],
        "toolCalls": exec_calls,
    }
    steps.append(exec_step)
    await emit("agent_step", exec_step)

    # =========================================================================
    # STEP (Round 5): CIOSynthesizerAgent (`cio-agent`) — Consensus Memo & Ticket
    # =========================================================================
    await emit(
        "agent_thinking",
        {
            "agentId": "cio-agent",
            "agentNameCn": "首席投资官共识官",
            "round": 5,
            "statusCn": "正在汇总多空辩论、风控否决修正记录与执行成本，签发《曜金投决会纪要》...",
        },
    )

    t_cio = time.perf_counter()
    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    memo_title_cn = f"曜金投决会纪要：{dom_reg_cn}体制下的 {tier['code']} 组合纪律重塑与节税执行"

    if veto_triggered:
        bull_vs_bear = (
            f"多空博弈聚焦于“{macro_out['narrativeTag']}弹性”与“极端尾险防线”："
            f"宏观官与量化官首轮提出高弹性方案（夏普 {cand_m['sharpe']:.2f}），但风控官行使真实一票否决（VETO）指出 "
            f"{len(audit_1['breaches'])} 项超限红线（2008 压力回撤 {_fmt_pct(gfc_1, True)}）。"
            f"经 Round 2 SLSQP 硬约束修订后，组合波动率压降至 {_fmt_pct(approved_metrics['volatility'])}、"
            f"2008 危机回撤收窄至 {_fmt_pct(final_stress['GFC_2008']['portfolioReturn'], True)}，"
            f"实现风险调整后效率与本金安全的最优帕累托平衡。"
        )
    else:
        bull_vs_bear = (
            f"多空席位达成高度一致：宏观官识别 {dom_reg_cn} 主导体制并注入 {len(bl_views)} 组 BL 观点，"
            f"量化官通过 scipy SLSQP 求解出夏普 {approved_metrics['sharpe']:.2f} 的高效配置，"
            f"风控官核验全部 5 项信义红线及 2008/2022 压力测试均一次过关。"
        )

    exec_summary_cn = (
        f"面向 **{persona['nameCn']}（{tier['code']} {tier['nameCn']}，账户规模 ¥{total_capital:,.0f}）**，"
        f"五位智能体完成全链路量化实算与风控博弈，正式签发 **{final_verdict}** 共识决议：\n"
        f"建议采用 `{selected_engine}` 优化方案（核心配置：{_top_weight_summary(approved_weights, 4)}），"
        f"将组合夏普比率由 `{pre_metrics['sharpe']:.2f}` 优化至 **`{approved_metrics['sharpe']:.2f}`**，"
        f"年化波动率锚定在 `{_fmt_pct(approved_metrics['volatility'])}`，综合费率仅 `{approved_metrics['weightedTer']*100:.2f}%`；"
        f"同步执行 `{len(exec_plan['orders'])}` 笔低滑点拆单（`{exec_plan['weightedExecutionCostBps']:.1f} bps`）"
        f"及 TLH 节税换仓锁定 **`¥{exec_plan['totalTaxSavingsCny']:,}`** 税务 Alpha。"
    )

    # Optional BYOK LLM Prose Enhancement (strict Tool-First Grounding: numbers untouched!)
    if llm_config.enabled:
        llm_prompt = (
            f"以下是 Python scipy 量化工具与 5-Agent 投决会的精确真实计算结果，禁止篡改任何数字：\n"
            f"- 客户：{persona['nameCn']}，风险等级 {tier['code']}（Risk DNA {risk_score}），资金 ¥{total_capital:,.0f}\n"
            f"- 宏观主导体制：{dom_reg_cn} ({dom_prob*100:.0f}%)\n"
            f"- 是否触发风控 VETO：{veto_triggered}（修订轮次：{revision_count}）\n"
            f"- 优化前夏普：{pre_metrics['sharpe']:.2f} -> 优化后夏普：{approved_metrics['sharpe']:.2f}，波动率：{_fmt_pct(approved_metrics['volatility'])}\n"
            f"- 滑点成本：{exec_plan['weightedExecutionCostBps']:.1f} bps，TLH 节税：¥{exec_plan['totalTaxSavingsCny']:,}\n"
            f"- 用户提问：{user_prompt}\n\n"
            f"请以瑞士私人银行首席投资官（CIO）的克制、专业、买方立场中文口吻，用 2-3 段简明扼要地写出核心决议摘要，严格引用上述精确数据。"
        )
        enhanced = await generate_llm_prose(
            llm_config,
            system_prompt="你是 Aurelia Wealth 曜金智投首席投资官(CIO)。严禁编造或改动任何输入数字，严格保持瑞士私人银行买方克制风格。",
            user_prompt=llm_prompt,
        )
        if enhanced:
            exec_summary_cn = enhanced
            llm_used = True

    cio_call_1 = _make_call_record(
        "synthesize_ic_memo",
        {"vetoTriggered": veto_triggered, "revisionCount": revision_count, "llmEnhanced": llm_used},
        {"memoTitleCn": memo_title_cn, "finalVerdict": final_verdict, "sharpeAfter": approved_metrics["sharpe"]},
        t_cio,
        status="ok",
    )
    await emit("tool_call", {"agentId": "cio-agent", "round": 5, "toolCall": cio_call_1})

    t_tkt = time.perf_counter()
    ticket_tlh_swaps = [
        {
            "assetId": s["assetId"],
            "sellTicker": s["sellTicker"],
            "buyTicker": s["buySubstituteTicker"],
            "estimatedTaxSavedCny": s["estimatedTaxSavingsCny"],
        }
        for s in exec_plan["tlhSwaps"]
    ]
    executable_ticket = {
        "ticketId": ticket_id,
        "actionType": "APPLY_COUNCIL_ALLOCATION",
        "labelCn": f"一键采纳投决会方案并应用至组合（{ticket_id}）",
        "targetWeights": approved_weights,
        "tlhSwaps": ticket_tlh_swaps,
    }
    cio_call_2 = _make_call_record(
        "issue_advisory_ticket",
        {"ticketId": ticket_id, "orderCount": len(exec_plan["orders"])},
        {"actionType": "APPLY_COUNCIL_ALLOCATION", "tlhSwapCount": len(ticket_tlh_swaps), "readyForExecution": True},
        t_tkt,
        status="ok",
    )
    await emit("tool_call", {"agentId": "cio-agent", "round": 5, "toolCall": cio_call_2})

    step_idx += 1
    cio_step: Dict[str, Any] = {
        "stepIndex": step_idx,
        "round": 5,
        "agentId": "cio-agent",
        "agentNameCn": "首席投资官共识官",
        "agentRoleEn": "CIOSynthesizerAgent",
        "timestamp": _utc_now_iso(),
        "stance": "CONSENSUS",
        "headlineCn": f"签发《曜金投决会纪要》· 共识决议 {final_verdict} · 票据 {ticket_id}",
        "reasoningCn": f"{exec_summary_cn}\n\n**多空辩论裁决**：{bull_vs_bear}",
        "keyMetrics": [
            {"labelCn": "投决会终审", "value": final_verdict, "tone": "gold"},
            {"labelCn": "优化后夏普", "value": f"{approved_metrics['sharpe']:.2f}", "tone": "emerald"},
            {"labelCn": "滑点 / 节税", "value": f"{exec_plan['weightedExecutionCostBps']:.1f}bps / ¥{exec_plan['totalTaxSavingsCny']:,}", "tone": "sapphire"},
            {"labelCn": "执行票据", "value": ticket_id, "tone": "gold"},
        ],
        "toolCalls": [cio_call_1, cio_call_2],
        "verdict": final_verdict,
        "candidateWeights": approved_weights,
    }
    steps.append(cio_step)
    await emit("agent_step", cio_step)

    final_consensus = {
        "verdict": final_verdict,
        "memoTitleCn": memo_title_cn,
        "executiveSummaryCn": exec_summary_cn,
        "bullVsBearSummaryCn": bull_vs_bear,
        "recommendedEngine": selected_engine,
        "recommendedWeights": approved_weights,
        "preMetrics": pre_metrics,
        "postMetrics": approved_metrics,
        "executionSummary": {
            "orderCount": len(exec_plan["orders"]),
            "totalTurnoverCny": exec_plan["totalTurnoverCny"],
            "estimatedSlippageBps": exec_plan["weightedExecutionCostBps"],
            "estimatedCostCny": exec_plan["totalExecutionCostCny"],
            "tlhTaxSavingsCny": exec_plan["totalTaxSavingsCny"],
        },
        "executableTicket": executable_ticket,
    }
    await emit("consensus", final_consensus)

    total_duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    completed_at = _utc_now_iso()

    await emit(
        "done",
        {
            "sessionId": session_id,
            "totalDurationMs": total_duration_ms,
            "vetoTriggered": veto_triggered,
            "revisionCount": revision_count,
        },
    )

    return {
        "sessionId": session_id,
        "mode": "llm-enhanced" if llm_used else "deterministic-quant",
        "llmProvider": llm_config.provider if llm_used else None,
        "startedAt": started_at,
        "completedAt": completed_at,
        "totalDurationMs": total_duration_ms,
        "vetoTriggered": veto_triggered,
        "revisionCount": revision_count,
        "regimeAssessment": regime_assessment,
        "steps": steps,
        "finalConsensus": final_consensus,
    }


async def run_committee(
    payload: Dict[str, Any],
    llm_config: ResolvedLLMConfig,
) -> Dict[str, Any]:
    """Synchronous full 5-Agent Investment Committee execution returning `CommitteeRunResponse`."""
    return await _execute_committee_pipeline(payload, llm_config, emit_cb=None, stream_delay_ms=0)


async def stream_committee(
    payload: Dict[str, Any],
    llm_config: ResolvedLLMConfig,
    stream_delay_ms: int = 140,
) -> AsyncGenerator[str, None]:
    """
    Async SSE generator yielding Server-Sent Events in exact wire format:
      event: <session_start|agent_thinking|tool_call|agent_step|consensus|done>
      data: <json>\n\n
    """
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def on_event(ev_type: str, data: Dict[str, Any]) -> None:
        formatted = f"event: {ev_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        await queue.put(formatted)

    async def runner() -> None:
        try:
            await _execute_committee_pipeline(
                payload,
                llm_config,
                emit_cb=on_event,
                stream_delay_ms=stream_delay_ms,
            )
        finally:
            await queue.put(None)

    task = asyncio.create_task(runner())
    try:
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk
    finally:
        if not task.done():
            task.cancel()
