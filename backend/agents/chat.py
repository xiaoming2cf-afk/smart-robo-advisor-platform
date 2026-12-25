"""
Aurelia Wealth · 曜金智投 — Live Local Qwen3.5-4B & Grounded Candidate-Action Advisory Chat (`POST /api/agents/chat`).

T029 Guarantees:
1. Candidate actions (`actions`) are emitted ONLY when backed by complete, verified tool receipts
   (`candidateOnly: True, requiresReviewAndChoice: True, executed: False`) — NEVER auto-executed.
2. When local Ollama is requested and offline/unreachable (`model_unavailable`), returns `actions=[]`
   and honestly reports unavailability without fabricating actions, fills, or model prose.
3. Preserves legacy deterministic-quant compatibility when `llmConfig.provider == "none"` (no external
   LLM and no forced offline Ollama probe), running real read-only quant tools (`get_portfolio_snapshot`,
   `get_stress_test_snapshot`) and tagging `executionMode="rules"` honestly.
"""

from __future__ import annotations

import re
from time import perf_counter
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..schemas import FundingPlan
from ..tools.registry import ToolReceipt, execute_tool_call
from .funding import preview_funding
from .business_review import review_business
from .llm_client import ResolvedLLMConfig
from .local_runtime import run_local_model_chat
from .local_tool_control import cash_payment_update, confirmed_cash_context


def _build_metrics_badges(
    *,
    execution_mode: str,
    execution_badge_cn: str,
    model_name: str,
    tool_receipts: List[Dict[str, Any]],
    latency_ms: float,
) -> List[Dict[str, str]]:
    tone_map = {
        "local_model": "emerald",
        "validator_intercepted": "gold",
        "rules": "sapphire",
        "model_unavailable": "crimson",
    }
    return [
        {
            "labelCn": "执行路径",
            "value": execution_badge_cn,
            "tone": tone_map.get(execution_mode, "neutral"),
        },
        {
            "labelCn": "基座模型",
            "value": model_name,
            "tone": "sapphire" if execution_mode not in ("model_unavailable", "rules") else "neutral",
        },
        {
            "labelCn": "工具回执",
            "value": f"{len(tool_receipts)} 次",
            "tone": "gold" if tool_receipts else "neutral",
        },
        {
            "labelCn": "响应耗时",
            "value": f"{int(round(latency_ms))} ms",
            "tone": "neutral",
        },
    ]


def _extract_history(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    raw = payload.get("messages") or payload.get("history") or []
    out: List[Dict[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                out.append({"role": role, "content": content})
    return out


def _focused_tools(message: str, history: List[Dict[str, str]]) -> Optional[List[str]]:
    """Narrow clear single-purpose queries only. Mixed questions retain the full registry."""
    if re.search(r"持仓|组合|配置|压力测试|调仓|赎回|基金|市场|账户|税费|行情|资料|知识库", message):
        return None
    spread = bool(re.search(r"美债|美国.*国债|国债.*利差", message) and re.search(r"利差|基点|收益率差", message))
    cash = bool(re.search(r"付款|支付|要付|现金|定存|应急金", message) and
                re.search(r"缺口|还差|够不够|差多少|是否足够", message))
    if not cash and cash_payment_update(message) is not None:
        cash = (confirmed_cash_context(message, history) is not None
                or any(m["role"] == "user" and re.search(r"定存|应急金|资金缺口", m["content"])
                       for m in history[-6:]))
    if cash == spread:
        return None
    return ["calculate_cash_gap" if cash else "query_treasury_spread"]


def _build_grounded_candidate_actions(
    query: str,
    receipts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Build candidate actions ONLY from complete, verified `status == 'ok'` tool receipts.
    Every action is explicitly marked `candidateOnly=True, requiresReviewAndChoice=True, executed=False`.
    """
    ok_by_name = {
        r.get("toolName"): r
        for r in receipts
        if isinstance(r, dict) and r.get("status") == "ok" and isinstance(r.get("data"), dict)
    }
    port_r = ok_by_name.get("get_portfolio_snapshot")
    stress_r = ok_by_name.get("get_stress_test_snapshot")
    if not port_r and not stress_r:
        return []

    q = query.lower()
    actions: List[Dict[str, Any]] = []
    pdata = port_r["data"] if port_r else {}
    ev_port = port_r.get("evidenceId") if port_r else None
    ev_stress = stress_r.get("evidenceId") if stress_r else None

    def _mk_action(
        action_type: str,
        label_cn: str,
        desc_cn: str,
        badge_cn: str,
        evidence_id: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "id": f"act-{uuid.uuid4().hex[:6]}",
            "type": action_type,
            "labelCn": label_cn,
            "descriptionCn": desc_cn,
            "impactBadgeCn": badge_cn,
            "candidateOnly": True,
            "requiresReviewAndChoice": True,
            "executed": False,
            "evidenceId": evidence_id,
        }

    if any(k in q for k in ("税", "tlh", "节税", "亏损", "洗售", "tax")) and port_r:
        tax_save = int(pdata.get("tlhTaxSavingsCny", 0))
        actions.append(
            _mk_action(
                "HARVEST_TAX_LOSS",
                f"生成 TLH 节税换仓候选方案（预计节税 ¥{tax_save:,}）",
                "基于实时量化回执生成高相关替代 ETF 换仓草案，需经风控复核与客户确认后方可执行。",
                f"节税 ¥{tax_save:,}",
                ev_port,
            )
        )
    elif any(k in q for k in ("压力", "危机", "2008", "2022", "滞胀", "回撤", "跌", "风险", "stress")) and (port_r or stress_r):
        rp_vol = pdata.get("riskParityVolPct")
        if rp_vol is not None and ev_port:
            actions.append(
                _mk_action(
                    "APPLY_RISK_PARITY",
                    "复核风险平价候选方案",
                    f"组合测算显示风险平价方案年化波动率约 {rp_vol}%，可在组合实验室比较。",
                    f"波动 {rp_vol}%",
                    ev_port,
                )
            )
        actions.append(
            _mk_action(
                "NAVIGATE_SIMULATION",
                "前往动态闭环仿真沙盒演练极端情景",
                "在 Markov+GARCH 仿真器中验证危机体制下的防御表现。",
                "Markov+GARCH",
                ev_stress or ev_port,
            )
        )
    elif any(k in q for k in ("再平衡", "漂移", "调仓", "超配", "rebalance", "drift")) and port_r:
        orders_n = int(pdata.get("rebalanceOrderCount", 0))
        sharpe_d = float(pdata.get("sharpeDelta", 0.0))
        actions.append(
            _mk_action(
                "APPLY_REBALANCE",
                f"生成纪律再平衡候选提案（{orders_n} 笔调仓草案）",
                "基于实时漂移回执生成再平衡草案，需经独立复核与客户确认后方可下单。",
                f"夏普 {sharpe_d:+.2f}",
                ev_port,
            )
        )
    elif port_r:
        drift_pct = float(pdata.get("totalDriftPct", 0.0))
        sharpe_d = float(pdata.get("sharpeDelta", 0.0))
        bl_sharpe = float(pdata.get("blSharpe", 0.0))
        actions.append(
            _mk_action(
                "APPLY_REBALANCE",
                "生成纪律再平衡候选提案",
                f"消除 {drift_pct:.1f}% 持仓偏移，需经复核与客户确认后执行。",
                f"夏普 {sharpe_d:+.2f}",
                ev_port,
            )
        )
        actions.append(
            _mk_action(
                "APPLY_BL_OPTIMAL",
                "生成 Black-Litterman 宏观观点候选提案",
                f"融合全球宏观视图，候选夏普 {bl_sharpe:.2f}，需经复核与客户确认。",
                f"夏普 {bl_sharpe:.2f}",
                ev_port,
            )
        )

    return actions


def _run_deterministic_grounded_chat(
    message: str,
    request_context: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Explicit `llmConfig.provider == 'none'` deterministic quant path (T029 legacy compatibility).
    Executes real read-only quant tools, grounds all metrics & candidate actions strictly in verified
    receipts, and honestly labels `executionMode='rules'`, `modelAvailable=False`.
    """
    request_id = f"req-{uuid.uuid4().hex[:12]}"
    r_port: ToolReceipt = execute_tool_call(
        "get_portfolio_snapshot", {}, request_id=request_id, request_context=request_context
    )
    r_stress: ToolReceipt = execute_tool_call(
        "get_stress_test_snapshot", {}, request_id=request_id, request_context=request_context
    )
    receipts = [r_port.to_dict(), r_stress.to_dict()]
    tool_calls = [
        {
            "callId": r.callId,
            "toolName": r.toolName,
            "arguments": r.arguments,
            "status": r.status,
            "durationMs": r.durationMs,
        }
        for r in (r_port, r_stress)
    ]
    pdata = r_port.data
    sdata = r_stress.data.get("scenarios") or []
    gfc = next((s for s in sdata if s.get("scenarioId") == "GFC_2008"), {})
    hike = next((s for s in sdata if s.get("scenarioId") == "HIKE_2022"), {})
    stag = next((s for s in sdata if s.get("scenarioId") == "STAGFLATION"), {})

    q = message.lower()
    if any(k in q for k in ("税", "tlh", "节税", "亏损", "洗售", "tax")):
        summary_cn = (
            f"实时量化税务扫描识别出 {pdata['tlhSwapCount']} 笔可收割浮亏批次，"
            f"在 30 天防洗售护栏下预计可锁定节税 Alpha ¥{pdata['tlhTaxSavingsCny']:,}。"
        )
        content_cn = (
            f"### 税务亏损收割（TLH）实时诊断\n\n"
            f"- **账户快照**：{pdata['personaNameCn']}（{pdata['riskTier']}），总资产 `¥{pdata['totalCapitalCny']:,.0f}`。\n"
            f"- **可收割批次**：`{pdata['tlhSwapCount']}` 笔，预计当年节税 **¥{pdata['tlhTaxSavingsCny']:,}**。\n"
            f"- **证据标识**：`[{r_port.evidenceId}]`（仅生成候选草案，需经复核与客户确认后方可执行）。"
        )
    elif any(k in q for k in ("压力", "危机", "2008", "2022", "滞胀", "回撤", "跌", "风险", "stress")):
        summary_cn = (
            f"极端情景穿透显示：2008 危机预计回撤 {gfc.get('portfolioReturnPct', 0):.1f}%，"
            f"2022 加息股债双杀 {hike.get('portfolioReturnPct', 0):.1f}%，滞胀情景 {stag.get('portfolioReturnPct', 0):.1f}%。"
        )
        content_cn = (
            f"### 极端宏观压力测试与下行防线拆解\n\n"
            f"- **2008 全球金融危机**：预估回撤 **{gfc.get('portfolioReturnPct', 0):.1f}%**（`¥{gfc.get('estimatedPnlCny', 0):,.0f}`）。\n"
            f"- **2022 激进加息双杀**：预估回撤 **{hike.get('portfolioReturnPct', 0):.1f}%**。\n"
            f"- **全天候替代参考**：风险平价年化波动率 `{pdata['riskParityVolPct']:.2f}%`，夏普 `{pdata['riskParitySharpe']:.2f}`。\n"
            f"- **证据标识**：`[{r_stress.evidenceId}]` `[{r_port.evidenceId}]`（历史情景假设估算）。"
        )
    elif any(k in q for k in ("再平衡", "漂移", "调仓", "超配", "rebalance", "drift")):
        summary_cn = (
            f"当前组合总漂移度 {pdata['totalDriftPct']:.2f}%，建议生成 {pdata['rebalanceOrderCount']} 笔纪律再平衡候选草案，"
            f"预计夏普变化 {pdata['sharpeDelta']:+.3f}。"
        )
        content_cn = (
            f"### 持仓漂移审计与低摩擦再平衡方案\n\n"
            f"- **漂移状态**：总漂移 `{pdata['totalDriftPct']:.2f}%`，拟拆单 `{pdata['rebalanceOrderCount']}` 笔。\n"
            f"- **效率对比**：当前夏普 `{pdata['sharpe']:.2f}` → 目标夏普 `{pdata['targetSharpe']:.2f}`（`{pdata['sharpeDelta']:+.3f}`）。\n"
            f"- **证据标识**：`[{r_port.evidenceId}]`（候选草案，未经复核与确认不生成委托）。"
        )
    else:
        summary_cn = (
            f"{pdata['personaNameCn']}（{pdata['riskTier']}）当前预期净年化 {pdata['expectedReturnPct']:.2f}%、"
            f"夏普 {pdata['sharpe']:.2f}、加权费率 {pdata['weightedTerPct']:.2f}%；漂移 {pdata['totalDriftPct']:.2f}%，TLH 可节税 ¥{pdata['tlhTaxSavingsCny']:,}。"
        )
        content_cn = (
            f"### 曜金智投实时组合体检报告（量化实算回执）\n\n"
            f"1. **风险收益效率**：预期净年化 **{pdata['expectedReturnPct']:.2f}%**，波动率 **{pdata['volatilityPct']:.2f}%**，夏普 **{pdata['sharpe']:.2f}**。\n"
            f"2. **买方费率优势**：加权 TER **{pdata['weightedTerPct']:.2f}%**，较传统主动基金年省 **{pdata['terSavingsBpsVsActive']} bps**。\n"
            f"3. **即时优化候选**：漂移 `{pdata['totalDriftPct']:.2f}%`，BL 方案夏普 `{pdata['blSharpe']:.2f}`，TLH 节税空间 **¥{pdata['tlhTaxSavingsCny']:,}**。\n"
            f"- **证据标识**：`[{r_port.evidenceId}]` `[{r_stress.evidenceId}]`。"
        )

    actions = _build_grounded_candidate_actions(message, receipts)
    total_ms = round(r_port.durationMs + r_stress.durationMs, 2)
    metrics_badges = _build_metrics_badges(
        execution_mode="rules",
        execution_badge_cn="量化引擎实算（非模型）",
        model_name="none (deterministic-quant)",
        tool_receipts=receipts,
        latency_ms=total_ms,
    )
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {
        "id": f"msg-{uuid.uuid4().hex[:10]}",
        "requestId": request_id,
        "role": "assistant",
        "mode": "rules",
        "executionMode": "rules",
        "executionBadgeCn": "量化引擎实算（非模型）",
        "modelName": "none",
        "modelAvailable": False,
        "timestamp": now_iso,
        "summaryCn": summary_cn,
        "contentCn": content_cn,
        "rawModelOutput": "",
        "metrics": metrics_badges,
        "methodologyNoteCn": "本次按请求使用确定性 Python SciPy 量化工具实算（未调用语言模型），所有候选动作均需独立复核与客户确认。",
        "toolCalls": tool_calls,
        "toolReceipts": receipts,
        "evidenceIds": [r_port.evidenceId, r_stress.evidenceId],
        "validatorIssues": [],
        "latencyMs": total_ms,
        "ollamaLatencyMs": 0.0,
        "toolLatencyMs": total_ms,
        "error": None,
        "actions": actions,
    }


async def run_advisory_chat(
    payload: Dict[str, Any],
    llm_config: Optional[ResolvedLLMConfig] = None,
) -> Dict[str, Any]:
    """
    Runs real multi-turn local Ollama `qwen3.5:4b` tool-calling advisory chat.
    - When `llmConfig.provider == "none"` AND no explicit `ollamaBaseUrl` / `ollamaModel` is specified,
      executes deterministic read-only quant tools (preserving legacy `test_api.py` compatibility without
      pretending an LLM ran).
    - Otherwise calls local Ollama `qwen3.5:4b`: emits grounded candidate actions ONLY when backed by
      verified `ok` receipts, and NEVER fabricates actions or fills when `model_unavailable`.
    """
    if payload.get("fundingPlan") is not None:
        # A complete form replaces earlier drafts, including stale model guesses.
        return preview_funding(FundingPlan.model_validate(payload["fundingPlan"]))

    _ = llm_config  # Explicitly unused: zero external LLM dependency
    message = str(
        payload.get("query")
        or payload.get("message")
        or payload.get("prompt")
        or "请诊断我当前的投资组合健康度。"
    ).strip()
    history = _extract_history(payload)

    request_context: Dict[str, Any] = {
        "personaId": payload.get("personaId") or "affluent-growth",
        "riskScore": payload.get("riskScore"),
        "totalCapitalCny": payload.get("totalCapitalCny"),
        "activeEngine": payload.get("activeEngine") or "mvo",
        "currentWeights": payload.get("currentWeights"),
        "targetWeights": payload.get("targetWeights"),
        "marginalTaxRate": payload.get("marginalTaxRate") or 0.20,
        "treasuryFixture": payload.get("treasuryFixture"),
        "treasuryFixtures": payload.get("treasuryFixtures"),
    }

    raw_llm_cfg = payload.get("llmConfig")
    explicit_no_llm = (
        isinstance(raw_llm_cfg, dict)
        and raw_llm_cfg.get("provider") == "none"
        and not payload.get("ollamaBaseUrl")
        and not payload.get("ollamaModel")
        and not payload.get("treasuryFixture")
        and not payload.get("treasuryFixtures")
    )
    review_started = perf_counter()
    review = review_business(message, history)
    if review and (explicit_no_llm or payload.get("preferBusinessReview") is True):
        # There is no portfolio calculation or model receipt for a policy review.
        result = dict(
            id=f"msg-{uuid.uuid4().hex[:10]}", role="assistant", mode="rules", metrics=[],
            requestId=f"req-{uuid.uuid4().hex[:12]}", executionMode="rules",
            timestamp=datetime.now(timezone.utc).isoformat(), modelName="none", modelAvailable=False,
            rawModelOutput="", toolCalls=[], toolReceipts=[], evidenceIds=[], validatorIssues=[],
            latencyMs=round((perf_counter() - review_started) * 1000, 3),
            ollamaLatencyMs=0.0, toolLatencyMs=0.0, error=None,
        )
        return _apply_review(result, review)
    if explicit_no_llm:
        return _run_deterministic_grounded_chat(message, request_context)

    focused = _focused_tools(message, history)
    if focused == ["calculate_cash_gap"]:
        # Bind an unambiguous payment offset, never a deposit maturity or an older message.
        payment_dates = re.findall(
            r"(?:第\s*)?(\d+(?:\.\d+)?)\s*个?月(?:后)?\s*(?:需|要|必须)?(?:付|支付|交款)", message
        )
        if len(payment_dates) == 1 and not re.search(r"或|可能|取消|不再|原本|原定", message):
            request_context["tool_argument_constraints"] = {
                "calculate_cash_gap": {"payment_months": float(payment_dates[0])}
            }
    runtime_res = await run_local_model_chat(
        user_message=message,
        history=history,
        request_context=request_context,
        allowed_tool_names=focused,
        max_tool_rounds=1 if focused else 4,
        base_url=payload.get("ollamaBaseUrl"),
        model_name=payload.get("ollamaModel"),
    )

    metrics_badges = _build_metrics_badges(
        execution_mode=runtime_res.executionMode,
        execution_badge_cn=runtime_res.executionBadgeCn,
        model_name=runtime_res.modelName,
        tool_receipts=runtime_res.toolReceipts,
        latency_ms=runtime_res.latencyMs,
    )

    methodology_note = (
        f"执行路径：{runtime_res.executionBadgeCn}（模型 `{runtime_res.modelName}`，"
        f"外部云端 LLM 依赖 = 0，工具回执 {len(runtime_res.toolReceipts)} 次，"
        f"耗时 {runtime_res.latencyMs:.0f} ms）。历史情景与测算不代表未来收益保证。"
    )

    # Emit candidate actions ONLY when model ran and produced complete verified receipts
    actions = (
        _build_grounded_candidate_actions(message, runtime_res.toolReceipts)
        if runtime_res.modelAvailable and runtime_res.executionMode == "local_model"
        and not runtime_res.validatorIssues and not runtime_res.error
        and all(r.get("status") == "ok" for r in runtime_res.toolReceipts)
        else []
    )

    result = {
        "id": f"msg-{uuid.uuid4().hex[:10]}",
        "requestId": runtime_res.requestId,
        "role": "assistant",
        "mode": runtime_res.executionMode,
        "executionMode": runtime_res.executionMode,
        "executionBadgeCn": runtime_res.executionBadgeCn,
        "modelName": runtime_res.modelName,
        "modelAvailable": runtime_res.modelAvailable,
        "timestamp": runtime_res.timestamp,
        "summaryCn": runtime_res.summaryCn,
        "contentCn": runtime_res.contentCn,
        "rawModelOutput": runtime_res.rawModelOutput,
        "metrics": metrics_badges,
        "methodologyNoteCn": methodology_note,
        "toolCalls": runtime_res.toolCalls,
        "toolReceipts": runtime_res.toolReceipts,
        "evidenceIds": runtime_res.evidenceIds,
        "validatorIssues": runtime_res.validatorIssues,
        "latencyMs": runtime_res.latencyMs,
        "ollamaLatencyMs": runtime_res.ollamaLatencyMs,
        "toolLatencyMs": runtime_res.toolLatencyMs,
        "error": runtime_res.error,
        "actions": actions,
    }
    return _apply_review(result, review) if review else result


def _apply_review(result: dict, review: dict) -> dict:
    """Keep runtime provenance intact while clearly labelling the visible author."""
    badge = "业务规则复核 · 只读"
    if result["executionMode"] != "rules":
        badge += " · " + result["executionBadgeCn"]
    if result["metrics"]:
        result["metrics"][0]["value"] = badge
    return {
        **result, "answerSource": "business_rules", "businessReview": review,
        "summaryCn": review["summaryCn"], "contentCn": review["contentCn"], "actions": [],
        "executionBadgeCn": badge,
        "methodologyNoteCn": (
            f"正文由业务规则 {review['policy']} 根据用户陈述生成，未接入交易回报系统，未执行操作。"
            + result.get("methodologyNoteCn", "")
        ),
    }
