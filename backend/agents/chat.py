"""
Aurelia Wealth · 曜金智投 — Live Local Qwen3.5-4B Multi-Turn Advisory Chat (`POST /api/agents/chat`).

Wires `POST /api/agents/chat` directly to `backend/agents/local_runtime.py` (local Ollama `qwen3.5:4b`
with whitelist tool calling, decimal integer-fen math, Treasury spread lookup, and programmatic
post-check verification gate). ZERO external LLM dependency and ZERO deceptive rule-fallback!
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .llm_client import ResolvedLLMConfig
from .local_runtime import run_local_model_chat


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
        "model_unavailable": "crimson",
    }
    badges: List[Dict[str, str]] = [
        {
            "labelCn": "执行路径",
            "value": execution_badge_cn,
            "tone": tone_map.get(execution_mode, "neutral"),
        },
        {
            "labelCn": "基座模型",
            "value": model_name,
            "tone": "sapphire" if execution_mode != "model_unavailable" else "crimson",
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
    return badges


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


async def run_advisory_chat(
    payload: Dict[str, Any],
    llm_config: Optional[ResolvedLLMConfig] = None,
) -> Dict[str, Any]:
    """
    Runs real multi-turn local Ollama `qwen3.5:4b` tool-calling advisory chat.
    Note: `llm_config` (external BYOK) is intentionally ignored to enforce zero external LLM dependency.
    """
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

    runtime_res = await run_local_model_chat(
        user_message=message,
        history=history,
        request_context=request_context,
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

    return {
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
        "actions": [],
    }
