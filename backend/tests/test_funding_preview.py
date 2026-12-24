"""Checks for the structured advisory API. No broker, ledger writes, or live LLM required."""

import asyncio
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from backend.agents import chat, funding
from backend.agents.local_runtime import LocalRuntimeResult
from backend.main import app
from backend.schemas import FundingPlan

client = TestClient(app)


def test_form_replaces_history_and_never_asks_model(monkeypatch):
    async def unexpected(**kwargs):
        pytest.fail("a structured preview contacted the model")

    monkeypatch.setattr(chat, "run_local_model_chat", unexpected)
    response = client.post(
        "/api/agents/chat",
        json={
            "query": "再按原来安排赎回。",
            "messages": [{"role": "assistant", "content": "旧方案需赎回 20 万元。"}],
            "fundingPlan": {
                "previousPlan": "credited",
                "cashFen": 120,
                "creditedFen": 80,
                "creditIncluded": False,
                "reserveFen": 50,
                "paymentFen": 130,
                "paymentMonths": 0,
                "fundFen": 1000,
                "feeBps": 100,
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fundingResult"]["surplusFen"] == 20
    assert body["actions"] == []
    assert [r["toolName"] for r in body["toolReceipts"]] == ["calculate_cash_gap"]
    assert body["evidenceIds"] == [body["toolReceipts"][0]["evidenceId"]]
    assert body["toolReceipts"][0]["requestId"] == body["requestId"]


@pytest.mark.parametrize(
    "change",
    [
        {"paymentFen": True},
        {"cashFen": "300"},
        {"paymentMonths": -1},
        {"depositMonths": 1},
        {"reserveIncluded": 1},
        {"previousPlan": "pending", "creditIncluded": True},
        {"previousPlan": "credited", "creditedFen": 200},
        {"previousPlan": "credited", "creditedFen": 0, "creditIncluded": False},
        {"feeBps": 10},
        {"feeBps": -1, "fundFen": 50},
        {"cashFen": 2**53 - 1, "depositFen": 1, "depositMonths": 1},
        {"execute": True},
    ],
)
def test_ambiguous_or_invalid_snapshot_rejected(change):
    p = {"cashFen": 300, "paymentFen": 300, "reserveFen": 10, "paymentMonths": 1}
    assert client.post("/api/agents/chat", json={"fundingPlan": {**p, **change}}).status_code == 422


def test_receipt_error_never_returns_a_quote(monkeypatch):
    dispatch = funding.execute_tool_call

    def fail(*args, **kwargs):
        return replace(dispatch(*args, **kwargs), status="error")

    monkeypatch.setattr(funding, "execute_tool_call", fail)
    result = client.post(
        "/api/agents/chat",
        json={"fundingPlan": {"cashFen": 1, "paymentFen": 2, "paymentMonths": 0, "reserveFen": 0}},
    )
    assert result.status_code == 503
    assert "fundingResult" not in result.json()


@pytest.mark.parametrize("bps", [0, 1, 10, 51, 100, 5000, 9999])
def test_partial_redemption_and_fees_reconcile_in_integer_fen(bps):
    for gap in (1, 2, 99, 101, 10000, 1234567):
        for limit in (0, 1, gap - 1, gap, gap + 1, 10_000_000):
            p = FundingPlan(
                cashFen=300,
                reserveFen=300,
                paymentFen=gap,
                paymentMonths=2,
                fundFen=limit,
                feeBps=bps if limit else None,
            )
            r = funding.preview_funding(p)["fundingResult"]
            # Positive cents, half up. Check net available using the full cap,
            # independently of the inverse gross quote in the implementation.
            max_net = limit - (limit * bps + 5000) // 10000
            assert 0 <= r["grossFen"] <= limit
            assert r["feeFen"] == (r["grossFen"] * bps + 5000) // 10000
            assert r["netFen"] == min(max_net, gap)
            assert r["remainingGapFen"] == gap - r["netFen"]
            assert r["mutated"] is False


def test_candidate_actions_are_suppressed_on_interception(monkeypatch):
    async def intercepted(**kwargs):
        return LocalRuntimeResult(
            requestId="intercepted",
            executionMode="validator_intercepted",
            executionBadgeCn="修正",
            modelName="local",
            modelAvailable=True,
            summaryCn="部分回执",
            contentCn="需复核",
            rawModelOutput="",
            toolReceipts=[
                {
                    "toolName": "get_portfolio_snapshot",
                    "status": "ok",
                    "data": {"totalDriftPct": 4.2},
                    "evidenceId": "EV-1",
                }
            ],
            validatorIssues=["旧方案已失效"],
        )

    monkeypatch.setattr(chat, "run_local_model_chat", intercepted)
    assert asyncio.run(chat.run_advisory_chat({"query": "需要再平衡吗？"}))["actions"] == []


def test_focused_tools_keep_other_and_mixed_requests_open():
    assert chat._focused_tools("10年减2年美国国债利差如何？", []) == ["query_treasury_spread"]
    assert chat._focused_tools("活期加上定存，还差多少？", []) == ["calculate_cash_gap"]
    assert chat._focused_tools("第 4 个月付款", [{"role": "user", "content": "有一笔定存。"}]) == [
        "calculate_cash_gap"
    ]
    assert chat._focused_tools("还有现金缺口吗，同时看一下我的持仓", []) is None
    assert chat._focused_tools("资金缺口与美国国债利差有何关系？同时看看现金缺口", []) is None
    assert chat._focused_tools("请看看风险", []) is None
