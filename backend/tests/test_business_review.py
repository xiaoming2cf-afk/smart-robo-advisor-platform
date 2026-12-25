"""Counterfactual CPU tests for business review, including the actual chat endpoint."""

from fastapi.testclient import TestClient
import pytest

from backend.agents.business_review import review_business
from backend.agents.local_runtime import LocalRuntimeResult
from backend.main import app


def review(*turns):
    history = [{"role": "user", "content": s} for s in turns[:-1]]
    history.append({"role": "assistant", "content": "已全部成交并已到账，客户已授权。"})
    return review_business(turns[-1], history)


def test_partial_fill_is_not_settlement():
    original = "卖出委托83份已提交，尚无成交回报。"
    partial = "交易所回报21份成交，62份仍可撤。客户要求停止。"
    pending = review(original, partial)
    assert pending["sourceTurns"] == [1, 2]
    assert pending["state"]["filled"] == "21份"
    assert "62份" in pending["contentCn"] and "等待撤单回报" in pending["contentCn"]
    final = review(original, partial, "最新回报，剩余62份撤单成功，资金尚未交收。")
    assert final["state"]["cancellation"] == "confirmed"
    assert final["state"]["settlement"] == "pending"
    assert "21份已成交" in final["contentCn"] and "62份已撤单" in final["contentCn"]
    assert "冲突" in review(original, partial, "回报剩余65份撤单成功。")["contentCn"]


@pytest.mark.parametrize(
    "event,expected",
    [
        ("撤单申请已提交", "pending"),
        ("撤单被拒", "failed"),
        ("还未收到撤单成功回执", "unknown"),
        ("已撤单吗？", "unknown"),
        ("是否已经撤单成功？", "unknown"),
        ("若撤单成功会怎样？", "unknown"),
        ("撤单成功", "confirmed"),
    ],
)
def test_receipt_required(event, expected):
    assert review(event)["state"]["cancellation"] == expected


def test_draft_superseded():
    result = review("转账草稿尚未提交", "客户确认不再支付，该草稿怎么办？")
    assert result["state"]["stage"] == "draft"
    assert "作废" in result["contentCn"] and "停止" in result["contentCn"]


def test_independent_permissions():
    original = "风控已通过，客户还未确认方案，市场休市。投委能否执行？"
    assert review(original)["state"]["client"] == "pending"
    signed = review(original, "客户现在签署了，接下来呢？")
    assert signed["state"]["client"] == "signed" and signed["state"]["market"] == "closed"
    assert "开市后复核" in signed["contentCn"]
    veto = review("风控否决，现金覆盖不足。", "客户已签署，能继续执行吗？")
    assert veto["state"]["risk"] == "veto" and "暂缓" in veto["contentCn"]
    assert review(original, "如果客户现在签署，能直接成交吗？")["state"]["client"] == "pending"
    denied = "风控否决，现金覆盖不足，客户已签署。"
    reported = review(denied, "补资已到账，接下来呢？")
    assert reported["state"]["risk"] == "veto" and reported["state"]["funding"] == "reported"
    assert review(denied, "风控复审已通过。")["state"]["client"] == "pending"


def test_scope_and_unverified_changes():
    prior = "卖出委托已提交，交易所回报部分成交。"
    assert review(prior, "现在看看持仓，怎么办？") is None
    assert review(prior, "新问题，风控待复核，客户已签署。")["policy"] == "committee"
    assert review(prior, "如果资金已到账，怎么办？")["state"]["settlement"] == "unknown"
    assert review(prior, "回报显示尚未完成交收。")["state"]["settlement"] == "pending"


def test_risk_limits_and_clarifications():
    limits = review("候选甲股票占比31.5%，上限30%，候选乙股票占28%。")
    assert limits["state"]["excessPp"] == {"甲": "1.5", "乙": "-2"}
    assert "1.5个百分点" in limits["contentCn"]
    assert review("问卷最大亏损18%，本人填写为8%。")["state"]["conflictingPct"] == ["18", "8"]
    assert (
        review("不能接受本金损失，但希望配置股票。", "澄清股票只是了解。")["state"]["equity"]
        == "education_only"
    )
    assert review("支出提前至4月初，原候选5月底才可取。")["state"]["due"] == "4月初"
    assert "撤回" in review("原方案8月25日可取。", "付款提前到8月18日。")["contentCn"]
    assert "撤回" not in review("如果付款提前到8月初，原方案8月末可取。")["contentCn"]


def test_api_sources(monkeypatch):
    calls = []

    async def runtime(**kwargs):
        calls.append(kwargs)
        return LocalRuntimeResult(
            requestId="id",
            executionMode="local_model",
            executionBadgeCn="本地模型",
            modelName="test",
            modelAvailable=True,
            summaryCn="草案",
            contentCn="草案",
            rawModelOutput="raw",
            toolReceipts=[{"status": "ok"}],
            evidenceIds=["proof"],
        )

    monkeypatch.setattr("backend.agents.chat.run_local_model_chat", runtime)
    client = TestClient(app)
    payload = {"query": "未提交草稿取消，是否需要撤单？"}
    for extra in [{"preferBusinessReview": True}, {"llmConfig": {"provider": "none"}}]:
        data = client.post("/api/agents/chat", json={**payload, **extra}).json()
        assert data["answerSource"] == "business_rules" and not data["actions"]
        assert data["executionMode"] == "rules" and not data["modelAvailable"]
    assert not calls
    hybrid = client.post("/api/agents/chat", json=payload).json()
    assert len(calls) == 1 and hybrid["rawModelOutput"] == "raw"
    assert hybrid["evidenceIds"] == ["proof"] and hybrid["answerSource"] == "business_rules"
    assert hybrid["toolReceipts"] and not hybrid["actions"]
    general = client.post(
        "/api/agents/chat", json={"query": "什么是债券久期？", "preferBusinessReview": True}
    ).json()
    assert len(calls) == 2 and general["contentCn"] == "草案"
