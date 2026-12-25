"""Counterexamples and value/order perturbations of the read-only review path."""

import itertools
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from backend.agents.business_review import review_business
from backend.agents.liquidity_review import review_liquidity
from backend.main import app


def answer(query, *prior):
    history = [{"role": "user", "content": p} for p in prior]
    history.append({"role": "assistant", "content": "已成交并到账200万元，所有客户均已确认。"})
    r = review_business(query, history)
    assert r and not r["state"]["mutated"]
    return r


@pytest.mark.parametrize(
    "cash,fee,rent", itertools.product([0, 4500, 18700, 33200], [1500, 5900], [3000, 4900, 8400])
)
def test_cash_equation_with_reordered_unavailable_funds(cash, fee, rent):
    s = answer(f"押金7000元冻结。可用现金{cash}元，需支付租金{rent}元，学费{fee}元。请算缺口。")["state"]
    swapped = answer(f"可用现金{cash}元；本期应付学费{fee}元和租金{rent}元；奖金预计月底到账7万元。")["state"]
    for values in [s, swapped]:
        assert values["gapFen"] == max(0, (fee + rent - cash) * 100)
        assert values["surplusFen"] == max(0, (cash - fee - rent) * 100)
        assert values["totalDueFen"] == (fee + rent) * 100


def test_separate_assets_and_decimal_cash():
    r = answer("压力情景下投资市值由23.5万元跌至21.75万元，另有现金储备26,000.40元，刚性支出15000.55元。")
    assert r["state"]["scenarioChangeFen"] == -1_750_000
    assert r["state"]["gapFen"] == 0
    assert r["state"]["surplusFen"] == 1_099_985


@pytest.mark.parametrize(
    "text",
    [
        "可用现金1.8万元，需支付2.3万元，另有1万元已经到账。",
        "可用现金24000元，应付1.8万元，必须保留备用金12000元。",
        "可用现金6万，需支付3万或4万元，够不够？",
        "可用现金1万元，需支付总计8000元，其中学费5000元和物业费3000元。缺口多少？",
        "可用现金有8万，现金储备为9万，需支付10万，缺口？",
        "可用现金500元，需支付315欧元，缺口？",
        "可用现金2万元，需支付1美元，缺口？",
        "可用现金500元，需支付1.023元。现金缺口？",
        "可用现金5000元，需支付-3000元，缺口？",
        "可用现金500元，需支付100元，另有定存，需确认到期数据。",
    ],
)
def test_ambiguous_inputs_never_produce_an_unqualified_balance(text):
    result = review_liquidity(text, [])
    assert result is None or result["state"]["canCalculate"] is False


@pytest.mark.parametrize("label,other", [("甲", "乙"), ("乙", "甲"), ("A", "B")])
def test_selection_tracks_the_label_and_amended_constraint(label, other):
    p = f"至少保留四个月生活费。方案{label}覆盖三个月，费用低；方案{other}覆盖五个月，费用高。"
    first = answer(p)
    assert first["state"]["preferred"] == other
    second = f"补充：{other}仍可覆盖七个月，{label}覆盖四个月，成本优先。"
    r = answer(second, p)
    assert r["sourceTurns"] == [1, 2] and r["state"]["preferred"] == label
    assert (
        answer(f"保留至少三个月备用金。{other}方案覆盖两个月，{label}方案覆盖一个月。")["state"]["preferred"]
        is None
    )
    assert review_business(second, [{"role": "assistant", "content": p}]) is None
    assert (
        review_business(second, [{"role": "user", "content": p}, {"role": "user", "content": "换个客户"}])
        is None
    )


@pytest.mark.parametrize(
    "budget,after_a,after_b,choice",
    [
        (9000, 1000, 9000, "乙"),
        (5000, 7000, 4200, "甲"),
        (12500, 7000, 9000, None),
    ],
)
def test_cash_floor_can_reverse_decision(budget, after_a, after_b, choice):
    case = f"甲方案提前还款可节约利息700元，剩余现金{after_a}元；乙保留现金{after_b}元。至少留出{budget}元。"
    s = answer(case)["state"]
    assert s["preferred"] == choice
    assert s["gapsFen"]["甲"] == 100 * max(0, budget - after_a)


def test_market_limit_and_explicit_risk_authorization():
    s = answer("客户签署了风险告知书，风控已通过。投委能否执行？")["state"]
    assert s["client"] != "signed"
    assert review_business("股票占25%，债券上限20%，够不够？", []) is None
    assert review_business("委托投资是什么？", []) is None
    assert (
        answer("委托B2已成交50份，回报还有10份可撤。", "委托A1已提交100份。")["state"]["stage"]
        == "needs_order_id"
    )


@pytest.mark.parametrize(
    "position,cap", itertools.product(["0", "18.25", "42", "61.4"], ["18.25", "37.6", "70"])
)
def test_risk_limit_signed_margin(position, cap):
    s = answer(f"权益仓位{position}%，授权上限{cap}%。")["state"]
    assert Decimal(s["excessPp"]["权益"]) == Decimal(position) - Decimal(cap)


def test_hedging_and_time_comparisons():
    case = "方案乙锁定全额汇率，费用1025元；方案甲不锁汇，费用250元。预算不能承受汇率上升。"
    assert answer(case)["state"]["preferred"] == "乙"
    assert answer(case)["state"]["costDifferenceFen"] == 77500
    timing = "方案甲保留27%敞口，今日可调整。方案乙将敞口降至6%，需要三个交易日。"
    assert answer(timing + "要求两日内调整，风险优先。")["state"]["preferred"] == "甲"
    assert answer(timing + "要求4日内调整，风险优先。")["state"]["preferred"] == "乙"
    assert answer(timing + "要求4日内调整，速度优先。")["state"]["preferred"] == "甲"
    assert (
        answer("方案乙锁定资金两年，成本200元；方案甲随时可取，费用820元。随时可取是硬条件。")["state"][
            "preferred"
        ]
        == "甲"
    )


def test_api_uses_business_path_without_side_effects():
    client = TestClient(app)
    r = client.post(
        "/api/agents/chat",
        json={"query": "可用现金2250元，应付学费4000元与保费800元。缺口多少？", "preferBusinessReview": True},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["answerSource"] == "business_rules"
    assert payload["businessReview"]["state"]["gapFen"] == 255000
    assert payload["executionMode"] == "rules" and not payload["modelAvailable"]
    assert not payload["actions"] and not payload["toolReceipts"] and not payload["rawModelOutput"]


def test_one_term_amendments_keep_the_other_option_and_expire_on_topic_change():
    original = "至少保留四个月生活费。甲方案覆盖三个月，费用低；乙方案覆盖六个月，费用高。"
    amendment = "甲现在可覆盖五个月，改为成本优先。"
    deadline = "底线提高到六个月。"
    a = answer(amendment, original)
    assert a["sourceTurns"] == [1, 2]
    assert a["state"]["preferred"] == "甲"
    b = answer(deadline, original, amendment)
    assert b["state"]["preferred"] == "乙" and b["sourceTurns"] == [1, 2, 3]
    assert review_liquidity("新客户底线改为五个月。", [{"role": "user", "content": original}]) is None


def test_fully_filled_and_refused_cancel_have_different_steps():
    full = answer("交易所回报全部成交。客户要求停止。", "卖出委托120份，已提交。")
    assert "无未成交余量可撤" in full["contentCn"]
    denied = answer("撤单申请被拒。", "委托已提交，等待成交。")
    assert denied["state"]["cancellation"] == "failed"
    assert "已撤单" not in denied["contentCn"]
