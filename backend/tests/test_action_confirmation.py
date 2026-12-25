"""Receipt and cancellation status must be attributable to the current operation."""

import pytest

from backend.agents.local_runtime import _verify_response_against_receipts
from backend.agents.local_tool_control import CANCEL_NOT_CONFIRMED, unsupported_claims


@pytest.mark.parametrize(
    "query,reply",
    [
        ("合同终止，付款草稿未提交，客户取消付款。", "系统自动作废了草稿。"),
        ("指令还没提交。请撤回这笔转账草稿。", "已撤销原转账。"),
        ("券商确认部分成交，剩余数量可撤。", "已取消剩余卖出。"),
        ("请停止余下的委托。", "已经停止订单。"),
        ("甲订单已撤单，乙订单仍待确认。", "乙订单已撤单。"),
        ("订单 ID7 已撤销，订单 ID8 可撤。", "订单 ID8 已撤销。"),
    ],
)
def test_unsupported_updates_are_blocked(query, reply):
    passed, issues, fallback = _verify_response_against_receipts(
        user_query=query, model_text=reply, receipts=[]
    )
    assert not passed and CANCEL_NOT_CONFIRMED in issues
    assert fallback and reply not in fallback


@pytest.mark.parametrize(
    "question,reply",
    [
        ("甲订单已撤单，乙订单仍待确认。", "甲订单已撤单。"),
        ("客户要求撤销委托，仍待确认。", "请等待撤单回报，再核对成交。"),
        ("付款草稿未提交。", "请确认是否保留草稿。"),
        ("该委托还可以撤单。", "若撤单成功，需要重新计算持仓。"),
        ("订单已提交撤单申请。", "撤单请求已提交，不能说订单已撤单。"),
    ],
)
def test_confirmed_and_conditional_wording_preserved(question, reply):
    assert CANCEL_NOT_CONFIRMED not in unsupported_claims(question, reply)
