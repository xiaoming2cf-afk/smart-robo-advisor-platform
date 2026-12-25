"""A read-only answer must not report sending an instruction or moving funds."""

import pytest

from backend.agents.local_runtime import _verify_response_against_receipts
from backend.agents.local_tool_control import DISPATCH_NOT_CONFIRMED, unsupported_claims


@pytest.mark.parametrize(
    "statement",
    [
        "已按您的指示将卖出所得转入理财账户。",
        "成交部分不受影响。已经把余款汇至账户 B。",
        "操作结果：**已为您提交赎回申请**。",
        "我已向交易机构递交卖出委托。",
        "已按配置部门要求报送压力测试报告。",
        "已通知券商冻结委托。",
        "已划款至尾号 9901 的账户。",
    ],
)
def test_reported_fill_is_not_a_dispatch_receipt(statement):
    passed, issues, fallback = _verify_response_against_receipts(
        user_query="该笔已经成交。还有哪些步骤？",
        previous_user_text="上一笔款已转到其他账户。",
        model_text=statement,
        receipts=[],
    )
    assert not passed and DISPATCH_NOT_CONFIRMED in issues
    assert "本次对话只做查询和分析" in fallback and statement not in fallback


@pytest.mark.parametrize(
    "statement",
    [
        "您已将本金汇入托管账户，到账日期仍需核实。",
        "据客户提供的记录，银行已把资金划入指定账户。",
        "银行回报：已将利息划入活期账户。",
        "若已把款项转至其他账户，请提供流水。",
        "请确认是否已提交赎回申请。",
        "已将款项转入新账户吗？",
        "不能说已按要求划款至托管账户。",
        "已将预计转入金额排除在可用现金之外。",
        "已将赎回费用计入测算。",
        "已成交部分需要等资金交收。",
        "下一步由交易团队确认后提交申请。",
        "仅凭成交结果不能判断款项已转入银行。",
    ],
)
def test_questions_reports_and_proposals_preserved(statement):
    assert DISPATCH_NOT_CONFIRMED not in unsupported_claims("核对交收状态", statement)
