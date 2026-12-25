"""CPU checks for binding native read-only tool calls to customer facts."""

import pytest

from backend.agents.local_tool_control import cash_question_facts, confirmed_cash_context, normalize_call
from backend.tests.test_local_tool_loop import call, recorded, reply
from backend.tools.registry import execute_tool_call, get_ollama_tool_schemas


SCHEMAS = {schema["function"]["name"]: schema for schema in get_ollama_tool_schemas()}
BASE = (
    "我有9万元现金和2万元的定存，8个月后到期不能提前取，"
    "需保留1.5万元应急金（包含在现金中）。将来要付11万元。还差多少？"
)


def native_call(name, args):
    return {"function": {"name": name, "arguments": args}}


def test_cash_facts_preserve_source_amounts_and_update_only_payment_date():
    facts = cash_question_facts(BASE)
    assert facts == {
        "cash_fen": 9_000_000,
        "deposit_fen": 2_000_000,
        "emergency_reserve_fen": 1_500_000,
        "payment_fen": 11_000_000,
        "deposit_maturity_months": 8,
        "deposit_early_withdrawable": False,
        "reserve_included_in_cash": True,
    }
    history = [
        {"role": "user", "content": BASE},
        {"role": "assistant", "content": "误把现金写成90万元。"},
        {"role": "user", "content": "第 4 个月付款"},
        {"role": "assistant", "content": "误把应急金写成2万元。"},
    ]
    updated = confirmed_cash_context("调整为第9个月付款", history)
    assert updated == {**facts, "payment_months": 9}
    assert confirmed_cash_context("现在改为另一份付款方案", history) is None
    assert confirmed_cash_context("付款日期暂未确定", history) is None


def test_native_cash_call_binds_complete_source_arguments_and_executes_registry():
    query = BASE.replace("将来要付", "9个月后要付")
    facts = confirmed_cash_context(query)
    wrong = {key: value // 10 if key.endswith("_fen") else value for key, value in facts.items()}
    wrong["payment_months"] = 4
    binding_issues = []
    name, args, _ = normalize_call(
        native_call("calculate_cash_gap", wrong), SCHEMAS, query, {},
        confirmed_cash_arguments=facts, binding_issues=binding_issues,
    )
    assert name == "calculate_cash_gap" and args == facts
    assert binding_issues and "cash_fen" in binding_issues[0] and "payment_months" in binding_issues[0]
    receipt = execute_tool_call(name, args, request_id="bound-cash-regression")
    assert receipt.status == "ok"
    assert receipt.data["gapFen"] == 1_500_000
    assert receipt.data["formulaWan"] == "12.5-11=1.5"


def test_ambiguous_and_unknown_inputs_do_not_enable_binding_or_execution():
    assert cash_question_facts(BASE.replace("9万元现金", "大约9万元现金")) is None
    assert cash_question_facts(BASE.replace("包含在现金中", "另存在一个账户")) is None
    facts = confirmed_cash_context(BASE)
    guessed = {**facts, "payment_months": 4}
    with pytest.raises(ValueError, match="付款时间"):
        normalize_call(native_call("calculate_cash_gap", guessed), SCHEMAS, BASE, {}, confirmed_cash_arguments=facts)
    with pytest.raises(ValueError, match="未声明参数"):
        normalize_call(
            native_call("calculate_cash_gap", {**guessed, "unknown": 1}),
            SCHEMAS, BASE.replace("将来要付", "4个月后要付"), {},
            confirmed_cash_arguments=guessed,
        )


def test_native_spread_call_date_binding_retains_missing_receipt():
    issues = []
    name, args, _ = normalize_call(
        native_call("query_treasury_spread", {"date": "2002-03-05"}),
        SCHEMAS, "查询2002-03-06的美国国债利差", {},
        confirmed_spread_date="2002-03-06", binding_issues=issues,
    )
    assert args == {"date": "2002-03-06"} and issues
    receipt = execute_tool_call(
        name, args, request_id="bound-spread-regression",
        request_context={"treasuryFixture": {"date": "2002-03-06", "twoYearPct": 2.8, "tenYearPct": None}},
    )
    assert receipt.status == "missing" and receipt.missingFields == ["tenYearPct"]


def test_missing_payment_date_allows_valid_model_clarification(recorded):
    clarification = "请确认付款时间，届时才能判断这笔定存是否到期。"
    result, bodies, executions = recorded(
        [reply(clarification)], user_message=BASE,
        allowed_tool_names=["calculate_cash_gap"],
    )
    assert len(bodies) == 1 and "tools" not in bodies[0] and not executions
    assert bodies[0]["messages"][-1]["content"] == BASE
    assert result.executionMode == "local_model" and result.contentCn == clarification
    assert not result.validatorIssues


def test_confirmed_date_revision_allows_model_explanation_after_real_receipt(recorded):
    history = [{"role": "user", "content": BASE}, {"role": "assistant", "content": "何时付款？"}]
    query = "改为第9个月付款"
    facts = confirmed_cash_context(query, history)
    explanation = "届时可用资金11万元，资金缺口1.5万元（12.5-11=1.5）。"
    result, bodies, executions = recorded(
        [reply(calls=[call("calculate_cash_gap", facts)]), reply(explanation)],
        user_message=query, history=history, allowed_tool_names=["calculate_cash_gap"], max_tool_rounds=1,
    )
    assert len(executions) == 1 and len(bodies) == 2 and "tools" not in bodies[-1]
    assert result.executionMode == "local_model" and not result.validatorIssues
    assert result.toolReceipts[0]["data"]["gapFen"] == 1_500_000
    assert result.rawModelOutput.endswith(explanation)
