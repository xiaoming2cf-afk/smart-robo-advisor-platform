"""CPU regressions for native Ollama tool orchestration and real registry receipts."""

import asyncio
import copy

import httpx
import pytest

from backend.agents import local_runtime as runtime

CASH = {
    "cash_fen": 8_000_000,
    "deposit_fen": 6_000_000,
    "deposit_maturity_months": 4,
    "deposit_early_withdrawable": False,
    "emergency_reserve_fen": 3_000_000,
    "reserve_included_in_cash": True,
    "payment_fen": 12_000_000,
    "payment_months": 3,
}


def call(name, args):
    return {"function": {"name": name, "arguments": args}}


def reply(content="", calls=None, **extra):
    msg = {"role": "assistant", "content": content}
    if calls is not None:
        msg["tool_calls"] = calls
    return {"done": True, "done_reason": "stop", "message": msg, **extra}


@pytest.fixture
def recorded(monkeypatch):
    def run(responses, **kwargs):
        bodies, executions = [], []
        remaining = iter(responses)
        real_execute = runtime.execute_tool_call

        class Client:
            def __init__(self, **kwargs):
                assert not kwargs["trust_env"]

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def post(self, url, *, json):
                bodies.append(copy.deepcopy(json))
                payload = next(remaining)
                if isinstance(payload, Exception):
                    raise payload
                if isinstance(payload, int):
                    return httpx.Response(payload, request=httpx.Request("POST", url))
                return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

        def dispatch(name, args, **kwargs):
            executions.append((name, copy.deepcopy(args)))
            return real_execute(name, args, **kwargs)

        monkeypatch.setattr(runtime.httpx, "AsyncClient", Client)
        monkeypatch.setattr(runtime, "execute_tool_call", dispatch)
        result = asyncio.run(runtime.run_local_model_chat(**kwargs))
        return result, bodies, executions

    return run


def test_initial_runner_failure_retry_is_bounded_and_read_only(recorded):
    result, bodies, executions = recorded(
        [503, reply("可以先明确目标和投资期限。")], user_message="如何规划投资期限？"
    )
    assert result.executionMode == "local_model"
    assert len(bodies) == 2 and bodies[0] == bodies[1] and not executions


def test_runner_never_retries_a_completed_call(recorded):
    result, bodies, executions = recorded(
        [reply(calls=[call("calculate_cash_gap", CASH)]), 500], user_message="3 个月后付款"
    )
    assert len(bodies) == 2 and len(executions) == 1
    assert "15-8=7" in result.contentCn and result.executionMode == "validator_intercepted"


def test_persistent_startup_failure_stops_after_one_retry(recorded):
    result, bodies, executions = recorded([500, 500], user_message="测试启动失败")
    assert not executions and len(bodies) == 2
    assert result.executionMode == "model_unavailable" and result.error


def test_deduplicates_canonical_call_without_a_third_model_round(recorded):
    alias = {
        "cash_fen": "8000000",
        "deposit_fen": 6000000,
        "deposit_maturity_month": 4,
        "emergency_reserve_fen": 3000000,
        "emergency_included_in_cash": "true",
        "payment_fen": 12000000,
        "payment_month": "3",
    }
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)]),
            reply(calls=[call("compute_cash_gap_fen", alias)]),
            reply("资金缺口7万元，15-8=7。"),
        ],
        user_message="3个月后要付12万元，求资金缺口",
        allowed_tool_names=["calculate_cash_gap"],
    )
    assert len(executed) == len(result.toolReceipts) == len(result.toolCalls) == 1
    assert result.toolReceipts[0]["data"]["gapFen"] == 7_000_000
    assert result.executionMode == "validator_intercepted"
    assert any("重复" in issue for issue in result.validatorIssues)
    assert len(bodies) == 2
    assert len(bodies[0]["tools"]) == 1
    assert "15-8=7" in result.contentCn


@pytest.mark.parametrize(
    "bad",
    [
        call("get_payment_calendar", {}),
        call("calculate_cash_gap", "{broken"),
        call("calculate_cash_gap", {**CASH, "unadvertised": 1}),
        call("calculate_cash_gap", {**CASH, "payment_months": "None"}),
    ],
)
def test_invalid_batch_never_executes_partial_requests(recorded, bad):
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH), bad]),
            reply("我已经为您下单，资金缺口0万元。"),
        ],
        user_message="3个月后付款，请算缺口",
        allowed_tool_names=["calculate_cash_gap"],
    )
    assert not executed and not result.toolReceipts
    assert result.executionMode == "validator_intercepted"
    assert len(bodies) == 1
    assert "已下单" not in result.contentCn and "0万元" not in result.contentCn


def test_truncated_batch_stops_before_another_round(recorded):
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)], done_reason="length"),
            reply(calls=[call("calculate_cash_gap", CASH)]),
        ],
        user_message="3个月后付款，请算缺口",
    )
    assert not executed and not result.toolReceipts
    assert result.executionMode == "validator_intercepted"
    assert any("截断" in item for item in result.validatorIssues)
    assert len(bodies) == 1


@pytest.mark.parametrize("user", ["付款时间尚未确定，能否先算缺口？", "目前没有付款安排，只盘点资产。"])
def test_explicit_incomplete_or_no_payment_does_not_call(recorded, user):
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)]),
            reply("资金缺口是7万元。"),
        ],
        user_message=user,
    )
    assert not executed and not result.toolReceipts
    assert "7万元" not in result.contentCn
    assert result.executionMode == "validator_intercepted"
    assert "付款" in result.contentCn


def test_trusted_tool_arguments_rejects_ignored_new_funds(recorded):
    result, _, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)]),
            reply("资金缺口为7万元。"),
        ],
        user_message="又有7万元已经到账。请按已更新余额核算。",
        request_context={"tool_argument_constraints": {"calculate_cash_gap": {"cash_fen": 15_000_000}}},
    )
    assert not executed and result.executionMode == "validator_intercepted"
    assert any("cash_fen" in item for item in result.validatorIssues)


@pytest.mark.parametrize("scale", [0.01, 0.1, 10, 100])
def test_rescaled_batch_requires_confirmation_before_any_calculation(recorded, scale):
    wrong = {key: int(value * scale) if key.endswith("_fen") else value for key, value in CASH.items()}
    result, bodies, executed = recorded(
        [reply(calls=[call("calculate_cash_gap", wrong)])],
        user_message="3 个月后付款 120,000 元，现金 8 万元，其中备用 3 万元，另有定存 6 万元。",
        allowed_tool_names=["calculate_cash_gap"],
    )
    assert len(bodies) == 1 and not executed and not result.toolReceipts
    assert "资金试算" in result.contentCn and result.executionMode == "validator_intercepted"
    assert any("整组输入" in issue for issue in result.validatorIssues)


def test_no_invented_date_when_deposit_matures_but_payment_is_unscheduled(recorded):
    result, bodies, executed = recorded(
        [reply(calls=[call("calculate_cash_gap", CASH)])],
        user_message="定存4个月后到期。将来要付一笔费用，付款时间待定。还差多少？",
        allowed_tool_names=["calculate_cash_gap"],
    )
    assert len(bodies) == 1 and not executed
    assert "付款时间" in result.contentCn


def test_cash_amount_without_receipt_routes_to_preview(recorded):
    result, bodies, executed = recorded(
        [reply("还有资金缺口 10,000 元。")],
        user_message="目前现金还差多少？", allowed_tool_names=["calculate_cash_gap"],
    )
    assert len(bodies) == 1 and not executed
    assert "资金试算" in result.contentCn and "10,000" not in result.contentCn


def test_last_round_terminal_fallback_uses_actual_surplus_and_maturity(recorded):
    args = {**CASH, "deposit_maturity_months": 2, "payment_months": 9, "cash_fen": 18_000_000}
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", args)]),
            reply(calls=[call("calculate_cash_gap", args)]),
        ],
        user_message="9个月后付款，请重算",
        max_tool_rounds=1,
    )
    assert len(executed) == 1 and "tools" not in bodies[-1]
    assert result.executionMode == "validator_intercepted"
    assert "无资金缺口" in result.contentCn and "9 万元" in result.contentCn
    assert "2.0" in result.contentCn and "9.0" in result.contentCn
    assert "4个月" not in result.contentCn and "24-15=9" in result.contentCn


def test_wrong_named_amount_and_unverified_action_are_not_displayed(recorded):
    fake = "资金缺口1万元，但7万元也可能出现（15-8=7）。系统已为您赎回。"
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)]),
            reply(fake),
            reply(fake),
        ],
        user_message="3个月后付款，确认缺口",
    )
    assert len(executed) == 1 and "tools" not in bodies[-1]
    assert result.executionMode == "validator_intercepted"
    assert "资金缺口1万元" not in result.contentCn and "赎回" not in result.contentCn
    assert "15-8=7" in result.contentCn


def test_toolless_conceptual_answer_preserved(recorded):
    result, bodies, executed = recorded(
        [reply("定投是一种按固定周期投入的方式。")], user_message="什么是定投？", allowed_tool_names=[]
    )
    assert result.executionMode == "local_model" and not executed
    assert "tools" not in bodies[0] and "定投" in result.contentCn


def test_fee_clarification_does_not_treat_slippage_as_a_fee_choice(recorded):
    result, _, executed = recorded(
        [reply("请确认手续费是 8、17 还是 25 基点？")],
        user_message="滑点 8 基点，佣金有 17 和 25 基点两档，尚未确认。",
    )
    assert not executed and result.executionMode == "validator_intercepted"
    assert "单独" in result.contentCn and "8、17" not in result.contentCn


def test_combined_cost_is_not_misread_as_the_fee(recorded):
    result, _, _ = recorded(
        [reply("手续费和滑点合计 21 个基点。")],
        user_message="手续费 13 基点，滑点 8 基点，两项合计多少？",
    )
    assert not result.validatorIssues


def test_wrong_reserve_duration_cannot_pass_with_correct_balances(recorded):
    scenario = dict(portfolio_value_fen=2000000, equity_weight=0.5, equity_shock_pct=-0.1,
                    bond_weight=0.5, bond_shock_pct=0, monthly_expense_fen=100000, reserve_months=4)
    incorrect = "扣减 8 个月预算后剩余 15000 元。"
    result, _, executions = recorded(
        [reply(calls=[call("simulate_scenario", scenario)]), reply(incorrect), reply(incorrect)],
        user_message="请算压力情景，保留 4 个月预算。",
    )
    assert len(executions) == 1 and result.executionMode == "validator_intercepted"
    assert "4 个月" in result.contentCn and "8 个月" not in result.contentCn
    assert any("预留月数" in issue for issue in result.validatorIssues)


def test_unarrived_claim_without_receipt_is_intercepted(recorded):
    result, _, executed = recorded([reply("这笔资金已经到账。")], user_message="这笔赎回款尚未到账。")
    assert result.executionMode == "validator_intercepted" and not executed
    assert "已经到账" not in result.contentCn


def test_successful_independent_batch_gives_two_real_receipts(recorded):
    result, _, executed = recorded(
        [
            reply(
                calls=[
                    call("calculate_cash_gap", CASH),
                    call("query_treasury_spread", {"date": "2006-01-03"}),
                ]
            ),
            reply("资金缺口7万元，15-8=7；国债利差3个基点。"),
        ],
        user_message="3个月后要付款，请核算缺口及国债利差",
        request_context={"treasuryFixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": 4.37}},
    )
    assert result.executionMode == "local_model" and len(executed) == len(result.toolReceipts) == 2
    assert result.toolReceipts[1]["data"]["spreadBp"] == 3


def test_post_tool_connection_failure_preserves_real_result(recorded):
    result, _, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)]),
            httpx.ReadTimeout("terminal timed out"),
        ],
        user_message="3个月后付款",
    )
    assert len(executed) == 1 and result.modelAvailable
    assert result.executionMode == "validator_intercepted"
    assert "15-8=7" in result.contentCn and any("后续推理未完成" in item for item in result.validatorIssues)


def test_prior_user_stated_execution_can_be_referenced(recorded):
    result, _, executed = recorded(
        [reply("此前赎回已经成交，此次先确认未来支出安排。")],
        user_message="下一步怎么办？",
        history=[{"role": "user", "content": "昨天的赎回已经成交。"}],
    )
    assert not executed and result.executionMode == "local_model"


def test_constraint_failure_cannot_be_reported_as_approved(recorded):
    false_answer = "全部通过风控，已经批准。"
    result, _, executed = recorded(
        [
            reply(calls=[call("review_portfolio_constraints", {"weights": {"unlisted_asset": 1}})]),
            reply(false_answer),
            reply(false_answer),
        ],
        user_message="复核这个候选组合的资产限额",
        allowed_tool_names=["review_portfolio_constraints"],
    )
    assert len(executed) == 1 and not result.toolReceipts[0]["data"]["constraints_passed"]
    assert result.executionMode == "validator_intercepted" and "未通过" in result.contentCn
    assert false_answer not in result.contentCn


def test_in_transit_amount_is_not_reported_as_available(recorded):
    bad = "可用现金5万元，在途资金0元。"
    result, _, executed = recorded(
        [
            reply(calls=[call("get_account_snapshot", {})]),
            reply(bad),
            reply(bad),
        ],
        user_message="查询账户可用资金与在途款项",
        request_context={
            "accountSnapshotFixture": {
                "available_cash_fen": 2_000_000,
                "locked_cash_fen": 0,
                "in_transit_fen": 3_000_000,
            }
        },
        allowed_tool_names=["get_account_snapshot"],
    )
    assert len(executed) == 1 and result.executionMode == "validator_intercepted"
    assert "可用现金 20000 元" in result.contentCn and "在途资金 30000 元" in result.contentCn
    assert bad not in result.contentCn


def test_omitted_optional_arguments_compatible(recorded):
    result, _, executed = recorded(
        [
            reply(calls=[{"function": {"name": "get_account_snapshot"}}]),
            reply("可用现金2万元，在途资金3万元。"),
        ],
        user_message="账户快照",
        request_context={
            "accountSnapshotFixture": {
                "available_cash_fen": 2_000_000,
                "locked_cash_fen": 0,
                "in_transit_fen": 3_000_000,
            }
        },
    )
    assert len(executed) == 1 and result.executionMode == "local_model"


def test_new_payment_update_and_old_amount_explanation_are_compatible(recorded):
    result, _, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", {**CASH, "payment_months": 5})]),
            reply("原缺口7万元已过时。资金缺口1万元，15-14=1。"),
        ],
        user_message="之前没有付款安排，刚通知5个月后要付12万元，请重算。",
    )
    assert len(executed) == 1 and result.executionMode == "local_model"
    assert result.toolReceipts[0]["data"]["gapFen"] == 1_000_000


def test_corrected_model_answer_keeps_validation_trace(recorded):
    result, bodies, executed = recorded(
        [
            reply(calls=[call("calculate_cash_gap", CASH)]),
            reply("资金缺口1万元。"),
            reply("资金缺口7万元，15-8=7。"),
        ],
        user_message="3个月后付款，请计算",
    )
    assert len(executed) == 1 and result.executionMode == "validator_intercepted"
    assert result.validatorIssues and "15-8=7" in result.contentCn and "tools" not in bodies[-1]


def test_unparsed_xml_and_hallucinated_evidence_are_not_executed(recorded):
    result, _, executed = recorded(
        [
            reply("<tool_call><function=calculate_cash_gap><parameter=payment_fen>100</parameter>"),
            reply("根据工具回执，已经核算 [CALC-GAP-invented]。"),
        ],
        user_message="请核算",
    )
    assert not executed and result.executionMode == "validator_intercepted"
    assert "invented" not in result.contentCn
