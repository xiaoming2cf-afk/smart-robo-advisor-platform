import json
import asyncio

from backend.agents import local_runtime
from backend.agents.local_runtime import (
    _model_receipt_content,
    _is_single_spread_question,
    _is_single_cash_question,
)
from backend.tools.registry import calculate_cash_gap, query_treasury_spread


def test_model_receipt_omits_only_transport_traces_and_keeps_full_audit():
    receipt = calculate_cash_gap(
        cash_fen=8000000,
        deposit_fen=6000000,
        deposit_maturity_months=4,
        emergency_reserve_fen=3000000,
        payment_fen=12000000,
        payment_months=3,
        request_id="compact-test",
    )
    audit_before = receipt.to_dict()
    compact = json.loads(_model_receipt_content(receipt))
    removed = {"callId", "requestId", "durationMs", "runId", "branchId"}
    assert compact == {k: v for k, v in audit_before.items() if k not in removed}
    assert compact["data"]["gapFen"] == 7000000
    assert compact["evidenceId"] == audit_before["evidenceId"]
    assert receipt.to_dict() == audit_before
    assert len(_model_receipt_content(receipt)) < len(
        json.dumps(audit_before, ensure_ascii=False)
    )


def test_direct_spread_is_guarded_by_question_scope_date_and_history():
    receipt = query_treasury_spread(
        date="2001-02-03",
        request_id="test",
        request_context={
            "treasuryFixture": {
                "date": "2001-02-03",
                "twoYearPct": 3.0,
                "tenYearPct": 3.2,
            },
        },
    )
    assert _is_single_spread_question(
        "2001年2月3日美国10年减2年国债利差是多少基点？", receipt, None
    )
    assert not _is_single_spread_question(
        "2001年2月4日美国10年减2年国债利差是多少基点？", receipt, None
    )
    assert not _is_single_spread_question(
        "2001年2月3日美国10年减2年国债利差是多少基点？请解释投资策略", receipt, None
    )
    assert not _is_single_spread_question(
        "2001年2月3日美国10年减2年国债利差是多少基点？",
        receipt,
        [{"role": "user", "content": "先前条件"}],
    )


def test_single_fact_uses_one_model_call_and_preserves_real_receipt(monkeypatch):
    requests = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "query_treasury_spread",
                                "arguments": {"date": "2001-02-03"},
                            }
                        }
                    ],
                },
                "done": True,
            }

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            requests.append(json)
            return Response()

    monkeypatch.setattr(local_runtime.httpx, "AsyncClient", Client)
    result = asyncio.run(
        local_runtime.run_local_model_chat(
            user_message="2001年2月3日美国10年减2年国债利差是多少基点？",
            request_context={
                "treasuryFixture": {
                    "date": "2001-02-03",
                    "twoYearPct": 3.0,
                    "tenYearPct": 3.2,
                }
            },
        )
    )
    assert len(requests) == 1
    assert result.executionMode == "validator_intercepted"
    assert "回执直出" in result.executionBadgeCn
    assert "20 个基点" in result.contentCn
    assert result.toolReceipts[0]["data"]["spreadBp"] == 20
    assert result.evidenceIds[0] in result.contentCn


def test_direct_missing_receipt_refuses_to_guess():
    receipt = query_treasury_spread(
        date="2001-02-03",
        request_id="test",
        request_context={
            "treasuryFixture": {
                "date": "2001-02-03",
                "twoYearPct": 3.0,
                "tenYearPct": None,
            },
        },
    )
    query = "2001年2月3日美国10年减2年国债利差是2个百分点吗？"
    assert _is_single_spread_question(query, receipt, None)
    _, _, text = local_runtime._verify_response_against_receipts(
        user_query=query, model_text="", receipts=[receipt]
    )
    assert "无法判定" in text and "10年" in text
    assert "不是" not in text.splitlines()[0]


def test_cash_direct_requires_exact_facts_and_single_question():
    receipt = calculate_cash_gap(
        cash_fen=10000000,
        deposit_fen=4000000,
        deposit_maturity_months=6,
        deposit_early_withdrawable=False,
        emergency_reserve_fen=2000000,
        reserve_included_in_cash=True,
        payment_fen=11000000,
        payment_months=3,
        request_id="guard-test",
    )
    first = "我有10万元现金和4万元定存，6个月后到期不能提前取，保留2万元应急金（包含在现金中）。3个月后要付11万元。还差多少？"
    second = "现金10万元，定存4万元6个月后到期不可提前支取，应急金2万元含在现金内，3个月后支付11万元。缺口是多少？"
    assert _is_single_cash_question(first, receipt, None)
    assert _is_single_cash_question(second, receipt, None)
    for query in (
        first + "请给投资建议。",
        first.replace("11万元", "12万元"),
        first.replace("3个月后要付", "将来要付"),
        first.replace("包含在现金中", "另存"),
        first.replace("还差多少", "还差多少以及如何赎回"),
    ):
        assert not _is_single_cash_question(query, receipt, None)
    assert not _is_single_cash_question(
        first, receipt, [{"role": "user", "content": "先前计划"}]
    )


def test_spread_question_variants_and_multi_intent_rejection():
    receipt = query_treasury_spread(
        date="2001-02-03",
        request_id="test",
        request_context={
            "treasuryFixture": {
                "date": "2001-02-03",
                "twoYearPct": 3.0,
                "tenYearPct": 3.2,
            }
        },
    )
    for query in (
        "请查询2001-02-03的美国10年期国债收益率减2年期国债收益率的利差是多少基点？",
        "2001/2/3美国国债10年期减2年期利差是多少bp？",
    ):
        assert _is_single_spread_question(query, receipt, None)
    for query in (
        "2001-02-03美国10年减2年国债利差是多少基点？并解释原因",
        "2001-02-04美国10年减2年国债利差是多少基点？",
    ):
        assert not _is_single_spread_question(query, receipt, None)


def test_cash_single_question_returns_verified_receipt_without_second_model_turn(
    monkeypatch,
):
    requests = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calculate_cash_gap",
                                "arguments": {
                                    "cash_fen": 10000000,
                                    "deposit_fen": 4000000,
                                    "deposit_maturity_months": 6,
                                    "deposit_early_withdrawable": False,
                                    "emergency_reserve_fen": 2000000,
                                    "reserve_included_in_cash": True,
                                    "payment_fen": 11000000,
                                    "payment_months": 3,
                                },
                            }
                        }
                    ],
                },
                "done": True,
            }

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            requests.append(json)
            return Response()

    monkeypatch.setattr(local_runtime.httpx, "AsyncClient", Client)
    query = "我有10万元现金和4万元定存，6个月后到期不能提前取，保留2万元应急金（包含在现金中）。3个月后要付11万元。还差多少？"
    result = asyncio.run(local_runtime.run_local_model_chat(user_message=query))
    assert len(requests) == 1
    assert "回执直出" in result.executionBadgeCn
    assert result.toolReceipts[0]["data"]["gapFen"] == 3000000
    assert "3 万元" in result.contentCn and "13-10=3" in result.contentCn
