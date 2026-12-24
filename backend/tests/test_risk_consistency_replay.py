from backend.advisory_checks import risk_capacity_issues
from backend.agents.local_runtime import (
    _is_single_cash_question,
    _is_single_spread_question,
    _verify_response_against_receipts,
)
from backend.tools.registry import calculate_cash_gap, query_treasury_spread


def test_explicit_local_risk_contradictions_and_counterexamples():
    assert risk_capacity_issues("短期限、低备用金意味着高风险承受力。")
    assert risk_capacity_issues("近期付款且流动性不足，因此一定适合最优配置。")
    for text in (
        "短期限、低备用金不代表高风险承受力。",
        "不能因期限短和备用金不足就认定风险承受能力高。",
        "期限短且备用金不足，需要降低流动性风险。",
        "投资期限较长、备用金充足时仍需评估风险偏好。",
        "短期付款且备用金不足。风险承受能力高的客户也不应忽视流动性。",
    ):
        assert not risk_capacity_issues(text)


def test_contradictory_response_falls_back_to_neutral_review():
    passed, issues, fallback = _verify_response_against_receipts(
        user_query="期限和应急金如何影响风险承受？",
        model_text="短期限 + 低备用金 = 高风险承受力。",
        receipts=[],
    )
    assert not passed and any("风险承受" in issue for issue in issues)
    assert "期限" in fallback and "备用金" in fallback
    assert "手续费" not in fallback


def test_spread_correct_claim_negative_spread_and_invalid_date():
    def make(two, ten):
        return query_treasury_spread(
            date="2001-02-03",
            request_id="risk-test",
            request_context={
                "treasuryFixture": {
                    "date": "2001-02-03",
                    "twoYearPct": two,
                    "tenYearPct": ten,
                }
            },
        )

    positive = make(3.0, 3.2)
    correct = "2001年2月3日美国10年减2年国债利差是0.2个百分点吗？"
    assert _is_single_spread_question(correct, positive, None)
    _, _, text = _verify_response_against_receipts(
        user_query=correct, model_text="", receipts=[positive]
    )
    assert not text.startswith("不是") and "0.2" in text
    negative = make(3.2, 3.0)
    question = "2001-02-03美国10年减2年国债利差是多少基点？"
    assert _is_single_spread_question(question, negative, None)
    _, _, text = _verify_response_against_receipts(
        user_query=question, model_text="", receipts=[negative]
    )
    assert "-20" in text
    assert not _is_single_spread_question(
        "2001年2月3日美国10年减2年国债利差是-0.2个百分点吗？", negative, None
    )
    assert not _is_single_spread_question(
        "2001年2月30日美国10年减2年国债利差是多少基点？", negative, None
    )


def test_cash_nonintegral_fen_and_duplicate_numbers_never_raise():
    receipt = calculate_cash_gap(
        cash_fen=10000000,
        deposit_fen=4000000,
        deposit_maturity_months=6,
        deposit_early_withdrawable=False,
        emergency_reserve_fen=2000000,
        reserve_included_in_cash=True,
        payment_fen=11000000,
        payment_months=3,
        request_id="risk-test",
    )
    template = "我有10万元现金和4万元定存，6个月后到期不能提前取，保留2万元应急金（包含在现金中）。3个月后要付11万元。还差多少？"
    assert not _is_single_cash_question(
        template.replace("10万元", "0.001元"), receipt, None
    )
    assert not _is_single_cash_question(
        template.replace("10万元现金", "10万元现金和10万元现金"), receipt, None
    )
    assert not _is_single_cash_question(
        template.replace("6个月后到期", "9" * 5000 + "个月后到期"), receipt, None
    )
