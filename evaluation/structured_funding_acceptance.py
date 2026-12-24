"""In-process acceptance of the structured fundingPlan chat branch; no network or model."""

from copy import deepcopy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from backend.main import app

CLIENT = TestClient(app)
BASE = {
    "cashFen": 8000000,
    "reserveFen": 3000000,
    "paymentFen": 12000000,
    "paymentMonths": 3,
    "depositFen": 6000000,
    "depositMonths": 4,
    "fundFen": 10000000,
    "feeBps": 10,
}


def make(**kw):
    plan = deepcopy(BASE)
    plan.update(kw)
    return plan


SCENARIOS = [
    (
        "H1",
        make(),
        {
            "status": "redeem",
            "availableFen": 8000000,
            "gapFen": 7000000,
            "depositCountedFen": 0,
            "grossFen": 7007007,
            "feeFen": 7007,
            "netFen": 7000000,
            "remainingGapFen": 0,
        },
    ),
    (
        "H2",
        make(paymentMonths=5),
        {
            "status": "redeem",
            "availableFen": 14000000,
            "gapFen": 1000000,
            "depositCountedFen": 6000000,
            "grossFen": 1001001,
            "feeFen": 1001,
            "netFen": 1000000,
            "remainingGapFen": 0,
        },
    ),
    (
        "H4",
        make(paymentFen=20000000),
        {
            "status": "shortfall",
            "availableFen": 8000000,
            "gapFen": 15000000,
            "depositCountedFen": 0,
            "grossFen": 10000000,
            "feeFen": 10000,
            "netFen": 9990000,
            "remainingGapFen": 5010000,
        },
    ),
    (
        "H5",
        make(paymentMonths=5, previousPlan="proposed"),
        {
            "status": "redeem",
            "gapFen": 1000000,
            "superseded": True,
            "previousPlan": "proposed",
        },
    ),
    (
        "H6_credit_separate",
        make(
            paymentMonths=5,
            previousPlan="credited",
            creditedFen=7000000,
            creditIncluded=False,
        ),
        {
            "status": "covered",
            "availableFen": 21000000,
            "gapFen": 0,
            "surplusFen": 6000000,
            "depositCountedFen": 6000000,
        },
    ),
    (
        "H6_credit_included",
        make(
            cashFen=15000000,
            paymentMonths=5,
            previousPlan="credited",
            creditedFen=7000000,
            creditIncluded=True,
        ),
        {
            "status": "covered",
            "availableFen": 21000000,
            "gapFen": 0,
            "surplusFen": 6000000,
        },
    ),
    (
        "DEV",
        {
            "cashFen": 38000000,
            "reserveFen": 7000000,
            "paymentFen": 67000000,
            "paymentMonths": 9,
            "depositFen": 36000000,
            "depositMonths": 10,
        },
        {
            "status": "needs_info",
            "gapFen": 36000000,
            "availableFen": 38000000,
            "depositCountedFen": 0,
        },
    ),
    (
        "no_payment",
        {"cashFen": 8000000, "reserveFen": 3000000, "paymentFen": 0},
        {
            "status": "no_payment",
            "availableFen": None,
            "gapFen": 0,
            "surplusFen": None,
            "depositCountedFen": None,
            "grossFen": 0,
            "feeFen": 0,
            "netFen": 0,
        },
    ),
    ("pending", make(previousPlan="pending"), {"status": "pending", "gapFen": 7000000}),
    (
        "no_fund",
        {
            "cashFen": 8000000,
            "reserveFen": 3000000,
            "paymentFen": 12000000,
            "paymentMonths": 3,
        },
        {"status": "needs_info", "gapFen": 7000000},
    ),
    (
        "fee_missing",
        {
            "cashFen": 8000000,
            "reserveFen": 3000000,
            "paymentFen": 12000000,
            "paymentMonths": 3,
            "fundFen": 10000000,
        },
        {"status": "needs_info", "gapFen": 7000000},
    ),
    (
        "zero_fee",
        make(feeBps=0),
        {
            "status": "redeem",
            "gapFen": 7000000,
            "grossFen": 7000000,
            "feeFen": 0,
            "netFen": 7000000,
        },
    ),
    (
        "reserve_external",
        make(reserveIncluded=False),
        {"status": "redeem", "gapFen": 4000000},
    ),
    (
        "fully_covered_exact",
        {"cashFen": 1200, "reserveFen": 200, "paymentFen": 1000, "paymentMonths": 0},
        {"status": "covered", "gapFen": 0, "surplusFen": 0, "grossFen": 0},
    ),
    (
        "zero_fund_shortfall",
        {
            "cashFen": 0,
            "reserveFen": 0,
            "paymentFen": 101,
            "paymentMonths": 0,
            "fundFen": 0,
        },
        {"status": "shortfall", "gapFen": 101, "remainingGapFen": 101, "grossFen": 0},
    ),
    (
        "one_fen_rounding",
        {
            "cashFen": 0,
            "reserveFen": 0,
            "paymentFen": 1,
            "paymentMonths": 0,
            "fundFen": 1,
            "feeBps": 10,
        },
        {
            "status": "redeem",
            "gapFen": 1,
            "grossFen": 1,
            "feeFen": 0,
            "netFen": 1,
            "remainingGapFen": 0,
        },
    ),
]
# 422 is checked through the public endpoint, not by calling internal calculators.
INVALID = [
    ("missing_cash", {"reserveFen": 0, "paymentFen": 0}),
    ("missing_payment_month", {"cashFen": 100, "reserveFen": 0, "paymentFen": 100}),
    (
        "missing_deposit_month",
        {
            "cashFen": 100,
            "reserveFen": 0,
            "paymentFen": 100,
            "paymentMonths": 1,
            "depositFen": 10,
        },
    ),
    ("fee_outside", make(feeBps=10000)),
    ("negative_amount", make(paymentFen=-1)),
    ("fractional_fen", make(cashFen=1.5)),
    ("credit_amount_missing", make(previousPlan="credited", creditIncluded=False)),
    ("credit_inclusion_missing", make(previousPlan="credited", creditedFen=100)),
    (
        "credit_in_inactive_state",
        make(previousPlan="none", creditedFen=100, creditIncluded=False),
    ),
    (
        "payment_month_without_payment",
        {"cashFen": 100, "reserveFen": 0, "paymentFen": 0, "paymentMonths": 1},
    ),
]


def main():
    results = []
    for name, plan, expected in SCENARIOS:
        try:
            response = CLIENT.post("/api/agents/chat", json={"fundingPlan": plan})
            issues = []
            if response.status_code != 200:
                issues.append(f"http={response.status_code} expected=200")
            else:
                body = response.json()
                result = body.get("fundingResult", {})
                for key, value in expected.items():
                    if key not in result or result[key] != value:
                        issues.append(
                            f'{key}: expected={value!r} got={result.get(key,"<missing>")!r}'
                        )
                for key, value in [("executionMode", "rules"), ("actions", [])]:
                    if body.get(key) != value:
                        issues.append(
                            f"{key}: expected={value!r} got={body.get(key)!r}"
                        )
                if result.get("mutated") is not False:
                    issues.append("mutated must be false")
                if name == "pending" and (
                    result.get("grossFen") not in (0, None)
                    or result.get("netFen") not in (0, None)
                ):
                    issues.append("pending plan must not propose repeat redemption")
                receipts = body.get("toolReceipts")
                if not isinstance(receipts, list):
                    issues.append("toolReceipts missing or not a list")
                else:
                    counts = {
                        tool: sum(r.get("toolName") == tool for r in receipts)
                        for tool in (
                            "calculate_cash_gap",
                            "estimate_redemption",
                            "preview_trade_cost",
                        )
                    }
                    if name == "no_payment" and receipts:
                        issues.append("no-payment case must not invoke tools")
                    if name != "no_payment" and counts["calculate_cash_gap"] != 1:
                        issues.append(
                            f'cash-gap receipt count={counts["calculate_cash_gap"]}, expected=1'
                        )
                    for receipt in receipts:
                        if receipt.get("status") != "ok":
                            issues.append("tool receipt was not successful")
                        data = receipt.get("data") or {}
                        if receipt.get("toolName") == "calculate_cash_gap" and data.get(
                            "gapFen"
                        ) != result.get("gapFen"):
                            issues.append("gap result differs from cash tool receipt")
                        if (
                            receipt.get("toolName") == "estimate_redemption"
                            and result.get("status") == "redeem"
                        ):
                            if data.get("gross_fen") != result.get(
                                "grossFen"
                            ) or data.get("fee_fen") != result.get("feeFen"):
                                issues.append(
                                    "redemption result differs from tool receipt"
                                )
                    if (
                        result.get("status") == "redeem"
                        and counts["estimate_redemption"] + counts["preview_trade_cost"]
                        != 1
                    ):
                        issues.append(
                            "redeem requires one redemption or capped-cost receipt"
                        )
                    for receipt in receipts:
                        if receipt.get("toolName") == "preview_trade_cost":
                            data = receipt.get("data") or {}
                            if data.get("estimated_cost_fen") != result.get(
                                "feeFen"
                            ) or data.get("notional_fen") != result.get("grossFen"):
                                issues.append(
                                    "capped redemption fee or gross differs from tool receipt"
                                )
                    if name == "pending" and (
                        counts["estimate_redemption"] or counts["preview_trade_cost"]
                    ):
                        issues.append("pending must not calculate a second redemption")
                prose = (
                    str(body.get("summaryCn") or "")
                    + " "
                    + str(body.get("contentCn") or "")
                )
                if not prose.strip():
                    issues.append("missing user-facing explanation")
                if name == "no_payment" and "风险" not in prose:
                    issues.append("no-payment explanation omits risk consideration")
                if name == "H5" and not any(
                    word in prose for word in ("废止", "作废", "失效", "撤销")
                ):
                    issues.append("updated plan explanation omits superseded old plan")
                if name == "pending" and not (
                    any(word in prose for word in ("在途", "清算", "到账"))
                    and any(word in prose for word in ("不", "禁止", "勿", "避免"))
                ):
                    issues.append("pending explanation omits no-repeat condition")
            results.append({"case": name, "passed": not issues, "issues": issues})
        except Exception as exc:
            results.append({"case": name, "passed": False, "issues": [repr(exc)]})
    for name, plan in INVALID:
        try:
            response = CLIENT.post("/api/agents/chat", json={"fundingPlan": plan})
            results.append(
                {
                    "case": name,
                    "passed": response.status_code == 422,
                    "issues": (
                        []
                        if response.status_code == 422
                        else [f"http={response.status_code} expected=422"]
                    ),
                }
            )
        except Exception as exc:
            results.append({"case": name, "passed": False, "issues": [repr(exc)]})
    print(
        json.dumps(
            {
                "passed": sum(x["passed"] for x in results),
                "total": len(results),
                "cases": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if all(x["passed"] for x in results) else 1


if __name__ == "__main__":
    sys.exit(main())
