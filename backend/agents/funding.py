"""Read-only funding preview built from a fresh form snapshot and verified receipts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from fastapi import HTTPException

from ..schemas import FundingPlan
from ..tools.registry import ToolReceipt, execute_tool_call


def _money(fen: int) -> str:
    return f"{fen // 100:,}.{fen % 100:02d} 元"


@dataclass
class _Result:
    previousPlan: str
    superseded: bool
    status: str = "no_payment"
    availableFen: int | None = None
    depositCountedFen: int | None = None
    surplusFen: int | None = None
    gapFen: int = 0
    grossFen: int = 0
    feeFen: int = 0
    netFen: int = 0
    remainingGapFen: int = 0
    mutated: bool = False


class _Preview:
    def __init__(self, plan: FundingPlan):
        self.plan = plan
        self.result = _Result(plan.previousPlan, plan.previousPlan == "proposed")
        self.request_id = f"funding-{uuid4().hex}"
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.receipts: list[ToolReceipt] = []

    def call(self, name: str, **kwargs) -> dict:
        receipt = execute_tool_call(
            name,
            kwargs,
            request_id=self.request_id,
            request_context={"branchId": "preview", "runId": self.request_id, "asOf": self.timestamp},
        )
        if receipt.status != "ok" or receipt.toolName != name or receipt.requestId != self.request_id:
            raise HTTPException(status_code=503, detail="资金工具未返回有效回执，请重新试算")
        self.receipts.append(receipt)
        return receipt.data

    def calculate(self) -> None:
        p, r = self.plan, self.result
        # An explicitly empty schedule is not a payment due in month zero.
        if not p.paymentFen:
            return
        cash = self.call(
            "calculate_cash_gap",
            cash_fen=p.cash_total,
            emergency_reserve_fen=p.reserveFen,
            reserve_included_in_cash=p.reserveIncluded,
            payment_fen=p.paymentFen,
            payment_months=p.paymentMonths,
            deposit_fen=p.depositFen,
            deposit_maturity_months=p.depositMonths,
            deposit_early_withdrawable=False,
        )
        r.availableFen = cash["availableFen"]
        r.depositCountedFen = cash["depositCountedFen"]
        r.surplusFen = cash["surplusFen"]
        r.gapFen = r.remainingGapFen = cash["gapFen"]
        if not r.gapFen:
            r.status = "covered"
        elif p.previousPlan == "pending":
            r.status = "pending"
        elif p.fundFen == 0:
            r.status = "shortfall"
        elif p.fundFen is None or p.feeBps is None:
            r.status = "needs_info"
        else:
            # Quote only a feasible notional. At the cap, use the fee on the
            # actual gross proceeds, not the fee on an unattainable target.
            if r.gapFen * 10000 > p.fundFen * (10000 - p.feeBps):
                cost = self.call(
                    "preview_trade_cost", notional_fen=p.fundFen, fee_bps=p.feeBps, slippage_bps=0
                )
                r.grossFen = p.fundFen
                r.feeFen = cost["estimated_cost_fen"]
            else:
                quote = self.call("estimate_redemption", target_net_fen=r.gapFen, fee_bps=p.feeBps)
                r.grossFen = quote["gross_fen"]
                r.feeFen = quote["fee_fen"]
            r.netFen = r.grossFen - r.feeFen
            r.remainingGapFen = r.gapFen - r.netFen
            if not (0 <= r.feeFen <= r.grossFen <= p.fundFen and 0 <= r.netFen <= r.gapFen):
                raise HTTPException(status_code=503, detail="赎回回执核对失败，请重新试算")
            r.status = "shortfall" if r.remainingGapFen else "redeem"

    def describe(self) -> tuple[str, list[str]]:
        p, r = self.plan, self.result
        notes = []
        if r.superseded:
            notes.append("旧方案未提交，原试算已作废。本次仅使用最新付款条件。")
        elif p.previousPlan == "pending":
            notes.append("原赎回款仍在途，本次不计入可用资金。到账前不重复安排赎回。")
        elif p.previousPlan == "credited":
            treatment = "已包含在活期余额中，不再累加" if p.creditIncluded else "已加到活期余额中，仅计一次"
            notes.append(f"已到账净额 {_money(p.creditedFen)}，{treatment}。")
        if r.status == "no_payment":
            notes.append(
                "没有近期付款安排，无需为此赎回。是否调整持仓还需结合投资目标、期限和风险承受能力判断。"
            )
            return "近期没有付款缺口", notes
        if p.depositFen:
            notes.append(
                f"付款时已到期的定存计入 {_money(r.depositCountedFen)}。"
                if r.depositCountedFen
                else "付款时定存尚未到期，未计入可用资金。"
            )
        reserve = "从活期中保留" if p.reserveIncluded else "在活期之外另存"
        notes.append(
            f"付款时可用 {_money(r.availableFen)}，应急金 {_money(p.reserveFen)}{reserve}，待付 {_money(p.paymentFen)}。"
        )
        if r.status == "covered":
            return f"付款并保留应急金后，结余 {_money(r.surplusFen)}", notes
        if r.status == "needs_info":
            missing = "剩余可赎回市值" if p.fundFen is None else "赎回费率"
            notes.append(f"补充{missing}后可估算赎回金额。")
        if r.grossFen:
            notes.append("能否按时支付还取决于赎回款到账日期。")
        elif r.status == "shortfall":
            notes.append("当前没有可赎回的基金份额。")
        return f"付款资金缺口 {_money(r.gapFen)}", notes


def preview_funding(plan: FundingPlan) -> dict:
    start = perf_counter()
    preview = _Preview(plan)
    preview.calculate()
    summary, notes = preview.describe()
    # Text clients need the figures inline. The form already renders those as a table.
    result = preview.result
    lines = [summary, *notes]
    if result.grossFen:
        lines.append(
            f"赎回毛额 {_money(result.grossFen)}，费用 {_money(result.feeFen)}，预计净得 {_money(result.netFen)}。"
        )
    if result.status == "shortfall":
        lines.append(f"按全部可赎回市值测算后仍差 {_money(result.remainingGapFen)}。")
    receipts = [item.to_dict() for item in preview.receipts]
    trace_keys = ("callId", "toolName", "arguments", "status", "durationMs")
    return {
        "id": f"msg-{uuid4().hex[:12]}",
        "requestId": preview.request_id,
        "role": "assistant",
        "timestamp": preview.timestamp,
        "mode": "rules",
        "executionMode": "rules",
        "executionBadgeCn": "资金试算",
        "modelName": "none",
        "modelAvailable": False,
        "summaryCn": summary,
        "contentCn": "\n\n".join(lines),
        "fundingResult": asdict(preview.result),
        "notesCn": notes,
        "methodologyNoteCn": "按当前表单试算，定存按到期日计入。本次未提交委托或变更账本。",
        "actions": [],
        "metrics": [],
        "rawModelOutput": "",
        "validatorIssues": [],
        "error": None,
        "toolCalls": [{key: receipt[key] for key in trace_keys} for receipt in receipts],
        "toolReceipts": receipts,
        "evidenceIds": [r["evidenceId"] for r in receipts if r["evidenceId"]],
        "latencyMs": round((perf_counter() - start) * 1000, 2),
        "ollamaLatencyMs": 0,
        "toolLatencyMs": sum(r["durationMs"] for r in receipts),
    }
