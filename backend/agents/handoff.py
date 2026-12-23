"""
Aurelia Wealth · 曜金智投 — Structured Human Advisor Handoff Ticket Builder (T035).

Supports all 3 required escalation scenarios:
  1. `infeasible`          — 无解（如账单缺口超过全部可赎回资产净额）
  2. `settlement_conflict` — 到账冲突（如 T+1/延迟结算晚于账单到期日，需区分已成交与可撤委托）
  3. `risk_contradiction`  — 风险矛盾（如客户诉求与风险承受能力/最大回撤底线冲突）

Every ticket contains:
  - verified `facts`
  - `client_original_quote` (客户原话)
  - `filled_orders` (已成交部分 — non-cancellable)
  - `cancellable_orders` (可撤部分 — open/remaining qty)
  - `next_recommended_question` (下一问)
  - `deadline` (截止日 RFC 3339)
  - `advisor_resume_checklist` (人工接续清单)
  - `can_bypass_client_choice: False` (NEVER signs or places orders on client's behalf!)
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional

HandoffTriggerReason = Literal["infeasible", "settlement_conflict", "risk_contradiction"]

ALLOWED_HANDOFF_REASONS = frozenset({"infeasible", "settlement_conflict", "risk_contradiction"})

_DEFAULT_NEXT_QUESTIONS: Dict[str, str] = {
    "infeasible": "请问除当前账户资产外，您是否有其他外部流动资金可补充，或能否与收款方协商分期/延期付款？",
    "settlement_conflict": "当前部分赎回资金预计晚于账单到期日到账，请问您是否同意先支付当前可用现金并对未成交/可撤委托保持或撤销，同时沟通账单宽限期？",
    "risk_contradiction": "您期望的收益目标与当前设定的最大回撤/风险承受度存在冲突，请问您倾向于下调预期收益目标，还是正式重测并上调风险承受等级？",
}

_DEFAULT_CHECKLISTS: Dict[str, List[str]] = {
    "infeasible": [
        "核对客户全部刚性账单金额、截止日与保留应急金口径。",
        "确认最大可赎回资产净额及剩余缺口（residual_gap_fen），切勿自动下单。",
        "向客户确认外部资金来源或分期/延期协商结果后，再由客户本人确认新提案。",
    ],
    "settlement_conflict": [
        "严格区分已成交不可撤销部分（filled_orders）与未成交可撤销部分（cancellable_orders）。",
        "核对每笔在途结算的预计到账日与账单到期日差额。",
        "协助客户决定是否撤销剩余未成交委托，并确认逾期宽限或分期安排。",
    ],
    "risk_contradiction": [
        "复核客户最新风险承受度（Risk DNA）与最大回撤硬约束。",
        "向客户量化展示风险收益边界与不可同时满足的具体限额。",
        "未经客户本人签署新风险测评或调整目标前，不得放行超限方案。",
    ],
}


def build_structured_handoff_ticket(
    *,
    trigger_reason: str,
    household_id: str,
    account_id: str,
    facts: List[Dict[str, Any]],
    client_original_quote: str,
    deadline: str,
    filled_orders: Optional[List[Dict[str, Any]]] = None,
    cancellable_orders: Optional[List[Dict[str, Any]]] = None,
    next_recommended_question: Optional[str] = None,
    as_of: str = "2026-12-23T09:00:00+08:00",
    handoff_id: Optional[str] = None,
    extra_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a complete, advisor-resumable human handoff ticket (T035).
    """
    reason = str(trigger_reason or "").strip().lower()
    if reason not in ALLOWED_HANDOFF_REASONS:
        raise ValueError(
            f"Unsupported handoff trigger_reason={trigger_reason!r}; "
            f"expected one of {sorted(ALLOWED_HANDOFF_REASONS)}"
        )
    if not str(client_original_quote or "").strip():
        raise ValueError("client_original_quote is required for advisor handoff")
    if not str(deadline or "").strip():
        raise ValueError("deadline (RFC 3339) is required for advisor handoff")

    hid = handoff_id or f"ho_{uuid.uuid4().hex[:10]}"
    filled = list(filled_orders or [])
    cancellable = list(cancellable_orders or [])

    return {
        "handoff_id": hid,
        "status": "OPEN",
        "trigger_reason": reason,
        "household_id": household_id,
        "account_id": account_id,
        "created_at": as_of,
        "deadline": deadline,
        "facts": list(facts),
        "client_original_quote": client_original_quote.strip(),
        "filled_orders": filled,
        "cancellable_orders": cancellable,
        "filled_total_fen": sum(int(o.get("filled_fen") or o.get("gross_fen") or 0) for o in filled),
        "cancellable_total_fen": sum(
            int(o.get("remaining_fen") or o.get("gross_fen") or 0) for o in cancellable
        ),
        "next_recommended_question": (
            str(next_recommended_question).strip()
            if next_recommended_question and str(next_recommended_question).strip()
            else _DEFAULT_NEXT_QUESTIONS[reason]
        ),
        "advisor_resume_checklist": list(_DEFAULT_CHECKLISTS[reason]),
        "can_bypass_client_choice": False,
        "brokerage_connected": False,
        "extra_context": dict(extra_context or {}),
    }
