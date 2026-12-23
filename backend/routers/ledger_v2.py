"""
Aurelia Wealth · 曜金智投 — Versioned `/api/v2/*` Double-Entry Ledger & Execution Router.

Exposes server-side authenticated routes aligned with `evaluation/neon.py api`:
  - POST /api/v2/sessions/issue
  - GET  /api/v2/me
  - GET  /api/v2/households
  - POST /api/v2/households
  - GET  /api/v2/accounts/{account_id}/snapshot
  - POST /api/v2/accounts/{account_id}/facts
  - POST /api/v2/accounts/{account_id}/goals
  - POST /api/v2/accounts/{account_id}/bills
  - PUT  /api/v2/accounts/{account_id}/bills/{bill_id}
  - POST /api/v2/accounts/{account_id}/bills/{bill_id}/pay
  - GET  /api/v2/accounts/{account_id}/calendar
  - POST /api/v2/accounts/{account_id}/preview
  - POST /api/v2/accounts/{account_id}/proposals
  - POST /api/v2/proposals/{proposal_id}/review
  - POST /api/v2/proposals/{proposal_id}/choices
  - POST /api/v2/orders
  - POST /api/v2/orders/{order_id}/cancel
  - POST /api/v2/orders/{order_id}/fills
  - POST /api/v2/settlements/{settlement_id}/settle
  - POST /api/v2/settlements/{settlement_id}/delay
  - POST /api/v2/accounts/{account_id}/clock
  - POST /api/v2/accounts/{account_id}/market
  - POST /api/v2/accounts/{account_id}/constraints
  - POST /api/v2/accounts/{account_id}/cash-adjust
  - GET  /api/v2/accounts/{account_id}/ledger
  - GET  /api/v2/accounts/{account_id}/events
  - GET  /api/v2/accounts/{account_id}/replay
  - GET  /api/v2/commands/{idem_key}
  - POST /api/v2/handoffs/{handoff_id}/resolve
  - GET  /api/v2/capabilities
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..agents.handoff import build_structured_handoff_ticket
from ..memory.household_ledger import (
    DEFAULT_SIMULATED_CLOCK,
    HouseholdLedger,
    LedgerError,
    get_default_ledger,
    new_id,
)
from ..memory.ledger_upgrades import (
    confirm_statement_import,
    correct_imported_record,
    initiate_withdrawal,
    preview_statement_import,
    process_withdrawal_callback,
    submit_unified_execution_intent,
)

router = APIRouter(prefix="/api/v2", tags=["Household Ledger v2"])


# =============================================================================
# Request Models
# =============================================================================

class SessionIssueRequest(BaseModel):
    principal: str = Field(..., min_length=1)
    role: str = Field(default="client")
    tenant_id: str = Field(default="default")
    auth_mode: str = Field(default="authoritative")
    allowed_households: List[str] = Field(default_factory=list)
    allowed_branches: List[str] = Field(default_factory=list)
    valid_seconds: Optional[int] = None
    as_of: Optional[str] = None


class CreateHouseholdRequest(BaseModel):
    template_id: Optional[str] = "H_BASE"
    name: Optional[str] = None
    demand_cash_fen: Optional[int] = None
    reserve_included_fen: Optional[int] = None
    reserve_separate_fen: Optional[int] = None
    term_deposits: Optional[List[Dict[str, Any]]] = None
    positions: Optional[List[Dict[str, Any]]] = None
    clock_at: Optional[str] = None


class RecordFactRequest(BaseModel):
    key: str = Field(..., min_length=1)
    value: Any
    source: str = "customer"
    confirmed: bool = True
    supersedes: Optional[str] = None
    effective_at: Optional[str] = None


class AddGoalRequest(BaseModel):
    name: str = Field(..., min_length=1)
    amount_fen: int = Field(..., ge=0)
    priority: int = 1
    hard: bool = True
    target_at: Optional[str] = None


class AddBillRequest(BaseModel):
    purpose: str = Field(..., min_length=1)
    amount_fen: int = Field(..., ge=0)
    due_month: Optional[int] = None
    due_at: Optional[str] = None
    due_date_known: bool = True
    priority: int = 1
    hard: bool = True
    goal_id: Optional[str] = None


class UpdateBillRequest(BaseModel):
    due_month: Optional[int] = None
    due_at: Optional[str] = None
    amount_fen: Optional[int] = None
    due_date_known: Optional[bool] = None


class PayBillRequest(BaseModel):
    max_pay_fen: Optional[int] = None
    external_payment_id: Optional[str] = None


class PreviewRequest(BaseModel):
    bill_id: Optional[str] = None
    asset_id: Optional[str] = None
    redeem_gross_fen: Optional[int] = None
    action_kind: str = "SELL"
    qty: Optional[str] = None
    unit_price_fen: Optional[int] = None
    fixed_fee_fen: Optional[int] = None


class CreateProposalRequest(BaseModel):
    bill_id: Optional[str] = None
    payment_fact_confirmed: bool = True
    custom_redeem_gross_fen: Optional[int] = None
    share_rounding_mode: str = "fen"


class CreateBuyProposalRequest(BaseModel):
    asset_id: str = Field(..., min_length=1)
    qty: str = Field(..., min_length=1)
    unit_price_fen: int = Field(..., gt=0)
    fixed_fee_fen: Optional[int] = None
    fee_bps: int = 0
    ticker: Optional[str] = None
    min_order_fen: int = 100


class StatementImportRequest(BaseModel):
    source_name: str = "csv_upload"
    rows: List[Dict[str, Any]] = Field(default_factory=list)


class CorrectImportRequest(BaseModel):
    new_category: Optional[str] = None
    new_amount_fen: Optional[int] = None
    reason: str = "人工校正分类/金额"


class ReserveCashRequest(BaseModel):
    source_id: str = Field(..., min_length=1)
    amount_fen: int = Field(..., gt=0)
    purpose: str = "BILL_ALLOCATION"
    bill_id: Optional[str] = None
    allow_partial: bool = False


class ReversePaymentRequest(BaseModel):
    reason: str = "支付退回冲正"


class InitiateWithdrawalRequest(BaseModel):
    amount_fen: int = Field(..., gt=0)
    bill_id: Optional[str] = None
    order_id: Optional[str] = None


class WithdrawalCallbackRequest(BaseModel):
    target_stage: str = Field(..., min_length=1)
    external_event_id: str = Field(..., min_length=1)


class UnifiedIntentRequest(BaseModel):
    source_channel: str = Field(..., min_length=1)
    proposal_id: str = Field(..., min_length=1)
    option_id: str = Field(..., min_length=1)
    review_id: Optional[str] = None
    client_explicit_accept: bool = False


class ReviewOptionRequest(BaseModel):
    option_id: str = Field(..., min_length=1)
    decision: str = "APPROVED"


class ClientChoiceRequest(BaseModel):
    option_id: str = Field(..., min_length=1)
    decision: str = Field(..., min_length=1)
    review_id: Optional[str] = None
    accepted_amount_fen: Optional[int] = None
    reason: Optional[str] = None


class PlaceOrderRequest(BaseModel):
    account_id: str = Field(..., min_length=1)
    choice_id: str = Field(..., min_length=1)
    line_no: int = 1
    expected_version: Optional[int] = None
    override_gross_fen: Optional[int] = None
    side_override: Optional[str] = None
    quote_available: bool = True
    lot_strategy: str = "FIFO"


class CancelOrderRequest(BaseModel):
    account_id: str = Field(..., min_length=1)
    finalize: bool = False


class PostFillRequest(BaseModel):
    account_id: str = Field(..., min_length=1)
    fill_gross_fen: Optional[int] = None
    fill_qty: Optional[str] = None
    fill_id: Optional[str] = None
    exec_price_fen: Optional[int] = None
    fee_fen_override: Optional[int] = None
    settlement_delay_days: int = 0


class SettlementActionRequest(BaseModel):
    account_id: str = Field(..., min_length=1)
    new_expected_at: Optional[str] = None
    delay_days: int = 1


class AdvanceClockRequest(BaseModel):
    new_clock_at: Optional[str] = None
    add_days: int = 0
    add_months: int = 0
    auto_settle_receivables: bool = True
    auto_mature_deposits: bool = True
    auto_pay_due_bills: bool = True


class MarketUpdateRequest(BaseModel):
    asset_id: str = Field(..., min_length=1)
    new_unit_price_fen: Optional[int] = None
    return_pct: Optional[int] = None


class ConstraintsUpdateRequest(BaseModel):
    risk_tolerance: Optional[str] = None
    max_drawdown_pct: Optional[str] = None


class CashAdjustRequest(BaseModel):
    delta_fen: int
    description: str = "资金流入/流出调整"


class ResolveHandoffRequest(BaseModel):
    advisor_notes: str = Field(..., min_length=1)


class CreateHandoffRequest(BaseModel):
    account_id: str = Field(..., min_length=1)
    trigger_reason: str = Field(..., min_length=1)
    client_original_quote: str = Field(..., min_length=1)
    deadline: str = Field(..., min_length=1)
    facts: List[Dict[str, Any]] = Field(default_factory=list)
    filled_orders: List[Dict[str, Any]] = Field(default_factory=list)
    cancellable_orders: List[Dict[str, Any]] = Field(default_factory=list)
    next_recommended_question: Optional[str] = None
    extra_context: Dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# Envelope & Auth Helpers
# =============================================================================

def _extract_token(
    authorization: Optional[str],
    x_session_token: Optional[str],
) -> Optional[str]:
    if x_session_token:
        return x_session_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _ok(
    data: Any,
    *,
    request_id: str,
    resource_id: str = "",
    as_of: str = DEFAULT_SIMULATED_CLOCK,
    version: int = 1,
    origin: Optional[List[str]] = None,
    execution_mode: str = "rules",
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "request_id": request_id,
        "resource_id": resource_id,
        "as_of": as_of,
        "version": version,
        "origin": origin or ["user_confirmed"],
        "execution_mode": execution_mode,
        "data": data,
        "warnings": warnings or [],
    }


def _err(exc: LedgerError, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content={
            "error": {
                "code": exc.code,
                "message_cn": exc.message_cn,
                "retryable": exc.retryable,
                "request_id": request_id,
                "details": exc.details,
            }
        },
    )


def _ledger() -> HouseholdLedger:
    return get_default_ledger()


# =============================================================================
# Routes
# =============================================================================

@router.post("/sessions/issue")
async def issue_session_route(
    req: SessionIssueRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    try:
        res = _ledger().issue_session(
            principal=req.principal,
            role=req.role,
            tenant_id=req.tenant_id,
            auth_mode=req.auth_mode,
            allowed_households=req.allowed_households,
            allowed_branches=req.allowed_branches,
            valid_seconds=req.valid_seconds,
            as_of=req.as_of,
        )
        # Never expose plaintext bearer token in resource_id (`U1.02`)!
        return _ok(res, request_id=req_id, resource_id=res["session_id"], origin=[req.auth_mode])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/sessions/revoke")
async def revoke_session_route(
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().revoke_session(tok or "")
        return _ok(res, request_id=req_id, resource_id=res["session_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/me")
async def get_me_route(
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().get_me(tok or "")
        return _ok(res, request_id=req_id, resource_id=res["principal"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/households")
async def list_households_route(
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        me = _ledger().get_me(tok or "")
        return _ok({"households": me["households"]}, request_id=req_id, resource_id=me["principal"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/households")
async def create_household_route(
    req: CreateHouseholdRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().create_household_from_template(
            token=tok or "",
            template_id=req.template_id,
            name=req.name,
            demand_cash_fen=req.demand_cash_fen,
            reserve_included_fen=req.reserve_included_fen,
            reserve_separate_fen=req.reserve_separate_fen,
            term_deposits=req.term_deposits,
            positions=req.positions,
            clock_at=req.clock_at,
            request_id=req_id,
            idem_key=idempotency_key,
        )
        return _ok(
            res,
            request_id=req_id,
            resource_id=res["account_id"],
            as_of=res["snapshot"]["as_of"],
            version=res["snapshot"]["account_version"],
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/accounts/{account_id}/snapshot")
async def get_snapshot_route(
    account_id: str,
    branch_id: Optional[str] = Query(default=None),
    owner_id: Optional[str] = Query(default=None),
    requested_role: Optional[str] = Query(default=None),
    as_of: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        snap = _ledger().get_snapshot(
            token=tok or "",
            account_id=account_id,
            branch_id=branch_id,
            forged_owner_id=owner_id,
            requested_role=requested_role,
            as_of=as_of,
        )
        return _ok(
            snap,
            request_id=req_id,
            resource_id=account_id,
            as_of=snap["as_of"],
            version=snap["account_version"],
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/facts")
async def record_fact_route(
    account_id: str,
    req: RecordFactRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().record_fact(
            token=tok or "",
            account_id=account_id,
            key=req.key,
            value=req.value,
            source=req.source,
            confirmed=req.confirmed,
            supersedes=req.supersedes,
            effective_at=req.effective_at,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["fact_id"], version=res["fact_version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/goals")
async def add_goal_route(
    account_id: str,
    req: AddGoalRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().add_goal(
            token=tok or "",
            account_id=account_id,
            name=req.name,
            amount_fen=req.amount_fen,
            priority=req.priority,
            hard=req.hard,
            target_at=req.target_at,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["goal_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/bills")
async def add_bill_route(
    account_id: str,
    req: AddBillRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().add_bill(
            token=tok or "",
            account_id=account_id,
            purpose=req.purpose,
            amount_fen=req.amount_fen,
            due_month=req.due_month,
            due_at=req.due_at,
            due_date_known=req.due_date_known,
            priority=req.priority,
            hard=req.hard,
            goal_id=req.goal_id,
            request_id=req_id,
            idem_key=idempotency_key,
        )
        return _ok(res, request_id=req_id, resource_id=res["bill_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.put("/accounts/{account_id}/bills/{bill_id}")
async def update_bill_route(
    account_id: str,
    bill_id: str,
    req: UpdateBillRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().update_bill(
            token=tok or "",
            account_id=account_id,
            bill_id=bill_id,
            due_month=req.due_month,
            due_at=req.due_at,
            amount_fen=req.amount_fen,
            due_date_known=req.due_date_known,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=bill_id, version=res["version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/bills/{bill_id}/pay")
async def pay_bill_route(
    account_id: str,
    bill_id: str,
    req: PayBillRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().pay_bill(
            token=tok or "",
            account_id=account_id,
            bill_id=bill_id,
            max_pay_fen=req.max_pay_fen,
            external_payment_id=req.external_payment_id,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=bill_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/accounts/{account_id}/calendar")
async def get_calendar_route(
    account_id: str,
    horizon_months: int = Query(default=6, ge=1, le=60),
    window_days: Optional[int] = Query(default=None, ge=1, le=1095),
    from_at: Optional[str] = Query(default=None),
    to_at: Optional[str] = Query(default=None),
    tz_name: str = Query(default="Asia/Shanghai"),
    same_day_time_order_known: bool = Query(default=True),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().get_cash_calendar(
            token=tok or "",
            account_id=account_id,
            horizon_months=horizon_months,
            window_days=window_days,
            from_at=from_at,
            to_at=to_at,
            tz_name=tz_name,
            same_day_time_order_known=same_day_time_order_known,
        )
        return _ok(res, request_id=req_id, resource_id=account_id, as_of=res["as_of"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/preview")
async def preview_action_route(
    account_id: str,
    req: PreviewRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().preview_action(
            token=tok or "",
            account_id=account_id,
            bill_id=req.bill_id,
            asset_id=req.asset_id,
            redeem_gross_fen=req.redeem_gross_fen,
            action_kind=req.action_kind,
            qty=req.qty,
            unit_price_fen=req.unit_price_fen,
            fixed_fee_fen=req.fixed_fee_fen,
        )
        return _ok(res, request_id=req_id, resource_id=account_id, execution_mode="local_preview")
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/proposals")
async def create_proposal_route(
    account_id: str,
    req: CreateProposalRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().create_proposal(
            token=tok or "",
            account_id=account_id,
            bill_id=req.bill_id,
            payment_fact_confirmed=req.payment_fact_confirmed,
            custom_redeem_gross_fen=req.custom_redeem_gross_fen,
            share_rounding_mode=req.share_rounding_mode,
            request_id=req_id,
            idem_key=idempotency_key,
        )
        prop = res["proposal"]
        return _ok(
            res,
            request_id=req_id,
            resource_id=prop["proposal_id"],
            as_of=prop["basis"]["as_of"],
            version=prop["basis"]["account_version"],
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/buy-proposals")
async def create_buy_proposal_route(
    account_id: str,
    req: CreateBuyProposalRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().create_buy_proposal(
            token=tok or "",
            account_id=account_id,
            asset_id=req.asset_id,
            qty=req.qty,
            unit_price_fen=req.unit_price_fen,
            fixed_fee_fen=req.fixed_fee_fen,
            fee_bps=req.fee_bps,
            ticker=req.ticker,
            min_order_fen=req.min_order_fen,
            request_id=req_id,
            idem_key=idempotency_key,
        )
        prop = res["proposal"]
        return _ok(res, request_id=req_id, resource_id=prop["proposal_id"], as_of=prop["basis"]["as_of"], version=prop["basis"]["account_version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/proposals/{proposal_id}/review")
async def review_proposal_route(
    proposal_id: str,
    req: ReviewOptionRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().review_proposal_option(
            token=tok or "",
            proposal_id=proposal_id,
            option_id=req.option_id,
            decision=req.decision,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["review_id"], as_of=res["occurred_at"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/proposals/{proposal_id}/choices")
async def record_choice_route(
    proposal_id: str,
    req: ClientChoiceRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().record_client_choice(
            token=tok or "",
            proposal_id=proposal_id,
            option_id=req.option_id,
            decision=req.decision,
            review_id=req.review_id,
            accepted_amount_fen=req.accepted_amount_fen,
            reason=req.reason,
            request_id=req_id,
            idem_key=idempotency_key,
        )
        return _ok(res, request_id=req_id, resource_id=res["choice_id"], as_of=res["occurred_at"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/orders")
async def place_order_route(
    req: PlaceOrderRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    if_match: Optional[str] = Header(default=None, alias="If-Match"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    exp_ver = req.expected_version
    if exp_ver is None and if_match and if_match.strip().isdigit():
        exp_ver = int(if_match.strip())
    try:
        res = _ledger().place_order(
            token=tok or "",
            account_id=req.account_id,
            choice_id=req.choice_id,
            line_no=req.line_no,
            expected_version=exp_ver,
            override_gross_fen=req.override_gross_fen,
            side_override=req.side_override,
            quote_available=req.quote_available,
            lot_strategy=req.lot_strategy,
            request_id=req_id,
            idem_key=idempotency_key,
        )
        return _ok(res, request_id=req_id, resource_id=res["order_id"], version=res.get("account_version", 1))
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/orders/{order_id}/cancel")
async def cancel_order_route(
    order_id: str,
    req: CancelOrderRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().request_cancel_order(
            token=tok or "",
            account_id=req.account_id,
            order_id=order_id,
            finalize=req.finalize,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=order_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/orders/{order_id}/fills")
async def post_fill_route(
    order_id: str,
    req: PostFillRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().post_fill(
            token=tok or "",
            account_id=req.account_id,
            order_id=order_id,
            fill_gross_fen=req.fill_gross_fen,
            fill_qty=req.fill_qty,
            fill_id=req.fill_id,
            exec_price_fen=req.exec_price_fen,
            fee_fen_override=req.fee_fen_override,
            settlement_delay_days=req.settlement_delay_days,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["fill_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/settlements/{settlement_id}/settle")
async def settle_receivable_route(
    settlement_id: str,
    req: SettlementActionRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().settle_receivable(
            token=tok or "",
            account_id=req.account_id,
            settlement_id=settlement_id,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=settlement_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/settlements/{settlement_id}/delay")
async def delay_settlement_route(
    settlement_id: str,
    req: SettlementActionRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().delay_settlement(
            token=tok or "",
            account_id=req.account_id,
            settlement_id=settlement_id,
            new_expected_at=req.new_expected_at,
            delay_days=req.delay_days,
        )
        return _ok(res, request_id=req_id, resource_id=settlement_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/clock")
async def advance_clock_route(
    account_id: str,
    req: AdvanceClockRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().advance_clock(
            token=tok or "",
            account_id=account_id,
            new_clock_at=req.new_clock_at,
            add_days=req.add_days,
            add_months=req.add_months,
            auto_settle_receivables=req.auto_settle_receivables,
            auto_mature_deposits=req.auto_mature_deposits,
            auto_pay_due_bills=req.auto_pay_due_bills,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=account_id, as_of=res["clock_at"], version=res["snapshot"]["account_version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/market")
async def update_market_route(
    account_id: str,
    req: MarketUpdateRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().update_market_quote(
            token=tok or "",
            account_id=account_id,
            asset_id=req.asset_id,
            new_unit_price_fen=req.new_unit_price_fen,
            return_pct=req.return_pct,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["market_snapshot_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/constraints")
async def update_constraints_route(
    account_id: str,
    req: ConstraintsUpdateRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().update_constraints(
            token=tok or "",
            account_id=account_id,
            risk_tolerance=req.risk_tolerance,
            max_drawdown_pct=req.max_drawdown_pct,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=account_id, version=res["constraint_version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/cash-adjust")
async def cash_adjust_route(
    account_id: str,
    req: CashAdjustRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().adjust_cash_balance(
            token=tok or "",
            account_id=account_id,
            delta_fen=req.delta_fen,
            description=req.description,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["bucket_id"], version=res["account_version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/accounts/{account_id}/ledger")
async def get_ledger_route(
    account_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().get_ledger(token=tok or "", account_id=account_id)
        return _ok(res, request_id=req_id, resource_id=account_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/accounts/{account_id}/events")
async def get_events_route(
    account_id: str,
    only_v1: bool = Query(default=False),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        evts = _ledger().get_domain_events(token=tok or "", account_id=account_id, only_event_v1_types=only_v1)
        return _ok({"events": evts}, request_id=req_id, resource_id=account_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/accounts/{account_id}/replay")
async def replay_account_route(
    account_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().replay_account_from_events(token=tok or "", account_id=account_id)
        return _ok(res, request_id=req_id, resource_id=account_id, version=res["account_version"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/commands/{idem_key}")
async def lookup_command_route(
    idem_key: str,
    scope: Optional[str] = Query(default=None),
    operation: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().lookup_command(token=tok or "", idem_key=idem_key, scope=scope, operation=operation)
        return _ok(res, request_id=req_id, resource_id=res["command_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/handoffs")
async def create_handoff_route(
    req: CreateHandoffRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        snap = _ledger().get_snapshot(token=tok or "", account_id=req.account_id)
        hh_id = str(snap.get("household_id") or "")
        as_of = str(snap.get("as_of") or DEFAULT_SIMULATED_CLOCK)
        facts = list(req.facts)
        if not facts:
            facts.append(
                {
                    "kind": "account_snapshot",
                    "account_id": req.account_id,
                    "available_cash_fen": snap.get("available_cash_fen"),
                    "locked_cash_fen": snap.get("locked_cash_fen"),
                    "in_transit_fen": snap.get("in_transit_fen"),
                    "as_of": as_of,
                }
            )
        ticket = build_structured_handoff_ticket(
            trigger_reason=req.trigger_reason,
            household_id=hh_id,
            account_id=req.account_id,
            facts=facts,
            client_original_quote=req.client_original_quote,
            deadline=req.deadline,
            filled_orders=req.filled_orders,
            cancellable_orders=req.cancellable_orders,
            next_recommended_question=req.next_recommended_question,
            as_of=as_of,
            extra_context=req.extra_context,
        )
        return _ok(
            ticket,
            request_id=req_id,
            resource_id=ticket["handoff_id"],
            as_of=as_of,
            version=int(snap.get("account_version") or 1),
            execution_mode="human",
        )
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "INVALID_HANDOFF_REQUEST",
                    "message_cn": str(exc),
                    "retryable": False,
                    "request_id": req_id,
                }
            },
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/stream")
async def stream_account_events_route(
    account_id: str = Query(..., min_length=1),
    branch_id: Optional[str] = Query(default=None),
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=1000),
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    """
    T036 Resumable SSE event stream strictly scoped by `(household_id, account_id, branch_id)`.
    Supports `Last-Event-ID` header and `after_seq` query param without losing or duplicating events
    and guarantees zero cross-household bleed on rapid account switches.
    """
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    resume_seq = int(after_seq)
    if last_event_id is not None and str(last_event_id).strip().isdigit():
        resume_seq = max(resume_seq, int(str(last_event_id).strip()))

    try:
        snap = _ledger().get_snapshot(token=tok or "", account_id=account_id)
        target_household_id = str(snap.get("household_id") or "")
        target_branch_id = str(branch_id or snap.get("branch_id") or "")
        all_events = _ledger().get_domain_events(
            token=tok or "",
            account_id=account_id,
            only_event_v1_types=False,
        )
    except LedgerError as exc:
        return _err(exc, req_id)

    # Filter strictly by (household_id, account_id, branch_id) and seq > resume_seq; deduplicate by event_id
    filtered: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for ev in sorted(all_events, key=lambda x: int(x.get("seq") or 0)):
        ev_seq = int(ev.get("seq") or 0)
        ev_id = str(ev.get("event_id") or "")
        ev_hh = str(ev.get("household_id") or "")
        ev_acc = str(ev.get("account_id") or "")
        ev_br = str(ev.get("branch_id") or "")
        if ev_hh != target_household_id or ev_acc != account_id or ev_br != target_branch_id:
            continue
        if ev_seq <= resume_seq:
            continue
        if ev_id and ev_id in seen_ids:
            continue
        if ev_id:
            seen_ids.add(ev_id)
        filtered.append(ev)
        if len(filtered) >= limit:
            break

    async def _event_generator():
        last_sent_seq = resume_seq
        status_payload = {
            "request_id": req_id,
            "household_id": target_household_id,
            "account_id": account_id,
            "branch_id": target_branch_id,
            "resume_after_seq": resume_seq,
        }
        yield f"event: status\ndata: {json.dumps(status_payload, ensure_ascii=False)}\n\n"

        for ev in filtered:
            seq = int(ev["seq"])
            last_sent_seq = seq
            frame_payload = {
                "request_id": req_id,
                "household_id": target_household_id,
                "account_id": account_id,
                "branch_id": target_branch_id,
                "seq": seq,
                "event_id": ev.get("event_id"),
                "event_type": ev.get("event_type"),
                "account_version": ev.get("account_version"),
                "occurred_at": ev.get("occurred_at"),
                "payload": ev.get("payload") or {},
            }
            yield f"id: {seq}\nevent: domain_event\ndata: {json.dumps(frame_payload, ensure_ascii=False)}\n\n"

        done_payload = {
            "request_id": req_id,
            "household_id": target_household_id,
            "account_id": account_id,
            "branch_id": target_branch_id,
            "last_seq": last_sent_seq,
            "emitted_count": len(filtered),
        }
        yield f"id: {last_sent_seq}\nevent: done\ndata: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Household-Id": target_household_id,
            "X-Branch-Id": target_branch_id,
        },
    )


@router.post("/handoffs/{handoff_id}/resolve")
async def resolve_handoff_route(
    handoff_id: str,
    req: ResolveHandoffRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().resolve_handoff(token=tok or "", handoff_id=handoff_id, advisor_notes=req.advisor_notes)
        return _ok(res, request_id=req_id, resource_id=handoff_id, execution_mode="human")
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/imports/preview")
async def preview_import_route(
    account_id: str,
    req: StatementImportRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = preview_statement_import(_ledger(), tok or "", account_id, req.rows, source_name=req.source_name)
        return _ok(res, request_id=req_id, resource_id=account_id, execution_mode="local_preview")
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/imports/confirm")
async def confirm_import_route(
    account_id: str,
    req: StatementImportRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = confirm_statement_import(
            _ledger(), tok or "", account_id, req.rows, source_name=req.source_name, request_id=req_id, idem_key=idempotency_key
        )
        return _ok(res, request_id=req_id, resource_id=res["batch_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/imports/{record_id}/correct")
async def correct_import_route(
    account_id: str,
    record_id: str,
    req: CorrectImportRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = correct_imported_record(
            _ledger(),
            tok or "",
            account_id,
            record_id,
            new_category=req.new_category,
            new_amount_fen=req.new_amount_fen,
            reason=req.reason,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res["correction_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/reservations")
async def reserve_cash_route(
    account_id: str,
    req: ReserveCashRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().reserve_cash_explicit(
            token=tok or "",
            account_id=account_id,
            source_id=req.source_id,
            amount_fen=req.amount_fen,
            purpose=req.purpose,
            bill_id=req.bill_id,
            idem_key=idempotency_key,
            allow_partial=req.allow_partial,
        )
        return _ok(res, request_id=req_id, resource_id=res["allocation_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/bills/payments/{payment_id}/reverse")
async def reverse_bill_payment_route(
    account_id: str,
    payment_id: str,
    req: ReversePaymentRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = _ledger().reverse_bill_payment(
            token=tok or "",
            account_id=account_id,
            payment_id=payment_id,
            reason=req.reason,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res.get("reversal_journal_id", payment_id))
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/withdrawals")
async def initiate_withdrawal_route(
    account_id: str,
    req: InitiateWithdrawalRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = initiate_withdrawal(
            _ledger(), tok or "", account_id, amount_fen=req.amount_fen, bill_id=req.bill_id, order_id=req.order_id
        )
        return _ok(res, request_id=req_id, resource_id=res["withdrawal_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/withdrawals/{withdrawal_id}/callback")
async def withdrawal_callback_route(
    account_id: str,
    withdrawal_id: str,
    req: WithdrawalCallbackRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = process_withdrawal_callback(
            _ledger(),
            tok or "",
            account_id,
            withdrawal_id,
            target_stage=req.target_stage,
            external_event_id=req.external_event_id,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=withdrawal_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/unified-intent")
async def unified_execution_intent_route(
    account_id: str,
    req: UnifiedIntentRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = submit_unified_execution_intent(
            _ledger(),
            token=tok or "",
            account_id=account_id,
            source_channel=req.source_channel,
            proposal_id=req.proposal_id,
            option_id=req.option_id,
            review_id=req.review_id,
            client_explicit_accept=req.client_explicit_accept,
            idem_key=idempotency_key,
            request_id=req_id,
        )
        return _ok(res, request_id=req_id, resource_id=res.get("order_id") or res["choice_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/capabilities")
async def get_capabilities_route(
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    return _ok(
        {
            "ledger_engine": "sqlite_wal_double_entry",
            "brokerage_connected": False,
            "simulated_trading_only": True,
            "schemas": ["proposal.v1", "event.v1", "tool_receipt.v1"],
            "currency_unit": "fen",
            "calendar_tz": "Asia/Shanghai",
        },
        request_id=req_id,
        resource_id="capabilities",
    )
