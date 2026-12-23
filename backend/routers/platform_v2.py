"""
Aurelia Wealth · 曜金智投 — Unified Platform v2 Router (`S05` Complete Mounting).

Mounts ALL Wave A domain modules onto `/api/v2/*` reusing the exact same SQLite
`HouseholdLedger` instance, session auth, principal/tenant isolation, unified
response envelope, and unified error contract as `ledger_v2.py`:
  - Auto-Savings & Plans (`backend/simulation/auto_savings.py` + SQLite persistence)
  - Family Invitations, Grants, Revoke & Scoped Summary (`backend/simulation/family_engine.py` + SQLite)
  - Personal Wealth Projections & Allocations Preview (`backend/quant_ml/personal_wealth.py`)
  - Commercial Fees, PIT Products/Rules, Decisions, Statements CSV/JSON, Followups, Exit Paths
    (`backend/simulation/commercial_extensions.py` + SQLite)
  - Researcher-only Experiments & Lifecycle (`research_experiments` table)
  - Model Registry, Mount & Rollback (`backend/agents/model_registry.py`)
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..agents.model_registry import (
    ModelMountController,
    ModelRegistryError,
    verify_all_registered_models,
)
from ..memory.household_ledger import (
    DEFAULT_SIMULATED_CLOCK,
    HouseholdLedger,
    LedgerError,
    get_default_ledger,
    new_id,
    to_utc_iso,
)
from ..memory.ledger_upgrades import (
    create_auto_plan,
    ensure_platform_v2_tables,
    list_auto_plans,
    pause_auto_plan,
    resume_auto_plan,
    skip_or_cancel_occurrence,
)
from ..quant_ml.personal_wealth import (
    assess_willingness_capacity_budget,
    build_goal_plan,
    compare_multi_strategies_and_conflicts,
    evaluate_tlh_conditional,
    filter_product_eligibility_pit,
    inflow_only_rebalance,
    lookthrough_exposure_and_restricted_check,
    solve_goal_funding_options,
)
from ..simulation.auto_savings import (
    PaycheckSplitter,
    RoundUpEngine,
    evaluate_cross_month_rolling,
    evaluate_surplus_sweep,
)
from ..simulation.commercial_extensions import (
    compare_service_fee_models,
    execute_client_exit_path,
    rank_products_fiduciary,
)
from ..simulation.family_engine import (
    allocate_joint_budget,
    compute_joint_goal_probabilities,
    compute_mortgage_prepayment,
    plan_current_month_medical_liquidity,
    simulate_correlated_household_shock,
)
from .ledger_v2 import _err, _extract_token, _ledger, _ok

router = APIRouter(prefix="/api/v2", tags=["Platform v2 Complete"])

_MOUNT_CONTROLLER: Optional[ModelMountController] = None


def _get_mount_controller() -> ModelMountController:
    global _MOUNT_CONTROLLER
    if _MOUNT_CONTROLLER is None:
        _MOUNT_CONTROLLER = ModelMountController()
    return _MOUNT_CONTROLLER


def _error_json(code: str, message_cn: str, status_code: int, request_id: str, details: Optional[Dict[str, Any]] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message_cn": message_cn,
                "retryable": False,
                "request_id": request_id,
                "details": details or {},
            }
        },
    )


def _require_role(sess: Dict[str, Any], allowed: tuple[str, ...]) -> None:
    if sess["role"] not in allowed:
        raise LedgerError(
            "FORBIDDEN_ROLE",
            f"当前角色 ({sess['role']}) 无权执行该操作，需要角色: {', '.join(allowed)}",
            403,
        )


# =============================================================================
# Request Schemas
# =============================================================================

class CreateAutoPlanRequest(BaseModel):
    plan_type: str = "fixed"
    amount_fen: int = Field(default=200_000, ge=0)
    reserve_fen: int = Field(default=300_000, ge=0)
    next_scheduled_date: str = "2027-02-05"
    allow_catchup: bool = False
    config: Dict[str, Any] = Field(default_factory=dict)
    seed_walkthrough_occurrences: bool = False


class AutoSavingsPreviewRequest(BaseModel):
    balance_fen: Optional[int] = 420_000
    reserve_fen: int = 300_000
    threshold_fen: int = 10_000
    max_transfer_fen: int = 120_000
    feed_connected: bool = True
    paycheck_amount_fen: Optional[int] = None
    card_spend_fen: Optional[int] = None
    roundup_pending_fen: int = 460
    roundup_threshold_fen: int = 500
    month_end_surplus_fen: Optional[int] = None
    next_month_day1_rent_fen: int = 0
    next_month_day5_payday_fen: int = 0


class CreateInvitationRequest(BaseModel):
    invitee_principal: str = Field(..., min_length=1)
    proposed_scope: str = "commitment_only"


class CreateGrantRequest(BaseModel):
    household_id: str = Field(..., min_length=1)
    grantee_principal: str = Field(..., min_length=1)
    grant_scope: str = "summary_only"
    target_account_id: Optional[str] = None
    target_goal_id: Optional[str] = None
    max_amount_fen: Optional[int] = None


class ScopeComparisonRequest(BaseModel):
    calculator: str = "mortgage_prepay"
    params: Dict[str, Any] = Field(default_factory=dict)


class ScopeProjectionRequest(BaseModel):
    goal_id: str = "goal_01"
    goal_type: str = "small_savings"
    target_fen: int = Field(default=300_000, ge=0)
    horizon_years: float = Field(default=2.0, gt=0)
    initial_principal_fen: int = Field(default=50_000, ge=0)
    current_monthly_fen: int = Field(default=10_000, ge=0)
    willingness_max_drawdown: Optional[float] = None
    investable_assets_fen: Optional[int] = None
    rigid_obligations_3m_fen: int = 0
    income_stable: bool = True
    emergency_months_funded: float = 6.0


class AllocationPreviewRequest(BaseModel):
    holdings_fen: Dict[str, int] = Field(default_factory=dict)
    target_weights: Dict[str, float] = Field(default_factory=lambda: {"EQ": 0.6, "FI": 0.4})
    inflow_fen: int = 0
    direct_stocks_fen: Dict[str, int] = Field(default_factory=dict)
    etf_holdings_fen: Dict[str, int] = Field(default_factory=dict)
    etf_constituents: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    employer_ticker: str = ""
    restricted_tickers: List[str] = Field(default_factory=list)
    self_directed_locked: List[str] = Field(default_factory=list)
    jurisdiction: Optional[str] = None
    account_type: str = "taxable"
    unrealized_loss_fen: int = 0
    external_trades_known: bool = True
    include_multi_strategy: bool = False
    max_equity_cap: float = 0.7
    min_defensive_weight: float = 0.25


class ExitPathRequest(BaseModel):
    exit_path: str = Field(..., min_length=1)
    pending_settlements_fen: int = 0
    unvested_bonus_fen: int = 0


class CreateExperimentRequest(BaseModel):
    title: str = Field(..., min_length=1)
    config: Dict[str, Any] = Field(default_factory=dict)


class MountModelRequest(BaseModel):
    adapter_ref: Optional[str] = None
    expected_sha256: Optional[str] = None


# =============================================================================
# 1. Auto-Savings & Plans (`auto_savings.py` + SQLite)
# =============================================================================

@router.get("/accounts/{account_id}/plans")
async def list_plans_route(
    account_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        plans = list_auto_plans(_ledger(), tok or "", account_id)
        return _ok({"plans": plans}, request_id=req_id, resource_id=account_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/plans")
async def create_plan_route(
    account_id: str,
    req: CreateAutoPlanRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = create_auto_plan(
            _ledger(),
            tok or "",
            account_id,
            plan_type=req.plan_type,
            amount_fen=req.amount_fen,
            reserve_fen=req.reserve_fen,
            next_scheduled_date=req.next_scheduled_date,
            allow_catchup=req.allow_catchup,
            config=req.config,
            seed_walkthrough_occurrences=req.seed_walkthrough_occurrences,
        )
        return _ok(res, request_id=req_id, resource_id=res["plan_id"])
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/plans/{plan_id}/pause")
async def pause_plan_route(
    plan_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = pause_auto_plan(_ledger(), tok or "", plan_id)
        return _ok(res, request_id=req_id, resource_id=plan_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/plans/{plan_id}/resume")
async def resume_plan_route(
    plan_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = resume_auto_plan(_ledger(), tok or "", plan_id)
        return _ok(res, request_id=req_id, resource_id=plan_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/occurrences/{occurrence_id}/skip")
async def skip_occurrence_route(
    occurrence_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = skip_or_cancel_occurrence(_ledger(), tok or "", occurrence_id, action="SKIP")
        return _ok(res, request_id=req_id, resource_id=occurrence_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/occurrences/{occurrence_id}/cancel")
async def cancel_occurrence_route(
    occurrence_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        res = skip_or_cancel_occurrence(_ledger(), tok or "", occurrence_id, action="CANCEL")
        return _ok(res, request_id=req_id, resource_id=occurrence_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/auto-savings/preview")
async def auto_savings_preview_route(
    account_id: str,
    req: AutoSavingsPreviewRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        _ledger().get_snapshot(tok or "", account_id)
        sweep = evaluate_surplus_sweep(
            req.balance_fen,
            reserve_fen=req.reserve_fen,
            threshold_fen=req.threshold_fen,
            max_transfer_fen=req.max_transfer_fen,
            feed_connected=req.feed_connected,
        )
        paycheck = None
        if req.paycheck_amount_fen is not None:
            splitter = PaycheckSplitter()
            paycheck = splitter.process_income("preview_paycheck", req.paycheck_amount_fen, income_type="salary")
        roundup = None
        if req.card_spend_fen is not None:
            ru = RoundUpEngine(
                funding_account_id=account_id,
                trigger_threshold_fen=req.roundup_threshold_fen,
                initial_pending_fen=req.roundup_pending_fen,
            )
            roundup = ru.process_card_tx("preview_tx", "card_preview", req.card_spend_fen, settled=True)
        rolling = None
        if req.month_end_surplus_fen is not None:
            rolling = evaluate_cross_month_rolling(
                month_end_surplus_fen=req.month_end_surplus_fen,
                next_month_day1_rent_fen=req.next_month_day1_rent_fen,
                next_month_day5_payday_fen=req.next_month_day5_payday_fen,
            )
        return _ok(
            {
                "preview_only": True,
                "mutated": False,
                "surplus_sweep": sweep,
                "paycheck_split": paycheck,
                "round_up": roundup,
                "cross_month_rolling": rolling,
            },
            request_id=req_id,
            resource_id=account_id,
            execution_mode="local_preview",
        )
    except LedgerError as exc:
        return _err(exc, req_id)


# =============================================================================
# 2. Family Invitations, Grants, Revoke & Scoped Summary (`family_engine.py`)
# =============================================================================

@router.post("/households/{household_id}/invitations")
async def create_invitation_route(
    household_id: str,
    req: CreateInvitationRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            hh = conn.execute("SELECT * FROM households WHERE household_id = ?", (household_id,)).fetchone()
            if not hh:
                raise LedgerError("NOT_FOUND", "家庭不存在或无权访问", 404)
            if (hh["tenant_id"] or "default") != sess["tenant_id"]:
                raise LedgerError("FORBIDDEN_TENANT", "无权跨组织发起邀请", 403)
            if sess["role"] != "system" and hh["household_id"] not in sess["allowed_households"]:
                raise LedgerError("FORBIDDEN", "无权邀请进入该家庭", 403)
            inv_id = new_id("inv")
            now_utc = to_utc_iso(DEFAULT_SIMULATED_CLOCK)
            conn.execute(
                """
                INSERT INTO family_invitations(
                    invitation_id, household_id, inviter_principal, invitee_principal,
                    proposed_scope, status, created_at, updated_at, schema_version
                ) VALUES (?,?,?,?,?,'PENDING',?,?,?)
                """,
                (inv_id, household_id, sess["principal"], req.invitee_principal, req.proposed_scope, now_utc, now_utc, "ledger.v1"),
            )
        return _ok(
            {
                "invitation_id": inv_id,
                "household_id": household_id,
                "inviter_principal": sess["principal"],
                "invitee_principal": req.invitee_principal,
                "proposed_scope": req.proposed_scope,
                "status": "PENDING",
                "requires_recipient_consent": True,
            },
            request_id=req_id,
            resource_id=inv_id,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/invitations/{invitation_id}/accept")
async def accept_invitation_route(
    invitation_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            inv = conn.execute("SELECT * FROM family_invitations WHERE invitation_id = ?", (invitation_id,)).fetchone()
            if not inv:
                raise LedgerError("INVITATION_NOT_FOUND", "邀请不存在", 404)
            if inv["invitee_principal"] != sess["principal"]:
                raise LedgerError("FORBIDDEN", "仅受邀人本人可接受邀请", 403)
            now_utc = to_utc_iso(DEFAULT_SIMULATED_CLOCK)
            conn.execute("UPDATE family_invitations SET status = 'ACCEPTED', updated_at = ? WHERE invitation_id = ?", (now_utc, invitation_id))
            mem_id = new_id("mem")
            conn.execute(
                """
                INSERT INTO memberships(membership_id, household_id, principal, role, valid_from, valid_to, created_at, schema_version)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (mem_id, inv["household_id"], sess["principal"], sess["role"], now_utc, "2027-12-23T01:30:00Z", now_utc, "ledger.v1"),
            )
            ldg._grant_session_scope_tx(conn, sess["token"], inv["household_id"], None)
        return _ok(
            {
                "invitation_id": invitation_id,
                "membership_id": mem_id,
                "household_id": inv["household_id"],
                "status": "ACCEPTED",
                "personal_assets_migrated": False,
            },
            request_id=req_id,
            resource_id=mem_id,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/memberships/{membership_id}/grants")
async def create_grant_route(
    membership_id: str,
    req: CreateGrantRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    if req.grant_scope not in ("commitment_only", "goal_only", "summary_only", "dual_sign"):
        return _error_json("INVALID_GRANT_SCOPE", f"非法授权范围: {req.grant_scope}", 422, req_id)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            if sess["role"] != "system" and req.household_id not in sess["allowed_households"]:
                raise LedgerError("FORBIDDEN", "无权为该家庭创建授权", 403)
            gid = new_id("grt")
            now_utc = to_utc_iso(DEFAULT_SIMULATED_CLOCK)
            conn.execute(
                """
                INSERT INTO family_grants(
                    grant_id, household_id, membership_id, grantor_principal, grantee_principal,
                    grant_scope, target_account_id, target_goal_id, max_amount_fen,
                    status, created_at, revoked_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,'ACTIVE',?,NULL,?)
                """,
                (
                    gid, req.household_id, membership_id, sess["principal"], req.grantee_principal,
                    req.grant_scope, req.target_account_id, req.target_goal_id, req.max_amount_fen,
                    now_utc, "ledger.v1",
                ),
            )
        return _ok(
            {
                "grant_id": gid,
                "membership_id": membership_id,
                "household_id": req.household_id,
                "grant_scope": req.grant_scope,
                "status": "ACTIVE",
            },
            request_id=req_id,
            resource_id=gid,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/grants/{grant_id}/revoke")
async def revoke_grant_route(
    grant_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            g = conn.execute("SELECT * FROM family_grants WHERE grant_id = ?", (grant_id,)).fetchone()
            if not g:
                raise LedgerError("GRANT_NOT_FOUND", "授权不存在", 404)
            if sess["role"] != "system" and sess["principal"] not in (g["grantor_principal"], g["grantee_principal"]):
                raise LedgerError("FORBIDDEN", "无权撤销他人授权", 403)
            now_utc = to_utc_iso(DEFAULT_SIMULATED_CLOCK)
            conn.execute("UPDATE family_grants SET status = 'REVOKED', revoked_at = ? WHERE grant_id = ?", (now_utc, grant_id))
        return _ok(
            {"grant_id": grant_id, "status": "REVOKED", "future_actions_invalidated": True},
            request_id=req_id,
            resource_id=grant_id,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/scopes/{scope_id}/summary")
async def get_scope_summary_route(
    scope_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    """
    Returns authorized scope totals + completeness + hidden_account_count.
    STRICT ANTI-INFERENCE: unauthorized account balances are NEVER included or derivable!
    """
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        with ldg._read_conn() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            # Scope can be a household_id OR a personal account_id
            hh_accts = conn.execute("SELECT * FROM accounts WHERE household_id = ?", (scope_id,)).fetchall()
            if hh_accts:
                hh_row = conn.execute("SELECT * FROM households WHERE household_id = ?", (scope_id,)).fetchone()
                if hh_row and (hh_row["tenant_id"] or "default") != sess["tenant_id"]:
                    raise LedgerError("FORBIDDEN_TENANT", "无权跨组织查看家庭汇总", 403)
                is_owner = (hh_row["owner_ref"] == sess["principal"]) if hh_row else False
                authorized_accts = []
                hidden_count = 0
                for a in hh_accts:
                    has_direct = (
                        sess["role"] == "system"
                        or is_owner
                        or (
                            conn.execute(
                                "SELECT 1 FROM account_scopes WHERE account_id = ? AND principal = ?",
                                (a["account_id"], sess["principal"]),
                            ).fetchone()
                            is not None
                        )
                        or (
                            conn.execute(
                                "SELECT 1 FROM family_grants WHERE household_id = ? AND grantee_principal = ? AND target_account_id = ? AND status = 'ACTIVE' AND grant_scope IN ('summary_only','dual_sign')",
                                (scope_id, sess["principal"], a["account_id"]),
                            ).fetchone()
                            is not None
                        )
                    )
                    if has_direct:
                        authorized_accts.append(a)
                    else:
                        hidden_count += 1
                if not authorized_accts and hidden_count > 0:
                    raise LedgerError("FORBIDDEN", "当前范围无可见账户余额授权", 403)
                visible_cash_fen = 0
                visible_nw_fen = 0
                visible_ids: List[str] = []
                for a in authorized_accts:
                    snap = ldg._compute_snapshot_tx(conn, a["account_id"])
                    visible_cash_fen += int(snap["available_cash_fen"])
                    visible_nw_fen += int(snap["net_worth_fen"])
                    visible_ids.append(a["account_id"])
                return _ok(
                    {
                        "scope_id": scope_id,
                        "scope_kind": "household",
                        "visible_account_ids": visible_ids,
                        "visible_account_count": len(visible_ids),
                        "hidden_account_count": hidden_count,
                        "completeness": "complete" if hidden_count == 0 else "partial_authorized_only",
                        "anti_inference_protected": True,
                        "visible_available_cash_fen": visible_cash_fen,
                        "visible_net_worth_fen": visible_nw_fen,
                        "household_total_disclosed": hidden_count == 0,
                    },
                    request_id=req_id,
                    resource_id=scope_id,
                )

            # Fallback: account_id scope
            acct = ldg._authorize_account_tx(conn, sess, scope_id)
            snap = ldg._compute_snapshot_tx(conn, acct["account_id"])
            return _ok(
                {
                    "scope_id": scope_id,
                    "scope_kind": "personal_account",
                    "visible_account_ids": [acct["account_id"]],
                    "visible_account_count": 1,
                    "hidden_account_count": 0,
                    "completeness": "complete",
                    "anti_inference_protected": True,
                    "visible_available_cash_fen": int(snap["available_cash_fen"]),
                    "visible_net_worth_fen": int(snap["net_worth_fen"]),
                    "household_total_disclosed": True,
                },
                request_id=req_id,
                resource_id=scope_id,
            )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/scopes/{scope_id}/comparisons")
async def scope_comparisons_route(
    scope_id: str,
    req: ScopeComparisonRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        with _ledger()._read_conn() as conn:
            _ledger()._authenticate_tx(conn, tok)
        calc = req.calculator
        p = req.params
        if calc == "mortgage_prepay":
            result = compute_mortgage_prepayment(**p)
        elif calc == "medical_liquidity":
            result = plan_current_month_medical_liquidity(**p)
        elif calc == "enterprise_shock":
            result = simulate_correlated_household_shock(**p)
        elif calc == "joint_goal_probability":
            result = compute_joint_goal_probabilities(**p)
        elif calc == "joint_budget":
            result = allocate_joint_budget(**p)
        else:
            return _error_json("UNKNOWN_CALCULATOR", f"未知对比计算器: {calc}", 422, req_id)
        return _ok({"scope_id": scope_id, "calculator": calc, "result": result}, request_id=req_id, resource_id=scope_id)
    except LedgerError as exc:
        return _err(exc, req_id)
    except (TypeError, ValueError) as exc:
        return _error_json("INVALID_CALCULATOR_PARAMS", str(exc), 422, req_id)


# =============================================================================
# 3. Personal Wealth Projections & Allocations Preview (`personal_wealth.py`)
# =============================================================================

@router.post("/scopes/{scope_id}/projections")
async def scope_projections_route(
    scope_id: str,
    req: ScopeProjectionRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        with _ledger()._read_conn() as conn:
            _ledger()._authenticate_tx(conn, tok)
        goal_plan = build_goal_plan(
            goal_id=req.goal_id,
            goal_type=req.goal_type,
            target_fen=req.target_fen,
            horizon_years=req.horizon_years,
            initial_principal_fen=req.initial_principal_fen,
        )
        gap_fen = max(0, req.target_fen - req.initial_principal_fen)
        horizon_months = max(1, int(round(req.horizon_years * 12)))
        funding_options = solve_goal_funding_options(
            target_gap_fen=gap_fen,
            horizon_months=horizon_months,
            current_monthly_fen=req.current_monthly_fen,
        )
        risk_assessment = None
        if req.willingness_max_drawdown is not None and req.investable_assets_fen is not None:
            risk_assessment = assess_willingness_capacity_budget(
                willingness_max_drawdown=req.willingness_max_drawdown,
                investable_assets_fen=req.investable_assets_fen,
                rigid_obligations_3m_fen=req.rigid_obligations_3m_fen,
                income_stable=req.income_stable,
                emergency_months_funded=req.emergency_months_funded,
            )
        return _ok(
            {
                "scope_id": scope_id,
                "goal_plan": goal_plan,
                "funding_options": funding_options,
                "risk_assessment": risk_assessment,
            },
            request_id=req_id,
            resource_id=scope_id,
            execution_mode="backend_quant",
        )
    except LedgerError as exc:
        return _err(exc, req_id)
    except ValueError as exc:
        return _error_json("INVALID_PROJECTION_PARAMS", str(exc), 422, req_id)


@router.post("/scopes/{scope_id}/allocations/preview")
async def allocations_preview_route(
    scope_id: str,
    req: AllocationPreviewRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        with _ledger()._read_conn() as conn:
            _ledger()._authenticate_tx(conn, tok)
        rebal = (
            inflow_only_rebalance(req.holdings_fen, req.target_weights, req.inflow_fen)
            if req.holdings_fen
            else None
        )
        lookthrough = None
        if req.direct_stocks_fen or req.etf_holdings_fen:
            lookthrough = lookthrough_exposure_and_restricted_check(
                direct_stocks_fen=req.direct_stocks_fen,
                etf_holdings_fen=req.etf_holdings_fen,
                etf_constituents=req.etf_constituents,
                employer_ticker=req.employer_ticker,
                restricted_tickers=req.restricted_tickers,
                self_directed_locked=req.self_directed_locked,
            )
        tlh = None
        if req.jurisdiction:
            tlh = evaluate_tlh_conditional(
                jurisdiction=req.jurisdiction,
                account_type=req.account_type,
                has_tax_lot_history=True,
                unrealized_loss_fen=req.unrealized_loss_fen,
                external_trades_known=req.external_trades_known,
            )
        multi = None
        if req.include_multi_strategy:
            multi = compare_multi_strategies_and_conflicts(
                max_equity_cap=req.max_equity_cap,
                min_defensive_weight=req.min_defensive_weight,
            )
        return _ok(
            {
                "preview_only": True,
                "mutated": False,
                "scope_id": scope_id,
                "inflow_rebalance": rebal,
                "lookthrough": lookthrough,
                "tlh": tlh,
                "multi_strategy": multi,
            },
            request_id=req_id,
            resource_id=scope_id,
            execution_mode="local_preview",
        )
    except LedgerError as exc:
        return _err(exc, req_id)


# =============================================================================
# 4. Commercial, PIT Products/Rules, Fees, Decisions, Statements, Followups & Exit Paths
# =============================================================================

_CATALOG_PRODUCTS = [
    {"id": "510300.SH", "name": "沪深300ETF", "currency": "CNY", "status": "open", "min_order_fen": 10000, "effective_from": "2020-01-01", "fee_bps": 10, "client_fee_bps": 15, "kickback_bps": 0, "ter_bps": 15, "expected_net_return_bps": 650},
    {"id": "511010.SH", "name": "国债ETF", "currency": "CNY", "status": "open", "min_order_fen": 10000, "effective_from": "2020-01-01", "fee_bps": 5, "client_fee_bps": 5, "kickback_bps": 0, "ter_bps": 15, "expected_net_return_bps": 280},
    {"id": "FUND_HIGH_FEE", "name": "高费率主动混合", "currency": "CNY", "status": "open", "min_order_fen": 10000, "effective_from": "2020-01-01", "fee_bps": 150, "client_fee_bps": 150, "kickback_bps": 50, "ter_bps": 150, "expected_net_return_bps": 520},
    {"id": "FUND_FUTURE", "name": "未生效新发基金", "currency": "CNY", "status": "open", "min_order_fen": 10000, "effective_from": "2028-01-01", "fee_bps": 10, "client_fee_bps": 10, "kickback_bps": 0, "ter_bps": 10, "expected_net_return_bps": 400},
]


@router.get("/products")
async def list_products_route(
    as_of_date: str = Query(default="2026-12-23"),
    currency: str = Query(default="CNY"),
    order_amount_fen: int = Query(default=100_000, ge=0),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    res = filter_product_eligibility_pit(
        _CATALOG_PRODUCTS,
        as_of_date=as_of_date,
        account_currency=currency,
        order_amount_fen=order_amount_fen,
    )
    return _ok(res, request_id=req_id, resource_id="products_pit", origin=["historical", "synthetic"])


@router.get("/rules/as-of")
async def get_rules_as_of_route(
    as_of_date: str = Query(default="2026-12-23"),
    instrument_id: str = Query(default="510300.SH"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    fee_bps = 60 if as_of_date < "2024-11-20" else 20 if as_of_date < "2025-06-01" else 10
    return _ok(
        {
            "as_of_date": as_of_date,
            "instrument_id": instrument_id,
            "redemption_fee_bps": fee_bps,
            "settlement_cycle": "T+1",
            "calendar_id": "CN_SSE_2026",
            "tax_module_enabled": False,
        },
        request_id=req_id,
        resource_id=f"rule:{instrument_id}:{as_of_date}",
        origin=["historical"],
    )


@router.get("/fees/quote")
async def get_fees_quote_route(
    balance_fen: int = Query(default=1_000_000, ge=0),
    monthly_flat_fen: int = Query(default=400, ge=0),
    annual_ad_valorem_pct: str = Query(default="0.25"),
    candidate_fee_bps: int = Query(default=10, ge=0),
    current_fee_bps: int = Query(default=5, ge=0),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    cmp_models = compare_service_fee_models(
        balance_fen=balance_fen,
        monthly_flat_fen=monthly_flat_fen,
        annual_ad_valorem_pct=annual_ad_valorem_pct,
    )
    ranked = rank_products_fiduciary([
        {
            "product_id": p["id"],
            "expected_gross_return_bps": p["expected_net_return_bps"] + p["client_fee_bps"],
            "client_fee_bps": p["client_fee_bps"],
            "backend_rebate_bps": p.get("kickback_bps", 0),
        }
        for p in _CATALOG_PRODUCTS[:3]
    ])
    # Preserve negative fee diff honestly (NEVER clamp negative diff to 0!)
    estimated_saving_bps = current_fee_bps - candidate_fee_bps
    estimated_saving_fen = int((balance_fen * estimated_saving_bps) // 10_000)
    return _ok(
        {
            "fee_model_comparison": cmp_models,
            "fiduciary_product_ranking": ranked,
            "switch_fee_diff_bps": estimated_saving_bps,
            "switch_fee_diff_fen": estimated_saving_fen,
            "negative_fee_diff_preserved": True,
        },
        request_id=req_id,
        resource_id="fee_quote",
    )


@router.get("/decisions/{decision_id}")
async def get_decision_detail_route(
    decision_id: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    try:
        with ldg._read_conn() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            prop = conn.execute("SELECT * FROM proposals WHERE proposal_id = ?", (decision_id,)).fetchone()
            if not prop:
                raise LedgerError("DECISION_NOT_FOUND", "决策/提案记录不存在", 404)
            ldg._authorize_account_tx(conn, sess, prop["account_id"])
            opts = [dict(o) for o in conn.execute("SELECT * FROM proposal_options WHERE proposal_id = ?", (decision_id,)).fetchall()]
            revs = [dict(r) for r in conn.execute("SELECT * FROM approvals WHERE proposal_id = ?", (decision_id,)).fetchall()]
            chcs = [dict(c) for c in conn.execute("SELECT * FROM choices WHERE proposal_id = ?", (decision_id,)).fetchall()]
        return _ok(
            {
                "decision_id": decision_id,
                "account_id": prop["account_id"],
                "status": prop["status"],
                "basis": json.loads(prop["basis_json"]),
                "net_gap_fen": prop["net_gap_fen"],
                "options": opts,
                "approvals": revs,
                "choices": chcs,
                "digest": prop["digest"],
            },
            request_id=req_id,
            resource_id=decision_id,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/statements")
async def get_statements_route(
    account_id: str = Query(..., min_length=1),
    format: str = Query(default="json"),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        ldg_data = _ledger().get_ledger(tok or "", account_id)
        if format.lower() == "csv":
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=["entry_id", "journal_id", "currency", "side", "balance_key", "amount_fen", "source_id"])
            w.writeheader()
            for e in ldg_data["entries"]:
                w.writerow({
                    "entry_id": e["entry_id"],
                    "journal_id": e["journal_id"],
                    "currency": e["currency"],
                    "side": e["side"],
                    "balance_key": e["balance_key"],
                    "amount_fen": e["amount_fen"],
                    "source_id": e["source_id"],
                })
            return PlainTextResponse(
                content=buf.getvalue(),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="statement_{account_id}.csv"'},
            )
        return _ok(
            {
                "account_id": account_id,
                "all_journals_balanced": ldg_data["all_journals_balanced"],
                "entry_count": len(ldg_data["entries"]),
                "entries": ldg_data["entries"],
                "fills": ldg_data["fills"],
                "settlements": ldg_data["settlements"],
            },
            request_id=req_id,
            resource_id=account_id,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/followups")
async def get_followups_route(
    account_id: str = Query(..., min_length=1),
    elapsed_days: int = Query(default=95, ge=0),
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        _ledger().get_snapshot(tok or "", account_id)
        items = []
        for h in (30, 90, 365):
            items.append({
                "horizon_days": h,
                "status": "READY" if elapsed_days >= h else "PENDING",
                "observation_kind": "SIMULATED" if elapsed_days >= h else "IMMATURE",
                "account_id": account_id,
                "note_cn": f"{h}日模拟时钟复访已完成" if elapsed_days >= h else f"{h}日观察窗口尚未届满（当前 {elapsed_days} 日）",
            })
        return _ok({"account_id": account_id, "elapsed_days": elapsed_days, "followups": items}, request_id=req_id, resource_id=account_id)
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/accounts/{account_id}/exit-paths")
async def exit_paths_route(
    account_id: str,
    req: ExitPathRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        res = execute_client_exit_path(
            req.exit_path,
            pending_settlements_fen=req.pending_settlements_fen,
            unvested_bonus_fen=req.unvested_bonus_fen,
        )
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            acct = ldg._authorize_account_tx(conn, sess, account_id)
            exit_id = new_id("ext")
            now_utc = to_utc_iso(acct["clock_at"])
            conn.execute(
                """
                INSERT INTO exit_requests(
                    exit_id, household_id, account_id, principal, exit_path,
                    pending_settlements_fen, unvested_bonus_fen, result_json, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    exit_id, acct["household_id"], account_id, sess["principal"], req.exit_path,
                    req.pending_settlements_fen, req.unvested_bonus_fen, json.dumps(res, ensure_ascii=False),
                    now_utc, "ledger.v1",
                ),
            )
        return _ok({"exit_id": exit_id, **res}, request_id=req_id, resource_id=exit_id)
    except LedgerError as exc:
        return _err(exc, req_id)
    except ValueError as exc:
        return _error_json("INVALID_EXIT_PATH", str(exc), 422, req_id)


# =============================================================================
# 5. Researcher-Only Experiments & Model Registry (`model_registry.py`)
# =============================================================================

@router.post("/experiments")
async def create_experiment_route(
    req: CreateExperimentRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    try:
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            _require_role(sess, ("researcher", "system"))
            exp_id = new_id("exp")
            now_utc = to_utc_iso(DEFAULT_SIMULATED_CLOCK)
            conn.execute(
                """
                INSERT INTO research_experiments(
                    experiment_id, title, created_by, status, config_json,
                    result_json, version, created_at, updated_at, schema_version
                ) VALUES (?,?,?,'DRAFT',?,'{}',1,?,?,?)
                """,
                (exp_id, req.title, sess["principal"], json.dumps(req.config, ensure_ascii=False), now_utc, now_utc, "ledger.v1"),
            )
        return _ok(
            {"experiment_id": exp_id, "title": req.title, "status": "DRAFT", "isolated_from_client_ledger": True},
            request_id=req_id,
            resource_id=exp_id,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.post("/experiments/{experiment_id}/{action}")
async def experiment_action_route(
    experiment_id: str,
    action: str,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    if action not in ("replay", "publish", "rollback"):
        return _error_json("INVALID_EXPERIMENT_ACTION", f"不支持的实验操作: {action}", 422, req_id)
    tok = _extract_token(authorization, x_session_token)
    ldg = _ledger()
    ensure_platform_v2_tables(ldg)
    next_status = {"replay": "REPLAYED", "publish": "PUBLISHED", "rollback": "ROLLED_BACK"}[action]
    try:
        with ldg._write_tx() as conn:
            sess = ldg._authenticate_tx(conn, tok)
            _require_role(sess, ("researcher", "system"))
            row = conn.execute("SELECT * FROM research_experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
            if not row:
                raise LedgerError("EXPERIMENT_NOT_FOUND", "实验记录不存在", 404)
            now_utc = to_utc_iso(DEFAULT_SIMULATED_CLOCK)
            new_ver = int(row["version"]) + 1
            conn.execute(
                "UPDATE research_experiments SET status = ?, version = ?, updated_at = ? WHERE experiment_id = ?",
                (next_status, new_ver, now_utc, experiment_id),
            )
        return _ok(
            {"experiment_id": experiment_id, "action": action, "status": next_status, "version": new_ver, "isolated_from_client_ledger": True},
            request_id=req_id,
            resource_id=experiment_id,
            version=new_ver,
        )
    except LedgerError as exc:
        return _err(exc, req_id)


@router.get("/models/registry")
async def get_models_registry_route(
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    info = verify_all_registered_models()
    ctrl = _get_mount_controller()
    return _ok(
        {
            "active_status": ctrl.current_status().to_dict(),
            "registered": info,
            "v4_corpus_trained": False,
        },
        request_id=req_id,
        resource_id="model_registry",
    )


@router.post("/models/mount")
async def mount_model_route(
    req: MountModelRequest,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        with _ledger()._read_conn() as conn:
            sess = _ledger()._authenticate_tx(conn, tok)
            _require_role(sess, ("researcher", "system"))
        ctrl = _get_mount_controller()
        resolved = ctrl.validate_and_record_mount(req.adapter_ref, expected_sha256=req.expected_sha256)
        return _ok(
            {
                "active_status": ctrl.current_status().to_dict(),
                "resolved_adapter": resolved.to_dict() if resolved else None,
            },
            request_id=req_id,
            resource_id=req.adapter_ref or "base",
        )
    except LedgerError as exc:
        return _err(exc, req_id)
    except ModelRegistryError as exc:
        return _error_json(type(exc).__name__, str(exc), 400, req_id)


@router.post("/models/rollback")
async def rollback_model_route(
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-Id"),
) -> Any:
    req_id = x_request_id or new_id("req")
    tok = _extract_token(authorization, x_session_token)
    try:
        with _ledger()._read_conn() as conn:
            sess = _ledger()._authenticate_tx(conn, tok)
            _require_role(sess, ("researcher", "system"))
        ctrl = _get_mount_controller()
        ctrl.rollback_to_base()
        return _ok({"active_status": ctrl.current_status().to_dict()}, request_id=req_id, resource_id="base")
    except LedgerError as exc:
        return _err(exc, req_id)
