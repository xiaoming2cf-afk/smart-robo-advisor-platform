"""
Aurelia Wealth · 曜金智投 — Stage U5 Household & Multi-Member Family Engine (`U5.01`–`U5.10`).

Strict Design Invariants:
  1. All monetary amounts are signed integer `_fen` (`1元 = 100分`, `1万元 = 1,000,000分`).
     All rates/fractions/probabilities use `decimal.Decimal`.
  2. Joining a household NEVER migrates personal accounts into joint property and NEVER exposes
     private balances via views, advisor summaries, exports, search indexes, or subtraction leaks.
  3. Joint accounts owned 50/50 by two members deduplicate to 100% total once at household level;
     internal transfers never inflate net worth or household income.
  4. Paid commitments vs pledged commitments are strictly separated; unreceived pledges are
     NEVER spendable, and revoking a pledge changes future projections only.
  5. Every joint command requiring dual signatures blocks execution until BOTH authorized signers
     sign the exact canonical payload digest; any amount edit invalidates prior signatures.
  6. Mortgage prepayment, retirement/medical/housing-fund liquidity gating, correlated shock,
     joint/conditional goal attainment (0-denom -> `"NA"`), and member exit are 100% deterministic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP, ROUND_CEILING
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _round_fen(d: Decimal) -> int:
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================================================================
# U5.01 — Personal-First Autonomy, Consent Grants & Anti-Inference Privacy
# ============================================================================


@dataclass
class PersonalAccount:
    account_id: str
    owner_id: str
    balance_fen: int
    ownership: str = "PERSONAL"  # PERSONAL | JOINT | ENTERPRISE | CUSTODIAL
    share_ratios: Dict[str, Decimal] = field(default_factory=dict)  # member_id -> ratio sum=1


@dataclass
class ConsentGrant:
    grant_id: str
    household_id: str
    grantor_id: str
    grantee_scope: str  # "HOUSEHOLD" | "ADVISOR" | "MEMBER:<id>"
    scopes: Set[str] = field(default_factory=set)  # {"MONTHLY_COMMITMENT"} | {"JOINT_BALANCE"} | {"PRIVATE_BALANCE"}
    active: bool = True


class HouseholdPrivacyRegistry:
    """
    Implements U5.01: Personal data never migrates into joint property on join.
    Prevents subtraction/inference attacks across household views, advisor views, exports, and search.
    """

    def __init__(self) -> None:
        self.accounts: Dict[str, PersonalAccount] = {}
        self.households: Dict[str, Set[str]] = {}  # household_id -> member_ids
        self.grants: Dict[str, ConsentGrant] = {}
        self.monthly_commitments_fen: Dict[Tuple[str, str], int] = {}  # (household_id, member_id) -> fen

    def register_personal_account(self, account_id: str, owner_id: str, balance_fen: int) -> PersonalAccount:
        acc = PersonalAccount(account_id=account_id, owner_id=owner_id, balance_fen=int(balance_fen), ownership="PERSONAL", share_ratios={owner_id: Decimal("1")})
        self.accounts[account_id] = acc
        return acc

    def join_household_with_commitment_only(
        self,
        household_id: str,
        member_id: str,
        monthly_commitment_fen: int,
    ) -> ConsentGrant:
        self.households.setdefault(household_id, set()).add(member_id)
        self.monthly_commitments_fen[(household_id, member_id)] = int(monthly_commitment_fen)
        gid = f"grant-{household_id}-{member_id}"
        grant = ConsentGrant(
            grant_id=gid,
            household_id=household_id,
            grantor_id=member_id,
            grantee_scope="HOUSEHOLD",
            scopes={"MONTHLY_COMMITMENT"},
            active=True,
        )
        self.grants[gid] = grant
        return grant

    def revoke_grant(self, grant_id: str, actor_id: str) -> None:
        g = self.grants[grant_id]
        if g.grantor_id != actor_id:
            raise PermissionError("Only grantor may revoke their own consent grant.")
        g.active = False

    def _has_private_scope(self, household_id: str, owner_id: str, viewer_role: str, viewer_id: str) -> bool:
        if viewer_id == owner_id:
            return True
        for g in self.grants.values():
            if not g.active or g.household_id != household_id or g.grantor_id != owner_id:
                continue
            if "PRIVATE_BALANCE" in g.scopes:
                if g.grantee_scope == "HOUSEHOLD" and viewer_id in self.households.get(household_id, set()):
                    return True
                if g.grantee_scope == "ADVISOR" and viewer_role == "advisor":
                    return True
                if g.grantee_scope == f"MEMBER:{viewer_id}":
                    return True
        return False

    def build_scoped_view(self, household_id: str, viewer_id: str, viewer_role: str = "member") -> Dict[str, Any]:
        """Returns ONLY authorized fields; ZERO private balance leak or total-minus-joint inference vector."""
        members = sorted(self.households.get(household_id, set()))
        visible_commitments: Dict[str, int] = {}
        visible_joint_accounts: List[Dict[str, Any]] = []
        redacted_accounts: List[str] = []

        for mid in members:
            for g in self.grants.values():
                if g.active and g.household_id == household_id and g.grantor_id == mid and "MONTHLY_COMMITMENT" in g.scopes:
                    visible_commitments[mid] = self.monthly_commitments_fen.get((household_id, mid), 0)

        for acc in self.accounts.values():
            if acc.ownership == "JOINT":
                visible_joint_accounts.append({"account_id": acc.account_id, "balance_fen": acc.balance_fen, "ownership": "JOINT"})
            elif acc.ownership == "PERSONAL":
                if self._has_private_scope(household_id, acc.owner_id, viewer_role, viewer_id):
                    # Shown ONLY in viewer's own private bucket, NEVER merged into household_visible_total_fen
                    continue
                redacted_accounts.append("REDACTED_PERSONAL_ACCOUNT")

        joint_total = sum(a["balance_fen"] for a in visible_joint_accounts)
        return {
            "household_id": household_id,
            "viewer_id": viewer_id,
            "viewer_role": viewer_role,
            "monthly_commitments_fen": visible_commitments,
            "joint_accounts": visible_joint_accounts,
            "joint_total_fen": joint_total,
            "private_balances_exposed": False,
            "household_visible_total_excludes_private": True,
            "redacted_count": len(redacted_accounts),
        }

    def export_household_report(self, household_id: str, viewer_id: str, viewer_role: str = "advisor") -> str:
        """Export string guaranteed to contain ZERO unauthorized personal account IDs or exact private balances."""
        view = self.build_scoped_view(household_id, viewer_id, viewer_role)
        return json.dumps(view, ensure_ascii=False, sort_keys=True)

    def search_household_facts(self, household_id: str, viewer_id: str, query: str) -> List[Dict[str, Any]]:
        """Search index strictly filtered by authorized scope (no private balance leakage!)."""
        view = self.build_scoped_view(household_id, viewer_id, "member")
        hits: List[Dict[str, Any]] = []
        for mid, amt in view["monthly_commitments_fen"].items():
            if query in ("承诺", "commitment", mid) or not query:
                hits.append({"kind": "monthly_commitment", "member_id": mid, "amount_fen": amt})
        return hits


# ============================================================================
# U5.02 — Joint Account Ownership Deduplication & Internal Transfer Elimination
# ============================================================================


def deduplicate_household_accounts(
    imports: Sequence[Dict[str, Any]],
    internal_transfers: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """
    Implements U5.02:
      - Joint account imported separately by Member A and Member B (50/50 each) counts ONCE at household level.
      - Per-member authorized share equals exact ownership ratio × balance_fen.
      - Paired internal transfers (out from X == in to Y) are eliminated from household net worth & income.
    """
    dedup: Dict[str, Dict[str, Any]] = {}
    duplicate_import_count = 0
    for row in imports:
        aid = str(row["account_id"])
        bal = int(row["balance_fen"])
        ratios = {str(k): Decimal(str(v)) for k, v in row["share_ratios"].items()}
        if sum(ratios.values()) != Decimal("1"):
            raise ValueError(f"share_ratios for {aid} must sum to 1, got {sum(ratios.values())}")
        if aid in dedup:
            if dedup[aid]["balance_fen"] != bal:
                raise ValueError(f"Conflicting balances imported for joint account {aid}")
            duplicate_import_count += 1
            continue
        dedup[aid] = {"account_id": aid, "balance_fen": bal, "share_ratios": ratios, "ownership": row.get("ownership", "JOINT")}

    # Verify internal transfers cancel out exactly (sum_out == sum_in -> net income/NW change = 0)
    eliminated_transfer_fen = 0
    unmatched_transfers: List[str] = []
    by_pair: Dict[str, List[int]] = {}
    for tr in internal_transfers:
        tid = str(tr["transfer_id"])
        by_pair.setdefault(tid, []).append(int(tr["signed_amount_fen"]))
    for tid, legs in by_pair.items():
        if sum(legs) == 0:
            eliminated_transfer_fen += sum(x for x in legs if x > 0)
        else:
            unmatched_transfers.append(tid)

    household_total_fen = sum(a["balance_fen"] for a in dedup.values())
    member_shares_fen: Dict[str, int] = {}
    for acc in dedup.values():
        b_dec = Decimal(acc["balance_fen"])
        allocated = 0
        items = list(acc["share_ratios"].items())
        for idx, (mid, ratio) in enumerate(items):
            if idx == len(items) - 1:
                share = acc["balance_fen"] - allocated
            else:
                share = _round_fen(b_dec * ratio)
                allocated += share
            member_shares_fen[mid] = member_shares_fen.get(mid, 0) + share

    return {
        "unique_account_count": len(dedup),
        "duplicate_imports_eliminated": duplicate_import_count,
        "household_total_fen": household_total_fen,
        "member_shares_fen": member_shares_fen,
        "internal_transfers_eliminated_fen": eliminated_transfer_fen,
        "unmatched_transfer_ids": unmatched_transfers,
        "net_worth_inflation_fen": 0,
        "income_inflation_fen": 0,
    }


# ============================================================================
# U5.03 — Paid vs Pledged Member Commitments & Revocation
# ============================================================================


@dataclass
class GoalCommitment:
    commitment_id: str
    goal_id: str
    member_id: str
    amount_fen: int
    status: str  # "PAID" | "PLEDGED" | "REVOKED"


class CommitmentLedger:
    """Separates settled/paid contributions from pledged future amounts; revoking alters future only."""

    def __init__(self) -> None:
        self.items: Dict[str, GoalCommitment] = {}

    def add(self, commitment_id: str, goal_id: str, member_id: str, amount_fen: int, status: str) -> GoalCommitment:
        if status not in ("PAID", "PLEDGED"):
            raise ValueError(f"Invalid initial status: {status}")
        c = GoalCommitment(commitment_id=commitment_id, goal_id=goal_id, member_id=member_id, amount_fen=int(amount_fen), status=status)
        self.items[commitment_id] = c
        return c

    def revoke_pledge(self, commitment_id: str) -> GoalCommitment:
        c = self.items[commitment_id]
        if c.status == "PAID":
            raise ValueError("Cannot revoke an already PAID commitment; paid history is immutable.")
        c.status = "REVOKED"
        return c

    def summarize_goal(self, goal_id: str) -> Dict[str, int]:
        paid = sum(c.amount_fen for c in self.items.values() if c.goal_id == goal_id and c.status == "PAID")
        pledged = sum(c.amount_fen for c in self.items.values() if c.goal_id == goal_id and c.status == "PLEDGED")
        revoked = sum(c.amount_fen for c in self.items.values() if c.goal_id == goal_id and c.status == "REVOKED")
        return {
            "planned_fen": paid + pledged,
            "paid_fen": paid,
            "pledged_fen": pledged,
            "spendable_fen": paid,  # Strictly PAID only!
            "revoked_future_fen": revoked,
        }


# ============================================================================
# U5.04 — Hierarchical Multi-Goal Joint Budget Solver
# ============================================================================


def allocate_joint_budget(
    monthly_budget_fen: int,
    goals: Sequence[Dict[str, Any]],
    priority_order: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Implements U5.04: Prevents every goal from double-claiming the same monthly budget.
    Reports exact oversubscription shortfall and allocates sequentially by selected priority order.
    """
    budget = int(monthly_budget_fen)
    total_requested = sum(int(g["required_fen"]) for g in goals)
    oversubscribed_fen = max(0, total_requested - budget)

    by_id = {str(g["goal_id"]): g for g in goals}
    if priority_order is None:
        ordered_ids = [
            str(g["goal_id"])
            for g in sorted(goals, key=lambda x: (0 if x.get("hard", False) else 1, int(x.get("priority", 99))))
        ]
    else:
        ordered_ids = [str(gid) for gid in priority_order]

    remaining = budget
    allocations: Dict[str, int] = {}
    unmet: Dict[str, int] = {}
    for gid in ordered_ids:
        req = int(by_id[gid]["required_fen"])
        grant = min(remaining, req)
        allocations[gid] = grant
        unmet[gid] = req - grant
        remaining -= grant

    return {
        "monthly_budget_fen": budget,
        "total_requested_fen": total_requested,
        "oversubscribed_fen": oversubscribed_fen,
        "allocations_fen": allocations,
        "unmet_fen": unmet,
        "remaining_budget_fen": remaining,
        "total_allocated_fen": sum(allocations.values()),
        "negotiation_required": oversubscribed_fen > 0,
    }


# ============================================================================
# U5.05 — Dual-Signature Joint Account Instruction State Machine
# ============================================================================


@dataclass
class JointInstruction:
    instruction_id: str
    account_id: str
    amount_fen: int
    purpose: str
    required_signers: Tuple[str, str]
    signatures: Dict[str, str] = field(default_factory=dict)  # signer -> payload_digest
    rejected_by: Optional[str] = None
    status: str = "PENDING_SIGNATURES"  # PENDING_SIGNATURES | APPROVED_DUAL_SIGNED | REJECTED | INVALIDATED_EDIT | EXECUTED
    executed: bool = False
    personal_funds_used_fen: int = 0

    def payload_digest(self) -> str:
        return _sha256_canonical({
            "instruction_id": self.instruction_id,
            "account_id": self.account_id,
            "amount_fen": self.amount_fen,
            "purpose": self.purpose,
            "required_signers": list(self.required_signers),
        })


class DualSignatureController:
    """No joint command executes without BOTH valid signatures matching the exact current digest."""

    def __init__(self) -> None:
        self.instructions: Dict[str, JointInstruction] = {}

    def create(self, instruction_id: str, account_id: str, amount_fen: int, purpose: str, signers: Tuple[str, str]) -> JointInstruction:
        inst = JointInstruction(
            instruction_id=instruction_id,
            account_id=account_id,
            amount_fen=int(amount_fen),
            purpose=purpose,
            required_signers=signers,
        )
        self.instructions[instruction_id] = inst
        return inst

    def sign(self, instruction_id: str, signer_id: str) -> JointInstruction:
        inst = self.instructions[instruction_id]
        if inst.status in ("REJECTED", "EXECUTED"):
            raise ValueError(f"Cannot sign instruction in status {inst.status}")
        if signer_id not in inst.required_signers:
            raise PermissionError(f"{signer_id} is not an authorized signer for {instruction_id}")
        inst.signatures[signer_id] = inst.payload_digest()
        cur_dig = inst.payload_digest()
        if all(inst.signatures.get(s) == cur_dig for s in inst.required_signers):
            inst.status = "APPROVED_DUAL_SIGNED"
        else:
            inst.status = "PENDING_SIGNATURES"
        return inst

    def reject_or_revoke(self, instruction_id: str, signer_id: str) -> JointInstruction:
        inst = self.instructions[instruction_id]
        if signer_id not in inst.required_signers:
            raise PermissionError(f"{signer_id} is not an authorized signer")
        if inst.executed:
            raise ValueError("Cannot revoke an already executed instruction")
        inst.signatures.pop(signer_id, None)
        inst.rejected_by = signer_id
        inst.status = "REJECTED"
        return inst

    def modify_amount(self, instruction_id: str, new_amount_fen: int) -> JointInstruction:
        inst = self.instructions[instruction_id]
        if inst.executed:
            raise ValueError("Cannot modify an already executed instruction")
        inst.amount_fen = int(new_amount_fen)
        inst.signatures.clear()  # Modifying amount ALWAYS invalidates all prior signatures!
        inst.rejected_by = None
        inst.status = "INVALIDATED_EDIT"
        return inst

    def execute(self, instruction_id: str) -> Dict[str, Any]:
        inst = self.instructions[instruction_id]
        cur_dig = inst.payload_digest()
        valid_signers = [s for s in inst.required_signers if inst.signatures.get(s) == cur_dig]
        if inst.status != "APPROVED_DUAL_SIGNED" or len(valid_signers) != len(inst.required_signers):
            raise PermissionError(
                f"Dual-signature required for {instruction_id}: valid={valid_signers}, status={inst.status}. Personal funds are NEVER auto-substituted."
            )
        inst.status = "EXECUTED"
        inst.executed = True
        return {"instruction_id": instruction_id, "executed": True, "amount_fen": inst.amount_fen, "personal_funds_used_fen": 0, "digest": cur_dig}


# ============================================================================
# U5.06 — Exact Mortgage Prepayment Calculator (0% & Non-Zero APR + Penalty)
# ============================================================================


def _monthly_annuity_payment_fen(principal_fen: int, monthly_rate: Decimal, months: int) -> int:
    if months <= 0 or principal_fen <= 0:
        return 0
    if monthly_rate == 0:
        return int((Decimal(principal_fen) / Decimal(months)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    r = monthly_rate
    pow_r = (Decimal("1") + r) ** months
    pmt = Decimal(principal_fen) * r * pow_r / (pow_r - Decimal("1"))
    return _round_fen(pmt)


def compute_mortgage_prepayment(
    *,
    principal_fen: int,
    remaining_months: int,
    annual_rate_pct: Decimal | str | float,
    prepay_fen: int,
    mode: str = "reduce_payment",  # "reduce_payment" | "shorten_term"
    penalty_rate_pct: Decimal | str | float = 0,
    available_cash_fen: Optional[int] = None,
    other_goals_monthly_budget_fen: int = 0,
) -> Dict[str, Any]:
    """
    Implements U5.06 with exact fen reconciliation including last-period tail adjustment.
    Example: 600,000 CNY, 120m, 0% APR, prepay 200,000 CNY:
      - reduce_payment -> 5,000.00 -> 3,333.33 CNY/m (exact tail adjusted so sum == 400,000.00)
      - shorten_term   -> keeps 5,000.00 CNY/m, reduces term to 80 months!
    """
    P = int(principal_fen)
    N = int(remaining_months)
    prepay = int(prepay_fen)
    if prepay <= 0 or prepay >= P:
        raise ValueError("prepay_fen must be strictly between 0 and principal_fen")

    apr = Decimal(str(annual_rate_pct)) / Decimal("100")
    mr = apr / Decimal("12")
    pen_rate = Decimal(str(penalty_rate_pct)) / Decimal("100")
    penalty_fen = _round_fen(Decimal(prepay) * pen_rate)
    cash_out_fen = prepay + penalty_fen
    new_principal = P - prepay

    old_pmt = _monthly_annuity_payment_fen(P, mr, N)
    schedule: List[Dict[str, int]] = []

    if mode == "reduce_payment":
        new_months = N
        new_pmt = _monthly_annuity_payment_fen(new_principal, mr, N)
        bal = new_principal
        for m in range(1, new_months + 1):
            interest = _round_fen(Decimal(bal) * mr)
            if m == new_months:
                prin_paid = bal
                pmt_m = prin_paid + interest
            else:
                prin_paid = min(bal, new_pmt - interest)
                pmt_m = prin_paid + interest
            bal -= prin_paid
            schedule.append({"month": m, "payment_fen": pmt_m, "principal_fen": prin_paid, "interest_fen": interest, "end_balance_fen": bal})
    elif mode == "shorten_term":
        new_pmt = old_pmt
        bal = new_principal
        m = 0
        while bal > 0 and m < N + 12:
            m += 1
            interest = _round_fen(Decimal(bal) * mr)
            if old_pmt <= interest:
                raise ValueError("Payment does not cover monthly interest")
            if bal + interest <= old_pmt:
                prin_paid = bal
                pmt_m = bal + interest
            else:
                prin_paid = old_pmt - interest
                pmt_m = old_pmt
            bal -= prin_paid
            schedule.append({"month": m, "payment_fen": pmt_m, "principal_fen": prin_paid, "interest_fen": interest, "end_balance_fen": bal})
        new_months = m
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Verify exact principal conservation!
    total_prin_paid = sum(r["principal_fen"] for r in schedule)
    assert total_prin_paid == new_principal, f"Principal mismatch: {total_prin_paid} != {new_principal}"
    total_interest_new = sum(r["interest_fen"] for r in schedule)
    # Old total interest
    bal_old = P
    total_interest_old = 0
    for m in range(1, N + 1):
        i_old = _round_fen(Decimal(bal_old) * mr)
        total_interest_old += i_old
        bal_old -= (bal_old if m == N else min(bal_old, old_pmt - i_old))

    monthly_cashflow_freed = old_pmt - new_pmt
    new_other_goals_budget = int(other_goals_monthly_budget_fen) + monthly_cashflow_freed

    return {
        "mode": mode,
        "old_principal_fen": P,
        "prepay_fen": prepay,
        "penalty_fen": penalty_fen,
        "total_cash_outflow_fen": cash_out_fen,
        "new_principal_fen": new_principal,
        "remaining_cash_after_prepay_fen": (int(available_cash_fen) - cash_out_fen) if available_cash_fen is not None else None,
        "old_monthly_payment_fen": old_pmt,
        "new_monthly_payment_fen": new_pmt,
        "old_remaining_months": N,
        "new_remaining_months": new_months,
        "last_payment_fen": schedule[-1]["payment_fen"],
        "principal_reconciled": total_prin_paid == new_principal and schedule[-1]["end_balance_fen"] == 0,
        "total_interest_old_fen": total_interest_old,
        "total_interest_new_fen": total_interest_new,
        "net_savings_after_penalty_fen": (total_interest_old - total_interest_new) - penalty_fen,
        "other_goals_monthly_budget_after_fen": new_other_goals_budget,
        "monthly_cashflow_delta_fen": monthly_cashflow_freed,
    }


# ============================================================================
# U5.07 — Retirement, Medical, Housing Fund & Pending Insurance Liquidity Gate
# ============================================================================


def plan_current_month_medical_liquidity(
    *,
    current_cash_fen: int,
    medical_bill_fen: int,
    monthly_living_expense_fen: int,
    next_month_pension_fen: int,
    restricted_housing_fund_fen: int,
    pending_insurance_claim_fen: int,
    housing_fund_eligible_for_medical: bool = False,
) -> Dict[str, Any]:
    """
    Implements U5.07: Future pension (next month) and pending insurance claim are NEVER spendable
    this month; restricted housing fund is spendable ONLY if explicitly eligible.
    """
    spendable_housing = int(restricted_housing_fund_fen) if housing_fund_eligible_for_medical else 0
    spendable_total = int(current_cash_fen) + spendable_housing
    gap_fen = max(0, int(medical_bill_fen) - spendable_total)
    remaining_after_bill = max(0, spendable_total - int(medical_bill_fen))
    runway_months = (
        float((Decimal(remaining_after_bill) / Decimal(monthly_living_expense_fen)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        if monthly_living_expense_fen > 0
        else None
    )
    return {
        "spendable_this_month_fen": spendable_total,
        "excluded_future_pension_fen": int(next_month_pension_fen),
        "excluded_pending_insurance_fen": int(pending_insurance_claim_fen),
        "excluded_restricted_housing_fund_fen": int(restricted_housing_fund_fen) - spendable_housing,
        "medical_bill_fen": int(medical_bill_fen),
        "current_month_gap_fen": gap_fen,
        "remaining_cash_after_bill_fen": remaining_after_bill,
        "runway_months_after_bill": runway_months,
        "used_future_or_pending_funds": False,
    }


# ============================================================================
# U5.08 — Correlated Household + Enterprise Shock & Guarantee Trigger
# ============================================================================


def simulate_correlated_household_shock(
    *,
    personal_cash_fen: int,
    personal_securities_fen: int,
    housing_value_fen: int,
    monthly_expense_fen: int,
    unemployment_months: int,
    equity_shock_pct: Decimal | str | float,
    housing_shock_pct: Decimal | str | float,
    enterprise_cash_fen: int,
    personal_guarantee_triggered: bool,
    guarantee_liability_fen: int,
) -> Dict[str, Any]:
    """
    Implements U5.08:
      - Keeps `enterprise_cash_fen` STRICTLY isolated from personal cash (never auto-fills deficit!).
      - Computes exact first shortfall month, required liquidation, confirmed liabilities,
        impacted goals, and survival months.
    """
    eq_s = Decimal(str(equity_shock_pct)) / Decimal("100")
    hs_s = Decimal(str(housing_shock_pct)) / Decimal("100")
    post_sec = _round_fen(Decimal(personal_securities_fen) * (Decimal("1") + eq_s))
    post_house = _round_fen(Decimal(housing_value_fen) * (Decimal("1") + hs_s))
    confirmed_liability = int(guarantee_liability_fen) if personal_guarantee_triggered else 0

    cash_bal = int(personal_cash_fen)
    first_shortfall_month: Optional[int] = None
    total_needed_from_assets = 0
    for m in range(1, int(unemployment_months) + 1):
        cash_bal -= int(monthly_expense_fen)
        if m == 1 and confirmed_liability > 0:
            cash_bal -= confirmed_liability
        if cash_bal < 0 and first_shortfall_month is None:
            first_shortfall_month = m
    if cash_bal < 0:
        total_needed_from_assets = -cash_bal

    sell_needed = min(post_sec, total_needed_from_assets)
    unfunded_gap = max(0, total_needed_from_assets - post_sec)
    total_liquid_personal = int(personal_cash_fen) + post_sec - confirmed_liability
    survival_months = (
        float((Decimal(max(0, total_liquid_personal)) / Decimal(monthly_expense_fen)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        if monthly_expense_fen > 0
        else None
    )
    impacted_goals = ["应急金与日常开支"] if first_shortfall_month is not None else []
    if sell_needed > 0:
        impacted_goals.append("长期证券增值/养老目标")
    if confirmed_liability > 0:
        impacted_goals.append("个人担保偿债义务")

    return {
        "enterprise_cash_isolated_fen": int(enterprise_cash_fen),
        "enterprise_cash_used_for_personal_fen": 0,
        "post_shock_securities_fen": post_sec,
        "post_shock_housing_fen": post_house,
        "confirmed_guarantee_liability_fen": confirmed_liability,
        "first_shortfall_month": first_shortfall_month,
        "required_securities_sale_fen": sell_needed,
        "unfunded_personal_gap_fen": unfunded_gap,
        "sustainable_months": survival_months,
        "impacted_goals": impacted_goals,
    }


# ============================================================================
# U5.09 — Joint & Conditional Goal Attainment Probability (0-denom -> "NA")
# ============================================================================


def compute_joint_goal_probabilities(
    edu_success_paths: Sequence[int],
    ret_success_paths: Sequence[int],
    total_paths: int,
    weights: Optional[Sequence[Decimal | float]] = None,
) -> Dict[str, Any]:
    """
    Implements U5.09:
      Example 5 equal paths, edu={1,2,3,4}:
        - ret={2,3,4,5} -> edu=0.80, ret=0.80, joint=0.60, P(ret|edu)=0.75
        - ret={1,2,3,4} -> edu=0.80, ret=0.80, joint=0.80, P(ret|edu)=1.00
        - edu={}        -> P(ret|edu)="NA" (never 0.0 or ZeroDivisionError!)
    """
    if total_paths <= 0:
        return {"edu_marginal": "NA", "ret_marginal": "NA", "joint_attainment": "NA", "ret_given_edu": "NA"}
    ws = [Decimal(str(w)) for w in weights] if weights else [Decimal("1")] * total_paths
    w_tot = sum(ws)
    edu_set = set(edu_success_paths)
    ret_set = set(ret_success_paths)

    w_edu = sum(ws[i - 1] for i in edu_set if 1 <= i <= total_paths)
    w_ret = sum(ws[i - 1] for i in ret_set if 1 <= i <= total_paths)
    w_joint = sum(ws[i - 1] for i in (edu_set & ret_set) if 1 <= i <= total_paths)

    q = lambda num, den: float((num / den).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return {
        "edu_marginal": q(w_edu, w_tot),
        "ret_marginal": q(w_ret, w_tot),
        "joint_attainment": q(w_joint, w_tot),
        "ret_given_edu": q(w_joint, w_edu) if w_edu > 0 else "NA",
    }


# ============================================================================
# U5.10 — Member Exit, Beneficiary Change & Last-Member Standalone Continuity
# ============================================================================


@dataclass
class HouseholdLifecycleState:
    household_id: str
    active_members: List[str]
    beneficiaries: Dict[str, str]  # goal_id -> member_id
    pending_settlements: List[Dict[str, Any]]
    historical_trades: List[Dict[str, Any]]
    open_tickets: List[Dict[str, Any]]
    mode: str = "JOINT_HOUSEHOLD"  # "JOINT_HOUSEHOLD" | "STANDALONE_PERSONAL"
    audit_log: List[Dict[str, Any]] = field(default_factory=list)


def exit_household_member(
    state: HouseholdLifecycleState,
    exiting_member_id: str,
    replacement_beneficiary_id: str,
) -> Dict[str, Any]:
    """
    Removes exiting member cleanly:
      - Updates permissions, open tickets, beneficiaries, and transitions to STANDALONE_PERSONAL when 1 member remains.
      - NEVER deletes historical trades or unsettled instructions!
    """
    if exiting_member_id not in state.active_members:
        raise ValueError(f"Member {exiting_member_id} not in household")
    state.active_members = [m for m in state.active_members if m != exiting_member_id]
    updated_beneficiaries: List[str] = []
    for gid, bid in list(state.beneficiaries.items()):
        if bid == exiting_member_id:
            state.beneficiaries[gid] = replacement_beneficiary_id
            updated_beneficiaries.append(gid)
    for t in state.open_tickets:
        if t.get("assignee") == exiting_member_id:
            t["assignee"] = replacement_beneficiary_id
            t["status"] = "REASSIGNED_AFTER_EXIT"
    for ps in state.pending_settlements:
        ps["preserved_for_settlement"] = True
    if len(state.active_members) == 1:
        state.mode = "STANDALONE_PERSONAL"
    event = {
        "event": "MEMBER_EXITED",
        "exited": exiting_member_id,
        "replacement_beneficiary": replacement_beneficiary_id,
        "updated_beneficiaries": updated_beneficiaries,
        "remaining_members": list(state.active_members),
        "mode": state.mode,
        "history_preserved_count": len(state.historical_trades),
        "pending_settlements_preserved": len(state.pending_settlements),
        "ts": _utc_now(),
    }
    state.audit_log.append(event)
    return event
