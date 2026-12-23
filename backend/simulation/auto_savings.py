"""
Stage U3 (`U3.01`–`U3.10`) — Automated Personal Cash, Sweep, Paycheck Split,
Round-Ups, Plan vs Occurrence FSM, Authorization Controls, Independent 480-Scenario
Payday Replay, NSF Chargeback Handling, and Cross-Month Rolling Liquidity Rule.

All monetary values use exact integer `fen` (1 CNY = 100 fen) unless explicitly
matching `evaluation/payday_lab.py` integral-CNY benchmark structures.
Zero external network, zero LLM dependency, zero writes to `backend/memory/`.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

FEN_PER_YUAN: int = 100
PAYDAY_POLICIES: Tuple[str, ...] = (
    "全月暂停",
    "按原计划",
    "按预计日期",
    "到账复核",
    "复核并多留一万",
    "月末复核",
)


# ---------------------------------------------------------------------------
# U3.01: Surplus Sweep with Reserve Floor, Threshold, Cap & Feed Disconnect
# ---------------------------------------------------------------------------


def evaluate_surplus_sweep(
    balance_fen: Optional[int],
    *,
    reserve_fen: int = 300_000,         # 3,000.00 CNY
    threshold_fen: int = 10_000,        # 100.00 CNY configured excess threshold
    max_transfer_fen: int = 120_000,    # 1,200.00 CNY (e.g. initial 4,200 - 3,000 cap)
    feed_connected: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates one surplus-sweep check:
      - If feed disconnected or balance unknown -> `HELD` (paused pending check, 0 transferred).
      - Computes `excess_fen = max(0, balance_fen - reserve_fen)`.
      - If `excess_fen < threshold_fen` -> `SKIPPED_BELOW_THRESHOLD`.
      - Otherwise transfers `min(excess_fen, max_transfer_fen)`.
    """
    if (not feed_connected) or balance_fen is None:
        return {
            "status": "HELD",
            "transfer_fen": 0,
            "excess_fen": None,
            "reason": "FEED_DISCONNECTED_PENDING_CHECK",
            "reserve_fen": int(reserve_fen),
            "threshold_fen": int(threshold_fen),
            "max_transfer_fen": int(max_transfer_fen),
        }

    bal = int(balance_fen)
    excess = max(0, bal - int(reserve_fen))
    if excess < int(threshold_fen):
        return {
            "status": "SKIPPED_BELOW_THRESHOLD",
            "transfer_fen": 0,
            "excess_fen": excess,
            "reason": f"excess {excess} fen < threshold {int(threshold_fen)} fen",
            "reserve_fen": int(reserve_fen),
            "threshold_fen": int(threshold_fen),
            "max_transfer_fen": int(max_transfer_fen),
        }

    transfer = min(excess, int(max_transfer_fen))
    return {
        "status": "SWEEP_APPROVED",
        "transfer_fen": transfer,
        "excess_fen": excess,
        "capped_by_limit": excess > int(max_transfer_fen),
        "reason": "EXCESS_MEETS_THRESHOLD",
        "reserve_fen": int(reserve_fen),
        "threshold_fen": int(threshold_fen),
        "max_transfer_fen": int(max_transfer_fen),
    }


# ---------------------------------------------------------------------------
# U3.02: Monthly Cap + Overflow Goal + Idempotency + Timezone Month Rollover
# ---------------------------------------------------------------------------


class MonthlyCapAllocator:
    """Tracks per-month automated contributions with idempotency and timezone rollover."""

    def __init__(self, primary_monthly_cap_fen: int, tz_name: str = "Asia/Shanghai") -> None:
        self.primary_monthly_cap_fen = int(primary_monthly_cap_fen)
        self.tz = ZoneInfo(tz_name)
        self._saved_by_month: Dict[str, int] = {}
        self._seen_event_ids: set[str] = set()

    def _month_key(self, ts_iso: str) -> str:
        dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        local_dt = dt.astimezone(self.tz)
        return f"{local_dt.year:04d}-{local_dt.month:02d}"

    def record_manual_deposit(self, event_id: str, amount_fen: int, ts_iso: str) -> Dict[str, Any]:
        if event_id in self._seen_event_ids:
            return {"status": "DUPLICATE_IGNORED", "month_key": self._month_key(ts_iso), "recorded_fen": 0}
        self._seen_event_ids.add(event_id)
        mk = self._month_key(ts_iso)
        self._saved_by_month[mk] = self._saved_by_month.get(mk, 0) + int(amount_fen)
        return {"status": "RECORDED", "month_key": mk, "recorded_fen": int(amount_fen)}

    def allocate_with_overflow(
        self,
        event_id: str,
        available_fen: int,
        ts_iso: str,
        *,
        primary_goal_id: str = "goal_primary",
        overflow_goal_id: str = "goal_overflow",
    ) -> Dict[str, Any]:
        mk = self._month_key(ts_iso)
        if event_id in self._seen_event_ids:
            return {
                "status": "DUPLICATE_IGNORED",
                "month_key": mk,
                "primary_fen": 0,
                "overflow_fen": 0,
                "remaining_cap_fen": max(0, self.primary_monthly_cap_fen - self._saved_by_month.get(mk, 0)),
            }

        self._seen_event_ids.add(event_id)
        already = self._saved_by_month.get(mk, 0)
        remaining_cap = max(0, self.primary_monthly_cap_fen - already)
        to_primary = min(max(0, int(available_fen)), remaining_cap)
        to_overflow = max(0, int(available_fen) - to_primary)
        self._saved_by_month[mk] = already + to_primary
        return {
            "status": "ALLOCATED",
            "month_key": mk,
            "primary_goal_id": primary_goal_id,
            "overflow_goal_id": overflow_goal_id,
            "primary_fen": to_primary,
            "overflow_fen": to_overflow,
            "total_fen": to_primary + to_overflow,
            "remaining_cap_fen": max(0, self.primary_monthly_cap_fen - self._saved_by_month[mk]),
        }


# ---------------------------------------------------------------------------
# U3.03: Paycheck Percentage Split + Dedup + Separate Non-Salary Income Rule
# ---------------------------------------------------------------------------


class PaycheckSplitter:
    """
    Splits verified salary deposits by exact integer-fen ratios (e.g. 85/10/5),
    deduplicating re-imported payroll events and keeping non-salary income on a
    separate independent rule so project/bonus money never triggers payroll split.
    """

    def __init__(self, split_ratios: Sequence[Tuple[str, int]] = (("living", 85), ("invest", 10), ("buffer", 5))) -> None:
        total_pct = sum(int(p) for _, p in split_ratios)
        if total_pct != 100:
            raise ValueError(f"split_ratios must sum to 100, got {total_pct}")
        self.split_ratios = [(str(k), int(p)) for k, p in split_ratios]
        self._processed_ids: set[str] = set()

    def process_income(
        self,
        income_id: str,
        amount_fen: int,
        *,
        income_type: str = "salary",
    ) -> Dict[str, Any]:
        if income_id in self._processed_ids:
            return {
                "status": "DUPLICATE_IGNORED",
                "income_id": income_id,
                "income_type": income_type,
                "allocations_fen": {},
                "total_allocated_fen": 0,
            }
        self._processed_ids.add(income_id)
        amt = int(amount_fen)
        if amt < 0:
            raise ValueError("income amount_fen must be non-negative")

        if income_type != "salary":
            # Independent non-salary income rule (does NOT trigger paycheck split)
            return {
                "status": "ROUTED_NON_SALARY_RULE",
                "income_id": income_id,
                "income_type": income_type,
                "allocations_fen": {"unallocated_non_salary": amt},
                "total_allocated_fen": amt,
                "paycheck_rule_triggered": False,
            }

        alloc: Dict[str, int] = {}
        assigned = 0
        for idx, (bucket, pct) in enumerate(self.split_ratios):
            if idx == len(self.split_ratios) - 1:
                share = amt - assigned
            else:
                share = (amt * pct) // 100
                assigned += share
            alloc[bucket] = share
        assert sum(alloc.values()) == amt
        return {
            "status": "SPLIT_EXECUTED",
            "income_id": income_id,
            "income_type": "salary",
            "allocations_fen": alloc,
            "total_allocated_fen": amt,
            "paycheck_rule_triggered": True,
        }


# ---------------------------------------------------------------------------
# U3.04: Spare-Change Round-Up Accumulator
# ---------------------------------------------------------------------------


class RoundUpEngine:
    """
    Separate spending card account & funding account spare-change round-ups.
    Handles settled vs unsettled, duplicate IDs, whole-yuan purchases, refunds, and multipliers.
    """

    def __init__(
        self,
        *,
        funding_account_id: str,
        trigger_threshold_fen: int = 500,   # 5.00 CNY
        initial_pending_fen: int = 0,
        multiplier: int = 1,
    ) -> None:
        self.funding_account_id = str(funding_account_id)
        self.trigger_threshold_fen = int(trigger_threshold_fen)
        self.pending_fen = int(initial_pending_fen)
        self.multiplier = max(1, int(multiplier))
        self._seen_tx_ids: set[str] = set()
        self._contrib_by_tx: Dict[str, int] = {}

    def process_card_tx(
        self,
        tx_id: str,
        card_account_id: str,
        amount_fen: int,
        *,
        settled: bool = True,
        is_refund: bool = False,
        refund_of_tx_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if tx_id in self._seen_tx_ids:
            return {
                "status": "DUPLICATE_IGNORED",
                "added_fen": 0,
                "pending_after_fen": self.pending_fen,
                "triggered_transfer_fen": 0,
                "card_account_id": card_account_id,
                "funding_account_id": self.funding_account_id,
            }

        if not settled:
            return {
                "status": "UNSETTLED_HELD",
                "added_fen": 0,
                "pending_after_fen": self.pending_fen,
                "triggered_transfer_fen": 0,
                "card_account_id": card_account_id,
                "funding_account_id": self.funding_account_id,
            }

        self._seen_tx_ids.add(tx_id)
        if is_refund:
            rev = self._contrib_by_tx.get(refund_of_tx_id or "", 0)
            actual_rev = min(rev, self.pending_fen)
            self.pending_fen -= actual_rev
            return {
                "status": "REFUND_REVERSED_PENDING",
                "added_fen": -actual_rev,
                "pending_after_fen": self.pending_fen,
                "triggered_transfer_fen": 0,
                "card_account_id": card_account_id,
                "funding_account_id": self.funding_account_id,
            }

        amt = int(amount_fen)
        if amt <= 0:
            return {
                "status": "ZERO_OR_INVALID_IGNORED",
                "added_fen": 0,
                "pending_after_fen": self.pending_fen,
                "triggered_transfer_fen": 0,
                "card_account_id": card_account_id,
                "funding_account_id": self.funding_account_id,
            }

        rem = amt % FEN_PER_YUAN
        base_round = 0 if rem == 0 else (FEN_PER_YUAN - rem)
        added = base_round * self.multiplier
        self.pending_fen += added
        self._contrib_by_tx[tx_id] = added

        if self.pending_fen >= self.trigger_threshold_fen and added >= 0:
            triggered = self.pending_fen
            self.pending_fen = 0
            status = "ROUNDUP_TRIGGERED" if added > 0 else "THRESHOLD_TRIGGERED"
        else:
            triggered = 0
            status = "WHOLE_AMOUNT_NO_ROUNDUP" if added == 0 else "ACCUMULATED"

        return {
            "status": status,
            "added_fen": added,
            "pending_after_fen": self.pending_fen,
            "triggered_transfer_fen": triggered,
            "card_account_id": card_account_id,
            "funding_account_id": self.funding_account_id,
        }


# ---------------------------------------------------------------------------
# U3.05, U3.06, U3.07: Auto-Plan vs Occurrence FSM & Auth vs Reminder Controls
# ---------------------------------------------------------------------------


@dataclass
class AutoOccurrence:
    occurrence_id: str
    due_date: str
    amount_fen: int
    state: str = "SCHEDULED"  # SCHEDULED | CANCELLED | SKIPPED_LOW_BALANCE | SUBMITTED | IN_FLIGHT | SETTLED | BLOCKED_NO_AUTH
    receipt_note: str = ""


@dataclass
class AutoSavingsPlan:
    plan_id: str
    amount_fen: int
    next_scheduled_date: str
    reserve_fen: int = 300_000
    autopay_authorized: bool = True
    reminder_enabled: bool = True
    pause_kind: Optional[str] = None  # None | "USER_ACTIVE" | "SYSTEM_LOW_BALANCE"
    backfill_authorized: bool = False
    occurrences: Dict[str, AutoOccurrence] = field(default_factory=dict)

    def schedule_occurrence(self, occ_id: str, due_date: str) -> AutoOccurrence:
        occ = AutoOccurrence(occurrence_id=occ_id, due_date=due_date, amount_fen=self.amount_fen)
        self.occurrences[occ_id] = occ
        return occ

    def submit_occurrence(self, occ_id: str, available_balance_fen: int) -> Dict[str, Any]:
        occ = self.occurrences[occ_id]
        if not self.autopay_authorized:
            occ.state = "BLOCKED_NO_AUTH"
            occ.receipt_note = "Authorization revoked; background debit blocked."
            return {"occurrence_id": occ_id, "state": occ.state, "submitted": False}
        if self.pause_kind == "USER_ACTIVE":
            occ.state = "CANCELLED"
            occ.receipt_note = "Plan actively paused by user."
            return {"occurrence_id": occ_id, "state": occ.state, "submitted": False}
        if available_balance_fen - self.reserve_fen < occ.amount_fen:
            self.pause_kind = "SYSTEM_LOW_BALANCE"
            occ.state = "SKIPPED_LOW_BALANCE"
            occ.receipt_note = "Low balance triggered system pause."
            return {"occurrence_id": occ_id, "state": occ.state, "submitted": False, "pause_kind": self.pause_kind}
        occ.state = "IN_FLIGHT"
        occ.receipt_note = "Transfer submitted; awaiting settlement receipt."
        return {"occurrence_id": occ_id, "state": occ.state, "submitted": True}

    def user_pause_or_cancel(self, occ_id: str) -> Dict[str, Any]:
        """U3.05: Cancels queued occurrence; never pretends an in-flight transfer is already recalled."""
        self.pause_kind = "USER_ACTIVE"
        occ = self.occurrences[occ_id]
        if occ.state == "SCHEDULED":
            occ.state = "CANCELLED"
            occ.receipt_note = "Cancelled before submission."
            return {"status": "CANCELLED_PRE_SUBMIT", "occurrence_state": occ.state, "recalled_in_flight": False}
        if occ.state in ("SUBMITTED", "IN_FLIGHT"):
            occ.receipt_note = "New plan stopped; existing in-flight transfer awaits actual receipt."
            return {
                "status": "ALREADY_SUBMITTED_AWAITING_RECEIPT",
                "occurrence_state": occ.state,
                "recalled_in_flight": False,
                "plan_pause_kind": self.pause_kind,
            }
        return {"status": "NO_OP", "occurrence_state": occ.state, "recalled_in_flight": False}

    def on_balance_top_up(self, new_balance_fen: int, next_occ_id: str, next_due_date: str) -> Dict[str, Any]:
        """U3.06: System low-balance pause re-evaluates under valid auth; user active pause stays paused."""
        if self.pause_kind == "USER_ACTIVE":
            return {
                "resumed": False,
                "pause_kind": "USER_ACTIVE",
                "past_missed_backfilled": False,
                "reason": "USER_ACTIVE_PAUSE_STAYS_PAUSED",
            }
        if self.pause_kind == "SYSTEM_LOW_BALANCE":
            if self.autopay_authorized and (new_balance_fen - self.reserve_fen >= self.amount_fen):
                self.pause_kind = None
                self.next_scheduled_date = next_due_date
                occ = self.schedule_occurrence(next_occ_id, next_due_date)
                return {
                    "resumed": True,
                    "pause_kind": None,
                    "past_missed_backfilled": False,
                    "backfill_authorized": self.backfill_authorized,
                    "next_occurrence_id": occ.occurrence_id,
                    "next_scheduled_date": self.next_scheduled_date,
                }
        return {"resumed": False, "pause_kind": self.pause_kind, "past_missed_backfilled": False}

    def set_reminder_enabled(self, enabled: bool) -> Dict[str, Any]:
        """U3.07: Toggling reminders does NOT change autopay authorization."""
        self.reminder_enabled = bool(enabled)
        return {
            "reminder_enabled": self.reminder_enabled,
            "autopay_authorized": self.autopay_authorized,
            "next_scheduled_date": self.next_scheduled_date,
            "backfill_authorized": self.backfill_authorized,
        }

    def revoke_authorization(self) -> Dict[str, Any]:
        self.autopay_authorized = False
        self.backfill_authorized = False
        return {
            "reminder_enabled": self.reminder_enabled,
            "autopay_authorized": False,
            "next_scheduled_date": self.next_scheduled_date,
            "backfill_authorized": False,
        }

    def reconnect_authorization(self, *, backfill_authorized: bool = False) -> Dict[str, Any]:
        self.autopay_authorized = True
        self.backfill_authorized = bool(backfill_authorized)
        return {
            "reminder_enabled": self.reminder_enabled,
            "autopay_authorized": True,
            "next_scheduled_date": self.next_scheduled_date,
            "backfill_authorized": self.backfill_authorized,
        }


# ---------------------------------------------------------------------------
# U3.08: Independent 480-Scenario × 6-Policy Payday Replay (zero look-ahead)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaydayScenario:
    free: int = 50_000
    tuition: int = 90_000
    due: int = 20
    rent: int = 10_000
    incoming: int = 60_000
    eta: int = 19
    arrival: int = 19  # 0 if not received by day 30
    shock: int = 0     # unanticipated expense on day 23
    plan: int = 20_000


def generate_480_payday_scenarios() -> List[PaydayScenario]:
    return [
        PaydayScenario(free=cash, tuition=tuition, eta=eta, arrival=arrival, shock=shock)
        for cash, tuition, eta, arrival, shock in itertools.product(
            [30_000, 50_000, 90_000],
            [20_000, 60_000, 90_000, 120_000],
            [19, 21],
            [19, 20, 21, 27, 0],
            [0, 5_000, 15_000, 30_000],
        )
    ]


def replay_payday_scenario(c: PaydayScenario, arm_idx: int) -> Dict[str, int]:
    """
    Independent strictly causal daily replay (no access to actual arrival or day-23 shock on day 1).
    """
    if not (0 <= arm_idx < len(PAYDAY_POLICIES)):
        raise ValueError(f"arm_idx out of range: {arm_idx}")
    bills = [0] * 31
    bills[c.due] += c.tuition
    bills[26] += c.rent
    cushion = 10_000 if arm_idx == 4 else 0

    # Day 1 decision uses ONLY known day-1 facts (never reads `c.arrival` or `c.shock`!)
    if arm_idx in (0, 5):
        day1_invest = 0
    elif arm_idx == 1:
        day1_invest = min(c.free, c.plan)
    elif arm_idx == 2:
        proj = low = c.free
        for day in range(2, 31):
            proj -= bills[day]
            low = min(low, proj)
            if day == c.eta:
                proj += c.incoming
        day1_invest = max(0, min(c.plan, low))
    else:
        day1_invest = max(0, min(c.plan, c.free - sum(bills) - cushion))

    balance = c.free - day1_invest
    later_invest = 0
    first_shortfall_day = 0
    max_gap = 0

    for day in range(2, 31):
        balance -= bills[day] + (c.shock if day == 23 else 0)
        if balance < 0:
            first_shortfall_day = first_shortfall_day or day
            max_gap = max(max_gap, -balance)
        if day == c.arrival and c.incoming > 0:
            balance += c.incoming
            if arm_idx in (3, 4) and first_shortfall_day == 0:
                later_invest = max(0, min(c.plan - day1_invest, balance - sum(bills[day + 1 :]) - cushion))
                balance -= later_invest

    if arm_idx == 5 and first_shortfall_day == 0:
        later_invest = min(c.plan, balance)
        balance -= later_invest

    assert balance == c.free - day1_invest - later_invest - sum(bills) - c.shock + (c.incoming if c.arrival else 0)
    return {
        "now": day1_invest,
        "later": later_invest,
        "invested": day1_invest + later_invest,
        "gap": max_gap,
        "first": first_shortfall_day,
        "end": balance,
    }


def summarize_payday_480() -> Dict[str, Any]:
    cases = generate_480_payday_scenarios()
    unique_real_paths = len({(c.free, c.tuition, c.arrival, c.shock) for c in cases})
    base_gaps = [replay_payday_scenario(c, 0)["gap"] for c in cases]
    baseline_safe = sum(1 for g in base_gaps if g == 0)

    new_shortfalls: List[int] = []
    mean_invested: List[float] = []
    per_policy: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(PAYDAY_POLICIES):
        recs = [replay_payday_scenario(c, idx) for c in cases]
        ns = sum(1 for r, bg in zip(recs, base_gaps) if bg == 0 and r["gap"] > 0)
        mi = round(sum(r["invested"] for r in recs) / len(cases), 2)
        new_shortfalls.append(ns)
        mean_invested.append(mi)
        per_policy[name] = {
            "new_shortfalls": ns,
            "mean_invested_cny": mi,
            "total_gap_cases": sum(1 for r in recs if r["gap"] > 0),
        }

    # Matched controls for arm 3 (到账复核)
    arm3_recs = [replay_payday_scenario(c, 3) for c in cases]
    placed = [r["invested"] for r in arm3_recs]
    fixed_avg = sum(placed) // len(cases)
    fixed_new = sum(
        1 for c, bg in zip(cases, base_gaps) if bg == 0 and replay_payday_scenario(PaydayScenario(**{**asdict(c), "plan": fixed_avg}), 1)["gap"] > 0
    )
    matched_early_new = sum(
        1 for c, amt, bg in zip(cases, placed, base_gaps) if bg == 0 and replay_payday_scenario(PaydayScenario(**{**asdict(c), "plan": amt}), 1)["gap"] > 0
    )

    # 5 specified benchmark cases (#13, #42, #241, #243, #249, 1-indexed)
    specified = {}
    for num in (13, 42, 241, 243, 249):
        c = cases[num - 1]
        specified[num] = {
            "case": asdict(c),
            "pause": replay_payday_scenario(c, 0),
            "plan": replay_payday_scenario(c, 1),
            "arrival_review": replay_payday_scenario(c, 3),
            "arrival_review_plus_10k": replay_payday_scenario(c, 4),
            "month_end": replay_payday_scenario(c, 5),
        }

    return {
        "n_scenarios": len(cases),
        "unique_cashflow_paths": unique_real_paths,
        "baseline_safe_count": baseline_safe,
        "new_shortfalls_order": new_shortfalls,
        "mean_invested_order": mean_invested,
        "per_policy": per_policy,
        "matched_controls_arm3": {
            "fixed_amount_cny": fixed_avg,
            "fixed_new_shortfalls": fixed_new,
            "matched_early_new_shortfalls": matched_early_new,
        },
        "specified_cases": specified,
    }


# ---------------------------------------------------------------------------
# U3.09: Provisional Credit NSF Chargeback Handling
# ---------------------------------------------------------------------------


def handle_nsf_chargeback(
    *,
    deposit_fen: int,
    chargeback_fee_fen: int,
    already_bought: bool,
    cash_balance_fen: int,
    holdings_value_fen: int = 0,
) -> Dict[str, Any]:
    """
    Reverses a provisionally credited deposit after NSF/returned check:
      - Before buy: revokes provisional credit cleanly (no phantom holdings/debt).
      - After buy: records exact debt + fee and enumerates remediation options.
    """
    dep = int(deposit_fen)
    fee = int(chargeback_fee_fen)
    cash = int(cash_balance_fen)

    if not already_bought:
        # Reverse provisional cash credit cleanly
        new_cash = cash - dep - fee
        return {
            "status": "PROVISIONAL_CREDIT_REVOKED",
            "already_bought": False,
            "reversed_fen": dep,
            "chargeback_fee_fen": fee,
            "resulting_cash_fen": new_cash,
            "debt_fen": max(0, -new_cash),
            "remediation_options": [] if new_cash >= 0 else ["TOP_UP_FEE_SHORTFALL"],
            "receipt_id": f"NSF-PRE-{dep}-{fee}",
        }

    # Funds were already invested into securities -> record exact obligation & options
    required_repay = dep + fee
    covered_by_cash = min(max(0, cash), required_repay)
    debt_fen = required_repay - covered_by_cash
    return {
        "status": "NSF_DEBT_RECORDED",
        "already_bought": True,
        "reversed_fen": dep,
        "chargeback_fee_fen": fee,
        "cash_applied_fen": covered_by_cash,
        "debt_fen": debt_fen,
        "holdings_value_fen": int(holdings_value_fen),
        "remediation_options": [
            {"option": "EXTERNAL_TOP_UP", "amount_fen": debt_fen},
            {"option": "PARTIAL_LIQUIDATION", "amount_fen": min(debt_fen, int(holdings_value_fen))},
            {"option": "DEFER_TO_NEXT_PAYDAY", "debt_fen": debt_fen},
        ],
        "receipt_id": f"NSF-POST-{dep}-{fee}",
    }


# ---------------------------------------------------------------------------
# U3.10: Cross-Month Rolling Liquidity Rule (preserving fixed 30-day benchmark)
# ---------------------------------------------------------------------------


def evaluate_cross_month_rolling(
    *,
    month_end_surplus_fen: int,
    next_month_day1_rent_fen: int,
    next_month_day5_payday_fen: int,
    market_holiday_delay_days: int = 2,
    plan_amount_fen: int = 200_000,
) -> Dict[str, Any]:
    """
    Compares fixed 30-day benchmark (ignores next-month-1st rent) against rolling
    cross-month lookahead rule (reserves next-month-1st rent ahead of day-5 payday).
    """
    surplus = int(month_end_surplus_fen)
    rent = int(next_month_day1_rent_fen)
    plan = int(plan_amount_fen)

    # Fixed 30-day rule sees only current-month end surplus
    fixed_30d_invest = max(0, min(plan, surplus))
    fixed_30d_day1_cash = surplus - fixed_30d_invest
    fixed_30d_rent_gap = max(0, rent - fixed_30d_day1_cash)

    # Rolling rule rings-fences next-month-1st rent BEFORE allocating investment
    rolling_available = max(0, surplus - rent)
    rolling_invest = max(0, min(plan, rolling_available))
    rolling_day1_cash = surplus - rolling_invest
    rolling_rent_gap = max(0, rent - rolling_day1_cash)

    reduced_invest_fen = fixed_30d_invest - rolling_invest
    return {
        "fixed_30d_benchmark": {
            "preserved_unchanged": True,
            "invest_fen": fixed_30d_invest,
            "day1_cash_after_invest_fen": fixed_30d_day1_cash,
            "next_month_rent_gap_fen": fixed_30d_rent_gap,
        },
        "rolling_cross_month_rule": {
            "invest_fen": rolling_invest,
            "day1_cash_after_invest_fen": rolling_day1_cash,
            "reserved_next_month_rent_fen": rent,
            "next_month_rent_gap_fen": rolling_rent_gap,
            "next_month_day5_payday_fen": int(next_month_day5_payday_fen),
            "reduced_invest_fen": reduced_invest_fen,
            "time_cost_days": 5 + max(0, int(market_holiday_delay_days)),
        },
    }
