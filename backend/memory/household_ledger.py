"""
Aurelia Wealth · 曜金智投 — Server-Side Double-Entry Household Wealth Ledger & Event-Sourced Execution Engine.

Implements Phase P1 (`T006`–`T026`) contracts from `evaluation/neon.py`:
  - Trusted server-side session & RBAC (`households`, `memberships`, `accounts`, `account_scopes`)
  - Strict integer `_fen` monetary arithmetic (1元 = 100分, 1万元 = 1,000,000分), Decimal qty/prices,
    RFC 3339 timestamps with `Asia/Shanghai` display + UTC storage + deterministic simulated clock
    (NEVER uses `datetime.now()` for business logic!)
  - Double-entry journals (`journal` + `entries`) balanced per currency (`sum(DEBIT) == sum(CREDIT)`)
  - Explicit redemption fee accounting, fair-value remeasurement, receivable offset (no double-counting)
  - Multi-bill cash reservations (`reservations`) enforcing `sum(active) <= available_fen`
  - Full proposal, option-level review, client choice (`ACCEPT|PARTIAL|DEFER|DECLINE|HUMAN`),
    order (`PENDING->OPEN->PARTIALLY_FILLED->FILLED / CANCEL_PENDING->CANCELLED / REJECTED`),
    independent settlement (`PENDING|DELAYED->SETTLED`), and bill obligation
    (`PLANNED->DUE->PAID_ON_TIME|OVERDUE->PARTLY_CURED->CURED`) state machines
  - `command_log` idempotency (same key+payload -> original receipt; same key+diff payload -> 409)
  - Concurrency control (`BEGIN IMMEDIATE` + lock serialization) preventing oversell/overdraft
  - Crash rollback atomicity, `outbox` idempotent redelivery, and full `domain_events` replay
  - Simulated trading ONLY (`brokerage_connected = False`)
"""

from __future__ import annotations

import calendar
import hashlib
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    from zoneinfo import ZoneInfo

    SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
except Exception:  # pragma: no cover
    SHANGHAI_TZ = timezone(timedelta(hours=8))

DEFAULT_LEDGER_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data_store" / "household_ledger.db"
)
DEFAULT_SIMULATED_CLOCK: str = "2026-12-23T09:30:00+08:00"
SCHEMA_VERSION: str = "ledger.v1"
WAN_FEN: int = 1_000_000  # 1万元 = 1,000,000分

# Exact canonical templates (never mutate shared objects across households!)
HOUSEHOLD_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "H_BASE": {
        "name": "标准家庭现金流演练户",
        "timezone": "Asia/Shanghai",
        "currency": "CNY",
        "demand_cash_fen": 8_000_000,       # 8万活期
        "reserve_included_fen": 3_000_000,  # 其中3万不可动用备用金
        "reserve_separate_fen": 0,
        "term_deposits": [
            {
                "bucket_id": "td_1",
                "amount_fen": 6_000_000,    # 6万锁定定存
                "maturity_month": 4,        # 第4个月到期
                "maturity_date_known": True,
                "early_withdrawal_allowed": False,
                "early_withdrawal_terms_known": False,
                "early_withdrawal_penalty_bps": 0,
            }
        ],
        "positions": [
            {
                "asset_id": "FUND_EQUITY_A",
                "actual_ticker": "510300",
                "market_value_fen": 10_000_000,  # 10万基金当前市值
                "unit_price_fen": 100,           # 1.00元/份 => 100,000份
                "cost_fen": 10_000_000,
                "fee_bps": 10,                   # 10 bp 赎回费
                "lot_size": "1",
                "min_order_fen": 10_000,         # 最低100元
                "settlement_lag_days": 1,
            }
        ],
    },
    "SIMPLE_10W": {
        "name": "十万基础资金户",
        "timezone": "Asia/Shanghai",
        "currency": "CNY",
        "demand_cash_fen": 10_000_000,
        "reserve_included_fen": 0,
        "reserve_separate_fen": 0,
        "term_deposits": [],
        "positions": [],
    },
}


class LedgerError(Exception):
    """Structured domain error mapped cleanly to HTTP status codes."""

    def __init__(
        self,
        code: str,
        message_cn: str,
        http_status: int = 400,
        retryable: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(f"[{code}] {message_cn}")
        self.code = code
        self.message_cn = message_cn
        self.http_status = http_status
        self.retryable = retryable
        self.details = details or {}


# =============================================================================
# Time & Monetary Utilities (Strict RFC 3339 + Integer Fen)
# =============================================================================

def parse_rfc3339(ts: str) -> datetime:
    norm = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError as exc:
        raise LedgerError("INVALID_TIMESTAMP", f"非法时间格式: {ts}", 422) from exc
    if dt.tzinfo is None:
        raise LedgerError("INVALID_TIMESTAMP", "时间必须包含时区偏移", 422)
    return dt


def to_utc_iso(ts: str | datetime) -> str:
    dt = parse_rfc3339(ts) if isinstance(ts, str) else ts
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def to_shanghai_iso(ts: str | datetime) -> str:
    dt = parse_rfc3339(ts) if isinstance(ts, str) else ts
    return dt.astimezone(SHANGHAI_TZ).replace(microsecond=0).isoformat()


def add_months_iso(base_iso: str, months: int) -> str:
    dt = parse_rfc3339(base_iso).astimezone(SHANGHAI_TZ)
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    out = dt.replace(year=year, month=month, day=day)
    return out.replace(microsecond=0).isoformat()


def add_days_iso(base_iso: str, days: int) -> str:
    dt = parse_rfc3339(base_iso).astimezone(SHANGHAI_TZ)
    return (dt + timedelta(days=days)).replace(microsecond=0).isoformat()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(obj: Any) -> str:
    raw = obj.encode("utf-8") if isinstance(obj, str) else canonical_json(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def calc_fee_fen(gross_fen: int, fee_bps: int = 10) -> int:
    """Exact half-up basis-point fee calculation matching NEON reference grid."""
    if gross_fen <= 0 or fee_bps <= 0:
        return 0
    return (gross_fen * fee_bps + 5_000) // 10_000


def solve_gross_for_net_fen(net_needed_fen: int, max_gross_fen: int, fee_bps: int = 10) -> int:
    """Minimum integer gross_fen <= max_gross_fen such that gross_fen - fee(gross_fen) >= net_needed_fen."""
    if net_needed_fen <= 0 or max_gross_fen <= 0:
        return 0
    lo, hi = 0, max_gross_fen
    while lo < hi:
        mid = (lo + hi) // 2
        if mid - calc_fee_fen(mid, fee_bps) < net_needed_fen:
            lo = mid + 1
        else:
            hi = mid
    return lo


def solve_whole_unit_gross_for_net_fen(
    net_needed_fen: int,
    max_gross_fen: int,
    unit_price_fen: int = 100,
    fee_bps: int = 10,
) -> Dict[str, int]:
    """
    Minimum integer share/unit count (multiples of unit_price_fen) <= max_gross_fen
    whose net proceeds >= net_needed_fen (`U2.08` / S11 whole-share check).
    """
    if unit_price_fen <= 0:
        raise LedgerError("INVALID_UNIT_PRICE", "单位价格必须大于0", 422)
    max_units = max_gross_fen // unit_price_fen
    if net_needed_fen <= 0 or max_units <= 0:
        return {"units": 0, "gross_fen": 0, "fee_fen": 0, "net_fen": 0, "residue_fen": 0}
    lo, hi = 0, max_units
    while lo < hi:
        mid = (lo + hi) // 2
        g = mid * unit_price_fen
        if g - calc_fee_fen(g, fee_bps) < net_needed_fen:
            lo = mid + 1
        else:
            hi = mid
    g = lo * unit_price_fen
    f = calc_fee_fen(g, fee_bps)
    net = max(0, g - f)
    residue = max(0, net - net_needed_fen)
    return {"units": lo, "gross_fen": g, "fee_fen": f, "net_fen": net, "residue_fen": residue}


def dec_str(val: Decimal | str | int) -> str:
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return format(d.normalize(), "f") if d != 0 else "0"


# =============================================================================
# Core Ledger Engine
# =============================================================================

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, threading.RLock] = {}


def _get_path_lock(db_key: str) -> threading.RLock:
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(db_key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[db_key] = lock
        return lock


class HouseholdLedger:
    """Atomic, SQLite-backed Double-Entry Household Wealth Ledger & Event-Sourced Engine."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_LEDGER_DB_PATH,
        initial_clock: str = DEFAULT_SIMULATED_CLOCK,
    ) -> None:
        self.is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self.is_memory else str(Path(db_path).resolve())
        self._lock = threading.RLock() if self.is_memory else _get_path_lock(self.db_path)
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._default_clock = to_shanghai_iso(initial_clock)
        self.brokerage_connected: bool = False  # Strictly simulated trading only!

        if self.is_memory:
            self._mem_conn = self._open_conn()
        self._init_schema()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=15.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE transactions
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        if not self.is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        if self.is_memory:
            with self._lock:
                assert self._mem_conn is not None
                yield self._mem_conn
        else:
            conn = self._open_conn()
            try:
                yield conn
            finally:
                conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Short atomic transaction using SQLite BEGIN IMMEDIATE."""
        with self._lock:
            if self.is_memory:
                assert self._mem_conn is not None
                conn = self._mem_conn
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    yield conn
                    conn.execute("COMMIT;")
                except Exception:
                    conn.execute("ROLLBACK;")
                    raise
            else:
                conn = self._open_conn()
                try:
                    for attempt in range(10):
                        try:
                            conn.execute("BEGIN IMMEDIATE;")
                            break
                        except sqlite3.OperationalError as exc:
                            if "locked" in str(exc).lower() and attempt < 9:
                                time.sleep(0.02 * (attempt + 1))
                                continue
                            raise
                    try:
                        yield conn
                        conn.execute("COMMIT;")
                    except Exception:
                        conn.execute("ROLLBACK;")
                        raise
                finally:
                    conn.close()

    # -------------------------------------------------------------------------
    # Schema Initialization
    # -------------------------------------------------------------------------

    def _init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS principal_registry (
            principal TEXT PRIMARY KEY,
            role TEXT NOT NULL CHECK(role IN ('client', 'advisor', 'researcher', 'system')),
            tenant_id TEXT NOT NULL DEFAULT 'default',
            allowed_households_json TEXT NOT NULL DEFAULT '[]',
            allowed_branches_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            session_id TEXT NOT NULL DEFAULT '',
            principal TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('client', 'advisor', 'researcher', 'system')),
            tenant_id TEXT NOT NULL DEFAULT 'default',
            auth_mode TEXT NOT NULL DEFAULT 'authoritative',
            allowed_households_json TEXT NOT NULL,
            allowed_branches_json TEXT NOT NULL,
            valid_from TEXT NOT NULL,
            valid_to TEXT NOT NULL,
            revoked INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS households (
            household_id TEXT PRIMARY KEY,
            template_id TEXT,
            owner_ref TEXT NOT NULL,
            tenant_id TEXT NOT NULL DEFAULT 'default',
            name TEXT NOT NULL,
            timezone TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memberships (
            membership_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL REFERENCES households(household_id),
            principal TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('client', 'advisor', 'researcher', 'system')),
            valid_from TEXT NOT NULL,
            valid_to TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS accounts (
            account_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL REFERENCES households(household_id),
            currency TEXT NOT NULL DEFAULT 'CNY',
            mode TEXT NOT NULL DEFAULT 'SIMULATED',
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            account_version INTEGER NOT NULL DEFAULT 1,
            fact_version INTEGER NOT NULL DEFAULT 1,
            constraint_version INTEGER NOT NULL DEFAULT 1,
            last_seq INTEGER NOT NULL DEFAULT 0,
            market_snapshot_id TEXT NOT NULL,
            clock_at TEXT NOT NULL,
            base_clock_at TEXT NOT NULL,
            brokerage_connected INTEGER NOT NULL DEFAULT 0,
            sync_status TEXT NOT NULL DEFAULT 'synced',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS account_scopes (
            scope_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            household_id TEXT NOT NULL REFERENCES households(household_id),
            principal TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS facts (
            fact_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value_json TEXT NOT NULL,
            source TEXT NOT NULL,
            effective_at TEXT NOT NULL,
            known_at TEXT NOT NULL,
            confirmed_at TEXT,
            supersedes TEXT,
            status TEXT NOT NULL CHECK(status IN ('CONFIRMED','PENDING_REVIEW','CONFLICT','SUPERSEDED')),
            visibility TEXT NOT NULL DEFAULT 'client',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS goals (
            goal_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            name TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 1,
            hard INTEGER NOT NULL DEFAULT 1,
            target_at TEXT,
            amount_fen INTEGER NOT NULL CHECK(amount_fen >= 0),
            status TEXT NOT NULL DEFAULT 'ACTIVE',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bills (
            bill_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            goal_id TEXT,
            purpose TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 1,
            hard INTEGER NOT NULL DEFAULT 1,
            due_at TEXT NOT NULL,
            due_month INTEGER,
            due_date_known INTEGER NOT NULL DEFAULT 1,
            amount_fen INTEGER NOT NULL CHECK(amount_fen >= 0),
            charge_state TEXT NOT NULL CHECK(charge_state IN ('PLANNED','DUE','PAID_ON_TIME','OVERDUE','PARTLY_CURED','CURED')),
            original_due_shortfall_fen INTEGER NOT NULL DEFAULT 0 CHECK(original_due_shortfall_fen >= 0),
            paid_on_time_fen INTEGER NOT NULL DEFAULT 0 CHECK(paid_on_time_fen >= 0),
            late_paid_fen INTEGER NOT NULL DEFAULT 0 CHECK(late_paid_fen >= 0),
            outstanding_fen INTEGER NOT NULL DEFAULT 0 CHECK(outstanding_fen >= 0),
            version INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS reservations (
            allocation_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            purpose TEXT NOT NULL,
            goal_id TEXT,
            bill_id TEXT,
            order_id TEXT,
            amount_fen INTEGER NOT NULL CHECK(amount_fen >= 0),
            released_at TEXT,
            expires_at TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS instruments (
            instrument_id TEXT PRIMARY KEY,
            product_type TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'CNY',
            lot_size TEXT NOT NULL DEFAULT '1',
            min_order_fen INTEGER NOT NULL DEFAULT 10000,
            cutoff TEXT NOT NULL DEFAULT '15:00+08:00',
            calendar_id TEXT NOT NULL DEFAULT 'CN_SSE_2026',
            settlement_rule TEXT NOT NULL DEFAULT 'T+1',
            settlement_lag_days INTEGER NOT NULL DEFAULT 1,
            fee_bps INTEGER NOT NULL DEFAULT 10,
            nav_fen INTEGER NOT NULL DEFAULT 100,
            early_withdrawal_terms_json TEXT,
            effective_from TEXT NOT NULL,
            known_at TEXT NOT NULL,
            source_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cash_accounts (
            bucket_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('DEMAND_CASH','RESERVE_SEPARATE','TERM_DEPOSIT')),
            currency TEXT NOT NULL DEFAULT 'CNY',
            settled_fen INTEGER NOT NULL CHECK(settled_fen >= 0),
            reserve_included_fen INTEGER NOT NULL DEFAULT 0 CHECK(reserve_included_fen >= 0),
            maturity_at TEXT,
            maturity_month INTEGER,
            maturity_date_known INTEGER NOT NULL DEFAULT 1,
            early_withdrawal_allowed INTEGER NOT NULL DEFAULT 0,
            early_withdrawal_terms_known INTEGER NOT NULL DEFAULT 0,
            early_withdrawal_penalty_bps INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK(status IN ('ACTIVE','LOCKED','MATURED','CLOSED')),
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS positions (
            position_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            asset_id TEXT NOT NULL,
            qty TEXT NOT NULL,
            locked_qty TEXT NOT NULL DEFAULT '0',
            unit_price_fen INTEGER NOT NULL,
            market_value_fen INTEGER NOT NULL CHECK(market_value_fen >= 0),
            locked_fen INTEGER NOT NULL DEFAULT 0 CHECK(locked_fen >= 0),
            cost_fen INTEGER NOT NULL DEFAULT 0,
            actual_ticker TEXT NOT NULL,
            locked_until TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            UNIQUE(account_id, branch_id, asset_id)
        );

        CREATE TABLE IF NOT EXISTS lots (
            lot_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            asset_id TEXT NOT NULL,
            qty TEXT NOT NULL,
            locked_qty TEXT NOT NULL DEFAULT '0',
            cost_fen INTEGER NOT NULL,
            acquired_at TEXT NOT NULL,
            actual_ticker TEXT NOT NULL,
            locked_until TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS receivables (
            settlement_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            fill_id TEXT NOT NULL UNIQUE,
            order_id TEXT NOT NULL,
            direction TEXT NOT NULL DEFAULT 'RECEIVABLE' CHECK(direction IN ('RECEIVABLE','PAYABLE')),
            currency TEXT NOT NULL DEFAULT 'CNY',
            net_fen INTEGER NOT NULL CHECK(net_fen >= 0),
            expected_at TEXT NOT NULL,
            actual_at TEXT,
            status TEXT NOT NULL CHECK(status IN ('PENDING','DELAYED','SETTLED','FAILED_REVIEW')),
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tool_receipts (
            receipt_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            tool_version TEXT NOT NULL,
            data_version TEXT NOT NULL,
            as_of TEXT NOT NULL,
            unit TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('ok','missing','unsupported','error','timeout','stale')),
            arguments_json TEXT NOT NULL,
            result_json TEXT,
            missing_fields_json TEXT NOT NULL,
            source_refs_json TEXT NOT NULL,
            duration_ms INTEGER NOT NULL DEFAULT 0,
            visibility TEXT NOT NULL DEFAULT 'client',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS proposals (
            proposal_id TEXT PRIMARY KEY,
            parent_id TEXT,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            bill_id TEXT,
            basis_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN (
                'DRAFT','NEEDS_FACTS','REVIEW_PENDING','REVIEWED',
                'REJECTED','INFEASIBLE','SUPERSEDED','EXPIRED'
            )),
            net_gap_fen INTEGER,
            tool_receipt_ids_json TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            digest TEXT NOT NULL,
            superseded_reason TEXT,
            follow_up_questions_json TEXT NOT NULL DEFAULT '[]',
            meta_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS proposal_options (
            option_id TEXT PRIMARY KEY,
            proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
            kind TEXT NOT NULL CHECK(kind IN ('HOLD','REDEEM_NOW','REDEEM_LATER','REBALANCE','DEFER','HANDOFF')),
            gross_fen INTEGER NOT NULL CHECK(gross_fen >= 0),
            fee_fen INTEGER NOT NULL CHECK(fee_fen >= 0),
            net_proceeds_fen INTEGER NOT NULL CHECK(net_proceeds_fen >= 0),
            residual_gap_fen INTEGER NOT NULL CHECK(residual_gap_fen >= 0),
            conditional INTEGER NOT NULL DEFAULT 0,
            settles_at TEXT,
            explanation_cn TEXT NOT NULL,
            asset_id TEXT,
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS approvals (
            review_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
            option_id TEXT NOT NULL REFERENCES proposal_options(option_id),
            version_set_json TEXT NOT NULL,
            recomputed_checks_json TEXT NOT NULL,
            decision TEXT NOT NULL CHECK(decision IN ('APPROVED','REJECTED','NEEDS_HUMAN')),
            actor_ref TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS choices (
            choice_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
            option_id TEXT NOT NULL REFERENCES proposal_options(option_id),
            review_id TEXT REFERENCES approvals(review_id),
            decision TEXT NOT NULL CHECK(decision IN ('ACCEPT','PARTIAL','DEFER','DECLINE','HUMAN')),
            actor_ref TEXT NOT NULL,
            accepted_amount_fen INTEGER NOT NULL DEFAULT 0,
            accepted_qty TEXT,
            child_proposal_id TEXT,
            handoff_id TEXT,
            reason TEXT,
            execution_token TEXT,
            execution_token_used INTEGER NOT NULL DEFAULT 0,
            occurred_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            choice_id TEXT REFERENCES choices(choice_id),
            line_no INTEGER NOT NULL DEFAULT 1,
            instrument_id TEXT NOT NULL,
            side TEXT NOT NULL CHECK(side IN ('BUY','SELL')),
            qty TEXT NOT NULL,
            gross_fen INTEGER NOT NULL CHECK(gross_fen >= 0),
            filled_qty TEXT NOT NULL DEFAULT '0',
            filled_gross_fen INTEGER NOT NULL DEFAULT 0,
            filled_fee_fen INTEGER NOT NULL DEFAULT 0,
            filled_net_fen INTEGER NOT NULL DEFAULT 0,
            locked_qty TEXT NOT NULL DEFAULT '0',
            locked_fen INTEGER NOT NULL DEFAULT 0,
            fixed_fee_fen INTEGER,
            committed_freeze_fen INTEGER NOT NULL DEFAULT 0,
            unfilled_freeze_fen INTEGER NOT NULL DEFAULT 0,
            lot_strategy TEXT NOT NULL DEFAULT 'FIFO',
            status TEXT NOT NULL CHECK(status IN (
                'PENDING','OPEN','PARTIALLY_FILLED','FILLED',
                'CANCEL_PENDING','CANCELLED','REJECTED'
            )),
            reject_reason TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            UNIQUE(choice_id, line_no)
        );

        CREATE TABLE IF NOT EXISTS fills (
            fill_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            order_id TEXT NOT NULL REFERENCES orders(order_id),
            settlement_id TEXT NOT NULL,
            side TEXT NOT NULL CHECK(side IN ('BUY','SELL')),
            asset_id TEXT NOT NULL,
            qty TEXT NOT NULL,
            exec_price_fen INTEGER NOT NULL,
            gross_fen INTEGER NOT NULL CHECK(gross_fen > 0),
            fee_fen INTEGER NOT NULL CHECK(fee_fen >= 0),
            net_fen INTEGER NOT NULL CHECK(net_fen > 0),
            cost_basis_fen INTEGER NOT NULL DEFAULT 0,
            realized_pnl_fen INTEGER NOT NULL DEFAULT 0,
            lot_breakdown_json TEXT NOT NULL DEFAULT '[]',
            occurred_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS journal (
            journal_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            event_id TEXT NOT NULL,
            description TEXT NOT NULL,
            reversal_of TEXT,
            occurred_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS entries (
            entry_id TEXT PRIMARY KEY,
            journal_id TEXT NOT NULL REFERENCES journal(journal_id),
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'CNY',
            side TEXT NOT NULL CHECK(side IN ('DEBIT','CREDIT')),
            balance_key TEXT NOT NULL,
            amount_fen INTEGER NOT NULL CHECK(amount_fen > 0),
            source_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS domain_events (
            event_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            account_version INTEGER NOT NULL,
            request_id TEXT NOT NULL,
            actor_kind TEXT NOT NULL CHECK(actor_kind IN ('customer','advisor','system','simulator','reviewer')),
            event_type TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            known_at TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            UNIQUE(branch_id, seq)
        );

        CREATE TABLE IF NOT EXISTS snapshots (
            snapshot_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            last_seq INTEGER NOT NULL,
            account_version INTEGER NOT NULL,
            snapshot_json TEXT NOT NULL,
            snapshot_digest TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS command_log (
            command_id TEXT PRIMARY KEY,
            principal TEXT NOT NULL,
            scope TEXT NOT NULL,
            operation TEXT NOT NULL,
            idem_key TEXT NOT NULL,
            payload_digest TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            result_ref TEXT NOT NULL,
            response_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            UNIQUE(principal, scope, operation, idem_key)
        );

        CREATE TABLE IF NOT EXISTS outbox (
            outbox_id TEXT PRIMARY KEY,
            event_id TEXT NOT NULL UNIQUE,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            published_at TEXT,
            delivery_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS handoffs (
            handoff_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            run_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            proposal_id TEXT,
            choice_id TEXT,
            trigger_reason TEXT NOT NULL,
            facts_json TEXT NOT NULL,
            todos_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('OPEN','RESOLVED')),
            advisor_notes TEXT,
            resolved_by TEXT,
            resolved_at TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bill_payments (
            payment_id TEXT PRIMARY KEY,
            external_payment_id TEXT UNIQUE,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            bill_id TEXT NOT NULL REFERENCES bills(bill_id),
            paid_fen INTEGER NOT NULL CHECK(paid_fen > 0),
            late INTEGER NOT NULL DEFAULT 0,
            journal_id TEXT NOT NULL,
            reversed_by_journal_id TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS import_batches (
            batch_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            source_name TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('CONFIRMED','REVERSED')),
            valid_count INTEGER NOT NULL DEFAULT 0,
            duplicate_count INTEGER NOT NULL DEFAULT 0,
            paired_transfer_count INTEGER NOT NULL DEFAULT 0,
            anomaly_count INTEGER NOT NULL DEFAULT 0,
            net_cash_delta_fen INTEGER NOT NULL DEFAULT 0,
            net_income_delta_fen INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS import_records (
            record_id TEXT PRIMARY KEY,
            batch_id TEXT NOT NULL REFERENCES import_batches(batch_id),
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            external_id TEXT NOT NULL,
            dedup_fingerprint TEXT NOT NULL,
            posted_at TEXT NOT NULL,
            amount_fen INTEGER NOT NULL,
            kind TEXT NOT NULL,
            category TEXT NOT NULL,
            counterparty_account TEXT,
            memo TEXT,
            status TEXT NOT NULL CHECK(status IN ('POSTED','INTERNAL_TRANSFER_PAIRED','ANOMALY','CORRECTED')),
            anomaly_reason TEXT,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            UNIQUE(account_id, external_id)
        );

        CREATE TABLE IF NOT EXISTS import_corrections (
            correction_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL REFERENCES import_records(record_id),
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            old_category TEXT NOT NULL,
            new_category TEXT NOT NULL,
            old_amount_fen INTEGER NOT NULL,
            new_amount_fen INTEGER NOT NULL,
            reason TEXT NOT NULL,
            actor_ref TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS withdrawals (
            withdrawal_id TEXT PRIMARY KEY,
            household_id TEXT NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            bill_id TEXT,
            order_id TEXT,
            amount_fen INTEGER NOT NULL CHECK(amount_fen > 0),
            stage TEXT NOT NULL CHECK(stage IN ('SUBMITTED','FILLED','SETTLED','WITHDRAWABLE','BANK_SETTLED','BILL_PAID')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            schema_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS callback_inbox (
            inbox_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL REFERENCES accounts(account_id),
            external_event_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            event_stage TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('APPLIED','PENDING_OUT_OF_ORDER','DUPLICATE_IGNORED')),
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            UNIQUE(account_id, external_event_id)
        );
        """
        with self._write_tx() as conn:
            for stmt in ddl.strip().split(";"):
                s = stmt.strip()
                if s:
                    conn.execute(s + ";")
            self._ensure_upgrade_columns_tx(conn)

    def _ensure_upgrade_columns_tx(self, conn: sqlite3.Connection) -> None:
        """Non-destructive schema migration for pre-existing SQLite files (`U1.10`)."""
        migrations = [
            ("sessions", "session_id", "TEXT NOT NULL DEFAULT ''"),
            ("sessions", "tenant_id", "TEXT NOT NULL DEFAULT 'default'"),
            ("sessions", "auth_mode", "TEXT NOT NULL DEFAULT 'authoritative'"),
            ("households", "tenant_id", "TEXT NOT NULL DEFAULT 'default'"),
            ("accounts", "sync_status", "TEXT NOT NULL DEFAULT 'synced'"),
            ("receivables", "direction", "TEXT NOT NULL DEFAULT 'RECEIVABLE'"),
            ("orders", "fixed_fee_fen", "INTEGER"),
            ("orders", "committed_freeze_fen", "INTEGER NOT NULL DEFAULT 0"),
            ("orders", "unfilled_freeze_fen", "INTEGER NOT NULL DEFAULT 0"),
            ("orders", "lot_strategy", "TEXT NOT NULL DEFAULT 'FIFO'"),
            ("fills", "cost_basis_fen", "INTEGER NOT NULL DEFAULT 0"),
            ("fills", "realized_pnl_fen", "INTEGER NOT NULL DEFAULT 0"),
            ("fills", "lot_breakdown_json", "TEXT NOT NULL DEFAULT '[]'"),
        ]
        for tbl, col, spec in migrations:
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if col not in cols:
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {spec};")

    # -------------------------------------------------------------------------
    # Trusted Session & RBAC (`T007`, `U1.01`, `U1.02`)
    # -------------------------------------------------------------------------

    def register_principal(
        self,
        principal: str,
        role: str = "client",
        tenant_id: str = "default",
        allowed_households: Optional[Sequence[str]] = None,
        allowed_branches: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Register authoritative server-side principal role & tenant scope (`U1.01`)."""
        if role not in ("client", "advisor", "researcher", "system"):
            raise LedgerError("INVALID_ROLE", f"非法角色: {role}", 422)
        now = to_utc_iso(self._default_clock)
        hh_list = list(allowed_households or [])
        br_list = list(allowed_branches or [])
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO principal_registry(
                    principal, role, tenant_id, allowed_households_json, allowed_branches_json,
                    created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(principal) DO UPDATE SET
                    role = excluded.role,
                    tenant_id = excluded.tenant_id,
                    allowed_households_json = excluded.allowed_households_json,
                    allowed_branches_json = excluded.allowed_branches_json
                """,
                (principal, role, tenant_id, json.dumps(hh_list), json.dumps(br_list), now, SCHEMA_VERSION),
            )
        return {
            "principal": principal,
            "role": role,
            "tenant_id": tenant_id,
            "allowed_households": hh_list,
            "allowed_branches": br_list,
        }

    def issue_session(
        self,
        principal: str,
        role: str = "client",
        allowed_households: Optional[Sequence[str]] = None,
        allowed_branches: Optional[Sequence[str]] = None,
        valid_days: int = 30,
        valid_seconds: Optional[int] = None,
        as_of: Optional[str] = None,
        tenant_id: str = "default",
        auth_mode: str = "authoritative",
    ) -> Dict[str, Any]:
        if role not in ("client", "advisor", "researcher", "system"):
            raise LedgerError("INVALID_ROLE", f"非法角色: {role}", 422)
        base_dt = parse_rfc3339(as_of or self._default_clock)
        now = to_utc_iso(base_dt)
        if valid_seconds is not None:
            valid_to = to_utc_iso(base_dt + timedelta(seconds=int(valid_seconds)))
        else:
            valid_to = to_utc_iso(add_days_iso(as_of or self._default_clock, valid_days))
        session_id = new_id("sid")
        token = new_id("sess")
        hh_list = list(allowed_households or [])
        br_list = list(allowed_branches or [])
        effective_role = role
        effective_tenant = tenant_id

        with self._write_tx() as conn:
            # Authoritative principal registry ALWAYS overrides client-requested role/scope (`U1.01`)!
            reg = conn.execute(
                "SELECT * FROM principal_registry WHERE principal = ?",
                (principal,),
            ).fetchone()
            if reg is not None:
                effective_role = str(reg["role"])
                effective_tenant = str(reg["tenant_id"])
                reg_hhs = set(json.loads(reg["allowed_households_json"]))
                reg_brs = set(json.loads(reg["allowed_branches_json"]))
                # Client cannot escalate into ungranted households/branches!
                hh_list = [h for h in hh_list if h in reg_hhs] if hh_list else sorted(reg_hhs)
                br_list = [b for b in br_list if b in reg_brs] if br_list else sorted(reg_brs)

            conn.execute(
                """
                INSERT INTO sessions(
                    token, session_id, principal, role, tenant_id, auth_mode,
                    allowed_households_json, allowed_branches_json,
                    valid_from, valid_to, revoked, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,0,?,?)
                """,
                (
                    token,
                    session_id,
                    principal,
                    effective_role,
                    effective_tenant,
                    auth_mode,
                    json.dumps(hh_list),
                    json.dumps(br_list),
                    now,
                    valid_to,
                    now,
                    SCHEMA_VERSION,
                ),
            )
        return {
            "session_id": session_id,
            "token": token,
            "principal": principal,
            "role": effective_role,
            "tenant_id": effective_tenant,
            "auth_mode": auth_mode,
            "allowed_households": hh_list,
            "allowed_branches": br_list,
            "valid_from": now,
            "valid_to": valid_to,
        }

    def revoke_session(self, token: str) -> Dict[str, Any]:
        """Explicitly revoke a session token (`U1.02`)."""
        with self._write_tx() as conn:
            row = conn.execute("SELECT session_id FROM sessions WHERE token = ?", (token,)).fetchone()
            if not row:
                raise LedgerError("UNAUTHORIZED", "会话不存在", 401)
            conn.execute("UPDATE sessions SET revoked = 1 WHERE token = ?", (token,))
            return {"session_id": row["session_id"], "revoked": True}

    def grant_session_scope(
        self,
        token: str,
        household_id: Optional[str] = None,
        branch_id: Optional[str] = None,
    ) -> None:
        with self._write_tx() as conn:
            self._grant_session_scope_tx(conn, token, household_id, branch_id)

    def _grant_session_scope_tx(
        self,
        conn: sqlite3.Connection,
        token: str,
        household_id: Optional[str] = None,
        branch_id: Optional[str] = None,
    ) -> None:
        row = conn.execute(
            "SELECT allowed_households_json, allowed_branches_json FROM sessions WHERE token = ?",
            (token,),
        ).fetchone()
        if not row:
            return
        hhs = json.loads(row["allowed_households_json"])
        brs = json.loads(row["allowed_branches_json"])
        if household_id and household_id not in hhs:
            hhs.append(household_id)
        if branch_id and branch_id not in brs:
            brs.append(branch_id)
        conn.execute(
            "UPDATE sessions SET allowed_households_json = ?, allowed_branches_json = ? WHERE token = ?",
            (json.dumps(hhs), json.dumps(brs), token),
        )

    def _authenticate_tx(
        self,
        conn: sqlite3.Connection,
        token: Optional[str],
        check_clock_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not token:
            raise LedgerError("UNAUTHORIZED", "缺少有效会话令牌", 401)
        row = conn.execute(
            "SELECT * FROM sessions WHERE token = ? AND revoked = 0",
            (token,),
        ).fetchone()
        if not row:
            raise LedgerError("UNAUTHORIZED", "会话无效或已吊销", 401)
        ref_clock = parse_rfc3339(check_clock_iso or self._default_clock)
        if ref_clock > parse_rfc3339(row["valid_to"]):
            raise LedgerError("SESSION_EXPIRED", "会话已过期，请重新认证", 401)
        return {
            "session_id": row["session_id"] or "sid_legacy",
            "token": row["token"],
            "principal": row["principal"],
            "role": row["role"],
            "tenant_id": row["tenant_id"] or "default",
            "auth_mode": row["auth_mode"] or "authoritative",
            "allowed_households": json.loads(row["allowed_households_json"]),
            "allowed_branches": json.loads(row["allowed_branches_json"]),
            "valid_from": row["valid_from"],
            "valid_to": row["valid_to"],
        }

    def get_me(self, token: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token, check_clock_iso=as_of)
            hhs = self._list_authorized_households_tx(conn, sess)
            return {
                "session_id": sess["session_id"],
                "principal": sess["principal"],
                "role": sess["role"],
                "tenant_id": sess["tenant_id"],
                "auth_mode": sess["auth_mode"],
                "allowed_household_ids": [h["household_id"] for h in hhs],
                "households": hhs,
            }

    def _list_authorized_households_tx(
        self, conn: sqlite3.Connection, sess: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        if sess["role"] == "system":
            rows = conn.execute(
                "SELECT * FROM households WHERE tenant_id = ? ORDER BY created_at",
                (sess["tenant_id"],),
            ).fetchall()
        else:
            allowed_hhs = set(sess["allowed_households"])
            m_rows = conn.execute(
                "SELECT household_id FROM memberships WHERE principal = ?",
                (sess["principal"],),
            ).fetchall()
            for mr in m_rows:
                allowed_hhs.add(mr["household_id"])
            if not allowed_hhs:
                return []
            placeholders = ",".join("?" for _ in allowed_hhs)
            rows = conn.execute(
                f"SELECT * FROM households WHERE household_id IN ({placeholders}) AND tenant_id = ? ORDER BY created_at",
                (*sorted(allowed_hhs), sess["tenant_id"]),
            ).fetchall()
        out = []
        for r in rows:
            accts = conn.execute(
                "SELECT account_id, branch_id, run_id, currency, account_version, clock_at FROM accounts WHERE household_id = ?",
                (r["household_id"],),
            ).fetchall()
            out.append(
                {
                    "household_id": r["household_id"],
                    "template_id": r["template_id"],
                    "owner_ref": r["owner_ref"],
                    "tenant_id": r["tenant_id"],
                    "name": r["name"],
                    "timezone": r["timezone"],
                    "accounts": [dict(a) for a in accts],
                }
            )
        return out

    def _authorize_account_tx(
        self,
        conn: sqlite3.Connection,
        sess: Dict[str, Any],
        account_id: str,
        branch_id: Optional[str] = None,
        forged_owner_id: Optional[str] = None,
        requested_role: Optional[str] = None,
    ) -> sqlite3.Row:
        """Strictly verify session -> tenant -> membership/scope -> account/branch ownership."""
        acct = conn.execute(
            "SELECT * FROM accounts WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if not acct:
            raise LedgerError("NOT_FOUND", "账户不存在或无权访问", 404)

        # Enforce tenant isolation (`U1.02` org/tenant switch!)
        hh_row = conn.execute(
            "SELECT tenant_id FROM households WHERE household_id = ?",
            (acct["household_id"],),
        ).fetchone()
        if hh_row and (hh_row["tenant_id"] or "default") != sess["tenant_id"]:
            raise LedgerError("FORBIDDEN_TENANT", "无权跨组织访问其他租户账户资源", 403)

        # Client UI role selector can NEVER escalate server permissions (`U1.01`)!
        if requested_role and requested_role != sess["role"] and sess["role"] == "client":
            raise LedgerError("FORBIDDEN_ROLE_ESCALATION", "客户端角色切换不可提升服务端权限", 403)

        if branch_id and branch_id != acct["branch_id"]:
            raise LedgerError("FORBIDDEN_BRANCH", "无权访问目标分支", 403)

        if sess["role"] == "system":
            return acct

        hh_id = acct["household_id"]
        # Forged owner_id is NEVER trusted! Reject if caller attempts to spoof another owner or lacks scope.
        has_hh_scope = hh_id in sess["allowed_households"]
        has_membership = (
            conn.execute(
                "SELECT 1 FROM memberships WHERE household_id = ? AND principal = ?",
                (hh_id, sess["principal"]),
            ).fetchone()
            is not None
        )
        has_acct_scope = (
            conn.execute(
                "SELECT 1 FROM account_scopes WHERE account_id = ? AND principal = ? AND branch_id = ?",
                (account_id, sess["principal"], acct["branch_id"]),
            ).fetchone()
            is not None
        )
        branch_ok = (
            not sess["allowed_branches"]
            or acct["branch_id"] in sess["allowed_branches"]
            or has_acct_scope
        )

        if not ((has_hh_scope or has_membership or has_acct_scope) and branch_ok):
            raise LedgerError(
                "FORBIDDEN",
                "无权访问该家庭或账户资源（会话作用域不匹配）",
                403,
                details={"account_id": account_id},
            )
        if forged_owner_id and forged_owner_id != sess["principal"]:
            raise LedgerError(
                "FORBIDDEN_OWNER_MISMATCH",
                "禁止使用与可信会话不符的 owner_id",
                403,
            )
        return acct

    # -------------------------------------------------------------------------
    # Idempotency Helper (`T008`) — checked BEFORE stale-version checks!
    # -------------------------------------------------------------------------

    def _check_idempotency_tx(
        self,
        conn: sqlite3.Connection,
        principal: str,
        scope: str,
        operation: str,
        idem_key: Optional[str],
        payload_digest: str,
    ) -> Optional[Dict[str, Any]]:
        if not idem_key:
            return None
        row = conn.execute(
            """
            SELECT payload_digest, status_code, result_ref, response_json
            FROM command_log
            WHERE principal = ? AND scope = ? AND operation = ? AND idem_key = ?
            """,
            (principal, scope, operation, idem_key),
        ).fetchone()
        if not row:
            return None
        if row["payload_digest"] != payload_digest:
            raise LedgerError(
                "IDEMPOTENCY_CONFLICT",
                "相同幂等键提交了不同业务负载",
                409,
                retryable=False,
                details={"idem_key": idem_key, "operation": operation},
            )
        return json.loads(row["response_json"])

    def _record_idempotency_tx(
        self,
        conn: sqlite3.Connection,
        principal: str,
        scope: str,
        operation: str,
        idem_key: Optional[str],
        payload_digest: str,
        result_ref: str,
        response_obj: Dict[str, Any],
        now_utc: str,
        status_code: int = 200,
    ) -> None:
        if not idem_key:
            return
        conn.execute(
            """
            INSERT INTO command_log(
                command_id, principal, scope, operation, idem_key,
                payload_digest, status_code, result_ref, response_json,
                created_at, schema_version
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                new_id("cmd"),
                principal,
                scope,
                operation,
                idem_key,
                payload_digest,
                status_code,
                result_ref,
                canonical_json(response_obj),
                now_utc,
                SCHEMA_VERSION,
            ),
        )

    def lookup_command(
        self,
        token: str,
        idem_key: str,
        scope: Optional[str] = None,
        operation: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token)
            sql = "SELECT * FROM command_log WHERE principal = ? AND idem_key = ?"
            params: List[Any] = [sess["principal"], idem_key]
            if scope:
                sql += " AND scope = ?"
                params.append(scope)
            if operation:
                sql += " AND operation = ?"
                params.append(operation)
            row = conn.execute(sql, tuple(params)).fetchone()
            if not row:
                raise LedgerError("COMMAND_NOT_FOUND", "当前作用域内未找到该请求回执", 404)
            return {
                "command_id": row["command_id"],
                "principal": row["principal"],
                "scope": row["scope"],
                "operation": row["operation"],
                "idem_key": row["idem_key"],
                "payload_digest": row["payload_digest"],
                "status_code": row["status_code"],
                "result_ref": row["result_ref"],
                "response": json.loads(row["response_json"]),
                "created_at": row["created_at"],
            }

    # -------------------------------------------------------------------------
    # Double-Entry Journal & Event Store Primitives (`T011`, `T026`)
    # -------------------------------------------------------------------------

    def _append_event_tx(
        self,
        conn: sqlite3.Connection,
        acct: sqlite3.Row,
        request_id: str,
        actor_kind: str,
        event_type: str,
        payload: Dict[str, Any],
        occurred_at: Optional[str] = None,
        known_at: Optional[str] = None,
        bump_account_version: bool = False,
        bump_fact_version: bool = False,
        bump_constraint_version: bool = False,
        new_market_snapshot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Re-read fresh account versions inside transaction!
        fresh = conn.execute(
            "SELECT * FROM accounts WHERE account_id = ?",
            (acct["account_id"],),
        ).fetchone()
        next_seq = int(fresh["last_seq"]) + 1
        next_av = int(fresh["account_version"]) + (1 if bump_account_version else 0)
        next_fv = int(fresh["fact_version"]) + (1 if bump_fact_version else 0)
        next_cv = int(fresh["constraint_version"]) + (1 if bump_constraint_version else 0)
        msid = new_market_snapshot_id or fresh["market_snapshot_id"]
        clock_sh = to_shanghai_iso(occurred_at or fresh["clock_at"])
        known_sh = to_shanghai_iso(known_at or fresh["clock_at"])
        recorded_sh = to_shanghai_iso(fresh["clock_at"])
        now_utc = to_utc_iso(fresh["clock_at"])
        event_id = new_id("evt")

        conn.execute(
            """
            UPDATE accounts
            SET last_seq = ?, account_version = ?, fact_version = ?,
                constraint_version = ?, market_snapshot_id = ?
            WHERE account_id = ? AND last_seq = ?
            """,
            (next_seq, next_av, next_fv, next_cv, msid, fresh["account_id"], fresh["last_seq"]),
        )
        if conn.total_changes == 0:
            raise LedgerError("CONCURRENCY_CONFLICT", "账户并发版本冲突", 409, retryable=True)

        conn.execute(
            """
            INSERT INTO domain_events(
                event_id, household_id, account_id, run_id, branch_id,
                seq, account_version, request_id, actor_kind, event_type,
                occurred_at, known_at, recorded_at, payload_json, created_at, schema_version
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                event_id,
                fresh["household_id"],
                fresh["account_id"],
                fresh["run_id"],
                fresh["branch_id"],
                next_seq,
                next_av,
                request_id,
                actor_kind,
                event_type,
                clock_sh,
                known_sh,
                recorded_sh,
                canonical_json(payload),
                now_utc,
                "event.v1",
            ),
        )
        # Write to transactional outbox (unpublished until explicitly dispatched)
        conn.execute(
            """
            INSERT INTO outbox(
                outbox_id, event_id, household_id, account_id, run_id, branch_id,
                topic, payload_json, published_at, delivery_count, created_at, schema_version
            ) VALUES (?,?,?,?,?,?,?,?,NULL,0,?,?)
            """,
            (
                new_id("out"),
                event_id,
                fresh["household_id"],
                fresh["account_id"],
                fresh["run_id"],
                fresh["branch_id"],
                f"ledger.{event_type.lower()}",
                canonical_json(
                    {
                        "event_id": event_id,
                        "seq": next_seq,
                        "event_type": event_type,
                        "payload": payload,
                    }
                ),
                now_utc,
                SCHEMA_VERSION,
            ),
        )
        return {
            "schema_version": "event.v1",
            "household_id": fresh["household_id"],
            "account_id": fresh["account_id"],
            "run_id": fresh["run_id"],
            "branch_id": fresh["branch_id"],
            "event_id": event_id,
            "seq": next_seq,
            "account_version": next_av,
            "request_id": request_id,
            "actor_kind": actor_kind,
            "event_type": event_type,
            "occurred_at": clock_sh,
            "known_at": known_sh,
            "recorded_at": recorded_sh,
            "payload": payload,
        }

    def _post_journal_tx(
        self,
        conn: sqlite3.Connection,
        acct: sqlite3.Row,
        event_id: str,
        description: str,
        lines: Sequence[Tuple[str, str, str, int, str]],
        occurred_at: Optional[str] = None,
        reversal_of: Optional[str] = None,
        inject_crash_mid_journal: bool = False,
    ) -> str:
        """
        Post a strictly balanced double-entry journal.
        Each line: (currency, side['DEBIT'|'CREDIT'], balance_key, amount_fen, source_id).
        """
        if not lines:
            raise LedgerError("EMPTY_JOURNAL", "分录不能为空", 500)
        by_ccy: Dict[str, Dict[str, int]] = {}
        for ccy, side, _, amt, _ in lines:
            if side not in ("DEBIT", "CREDIT"):
                raise LedgerError("INVALID_JOURNAL_SIDE", f"非法借贷方向: {side}", 500)
            if amt <= 0:
                raise LedgerError("INVALID_JOURNAL_AMOUNT", f"分录金额必须大于0: {amt}", 500)
            by_ccy.setdefault(ccy, {"DEBIT": 0, "CREDIT": 0})
            by_ccy[ccy][side] += amt
        for ccy, totals in by_ccy.items():
            if totals["DEBIT"] != totals["CREDIT"]:
                raise LedgerError(
                    "JOURNAL_IMBALANCE",
                    f"币种 {ccy} 借贷不平: DEBIT={totals['DEBIT']} != CREDIT={totals['CREDIT']}",
                    500,
                )

        journal_id = new_id("jrn")
        occ = to_shanghai_iso(occurred_at or acct["clock_at"])
        now_utc = to_utc_iso(acct["clock_at"])
        conn.execute(
            """
            INSERT INTO journal(
                journal_id, household_id, account_id, run_id, branch_id,
                event_id, description, reversal_of, occurred_at, created_at, schema_version
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                journal_id,
                acct["household_id"],
                acct["account_id"],
                acct["run_id"],
                acct["branch_id"],
                event_id,
                description,
                reversal_of,
                occ,
                now_utc,
                SCHEMA_VERSION,
            ),
        )
        for idx, (ccy, side, balance_key, amt, source_id) in enumerate(lines):
            if inject_crash_mid_journal and idx == 1:
                raise RuntimeError("SIMULATED_CRASH_MID_JOURNAL")
            conn.execute(
                """
                INSERT INTO entries(
                    entry_id, journal_id, household_id, account_id, run_id, branch_id,
                    currency, side, balance_key, amount_fen, source_id, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    new_id("ent"),
                    journal_id,
                    acct["household_id"],
                    acct["account_id"],
                    acct["run_id"],
                    acct["branch_id"],
                    ccy,
                    side,
                    balance_key,
                    amt,
                    source_id,
                    now_utc,
                    SCHEMA_VERSION,
                ),
            )
        return journal_id

    def _record_tool_receipt_tx(
        self,
        conn: sqlite3.Connection,
        acct: sqlite3.Row,
        request_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        status: str,
        result: Optional[Dict[str, Any]],
        missing_fields: Sequence[str],
        source_refs: Sequence[str],
        unit: str = "fen",
        duration_ms: int = 1,
    ) -> Dict[str, Any]:
        receipt_id = new_id("rcpt")
        as_of = to_shanghai_iso(acct["clock_at"])
        now_utc = to_utc_iso(acct["clock_at"])
        if status == "ok":
            assert result and len(result) > 0 and len(source_refs) > 0 and len(missing_fields) == 0
        else:
            result = None
            if status == "missing":
                assert len(missing_fields) > 0
        conn.execute(
            """
            INSERT INTO tool_receipts(
                receipt_id, household_id, account_id, run_id, branch_id, request_id,
                tool_name, tool_version, data_version, as_of, unit, status,
                arguments_json, result_json, missing_fields_json, source_refs_json,
                duration_ms, visibility, created_at, schema_version
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                receipt_id,
                acct["household_id"],
                acct["account_id"],
                acct["run_id"],
                acct["branch_id"],
                request_id,
                tool_name,
                "1.0.0",
                f"v{acct['account_version']}.{acct['fact_version']}.{acct['constraint_version']}",
                as_of,
                unit,
                status,
                canonical_json(arguments),
                canonical_json(result) if result is not None else None,
                canonical_json(list(missing_fields)),
                canonical_json(list(source_refs)),
                duration_ms,
                "client",
                now_utc,
                "tool_receipt.v1",
            ),
        )
        return {
            "schema_version": "tool_receipt.v1",
            "household_id": acct["household_id"],
            "account_id": acct["account_id"],
            "run_id": acct["run_id"],
            "branch_id": acct["branch_id"],
            "request_id": request_id,
            "receipt_id": receipt_id,
            "tool_name": tool_name,
            "tool_version": "1.0.0",
            "data_version": f"v{acct['account_version']}.{acct['fact_version']}.{acct['constraint_version']}",
            "as_of": as_of,
            "unit": unit,
            "status": status,
            "arguments": arguments,
            "result": result,
            "missing_fields": list(missing_fields),
            "source_refs": list(source_refs),
            "duration_ms": duration_ms,
        }

    # -------------------------------------------------------------------------
    # Household & Account Creation (`T006`, `T013`)
    # -------------------------------------------------------------------------

    def create_household_from_template(
        self,
        token: str,
        template_id: Optional[str] = "H_BASE",
        name: Optional[str] = None,
        demand_cash_fen: Optional[int] = None,
        reserve_included_fen: Optional[int] = None,
        reserve_separate_fen: Optional[int] = None,
        term_deposits: Optional[List[Dict[str, Any]]] = None,
        positions: Optional[List[Dict[str, Any]]] = None,
        clock_at: Optional[str] = None,
        request_id: Optional[str] = None,
        idem_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or new_id("req")
        tpl = HOUSEHOLD_TEMPLATES.get(template_id or "H_BASE")
        if template_id and tpl is None:
            raise LedgerError("UNKNOWN_TEMPLATE", f"未知模板: {template_id}", 422)
        base = tpl or HOUSEHOLD_TEMPLATES["SIMPLE_10W"]

        hh_name = name or base["name"]
        tz = base["timezone"]
        ccy = base["currency"]
        dc_fen = base["demand_cash_fen"] if demand_cash_fen is None else int(demand_cash_fen)
        res_inc = base["reserve_included_fen"] if reserve_included_fen is None else int(reserve_included_fen)
        res_sep = base["reserve_separate_fen"] if reserve_separate_fen is None else int(reserve_separate_fen)
        tds = list(base["term_deposits"]) if term_deposits is None else list(term_deposits)
        pos_list = list(base["positions"]) if positions is None else list(positions)
        clk = to_shanghai_iso(clock_at or self._default_clock)
        now_utc = to_utc_iso(clk)

        if dc_fen < 0 or res_inc < 0 or res_sep < 0 or res_inc > dc_fen:
            raise LedgerError("INVALID_CASH_RESERVE", "活期金额或备用金配置不合法", 422)

        payload_digest = sha256_hex(
            {
                "template_id": template_id,
                "name": hh_name,
                "dc_fen": dc_fen,
                "res_inc": res_inc,
                "res_sep": res_sep,
                "tds": tds,
                "pos_list": pos_list,
                "clk": clk,
            }
        )

        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            cached = self._check_idempotency_tx(
                conn, sess["principal"], "households", "create_household", idem_key, payload_digest
            )
            if cached is not None:
                return cached

            hh_id = new_id("hh")
            acct_id = new_id("acct")
            run_id = new_id("run")
            branch_id = new_id("br")
            msid = new_id("mkt")

            conn.execute(
                """
                INSERT INTO households(household_id, template_id, owner_ref, tenant_id, name, timezone, created_at, schema_version)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (hh_id, template_id, sess["principal"], sess["tenant_id"], hh_name, tz, now_utc, SCHEMA_VERSION),
            )
            conn.execute(
                """
                INSERT INTO memberships(membership_id, household_id, principal, role, valid_from, valid_to, created_at, schema_version)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (new_id("mem"), hh_id, sess["principal"], sess["role"], now_utc, to_utc_iso(add_days_iso(clk, 365)), now_utc, SCHEMA_VERSION),
            )
            conn.execute(
                """
                INSERT INTO accounts(
                    account_id, household_id, currency, mode, run_id, branch_id,
                    account_version, fact_version, constraint_version, last_seq,
                    market_snapshot_id, clock_at, base_clock_at, brokerage_connected,
                    created_at, schema_version
                ) VALUES (?,?,?,?,?,?,1,1,1,0,?,?,?,0,?,?)
                """,
                (acct_id, hh_id, ccy, "SIMULATED", run_id, branch_id, msid, clk, clk, now_utc, SCHEMA_VERSION),
            )
            conn.execute(
                """
                INSERT INTO account_scopes(scope_id, account_id, household_id, principal, branch_id, role, created_at, schema_version)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (new_id("scp"), acct_id, hh_id, sess["principal"], branch_id, sess["role"], now_utc, SCHEMA_VERSION),
            )
            # Automatically grant the creator session access to the newly created household/branch
            self._grant_session_scope_tx(conn, sess["token"], hh_id, branch_id)

            acct = conn.execute("SELECT * FROM accounts WHERE account_id = ?", (acct_id,)).fetchone()
            journal_lines: List[Tuple[str, str, str, int, str]] = []
            init_buckets: List[Dict[str, Any]] = []
            init_positions: List[Dict[str, Any]] = []
            total_opening_fen = 0

            # Demand cash bucket
            demand_bucket_id = f"{acct_id}_demand"
            conn.execute(
                """
                INSERT INTO cash_accounts(
                    bucket_id, household_id, account_id, run_id, branch_id, kind, currency,
                    settled_fen, reserve_included_fen, maturity_at, maturity_month, maturity_date_known,
                    early_withdrawal_allowed, early_withdrawal_terms_known, early_withdrawal_penalty_bps,
                    status, created_at, schema_version
                ) VALUES (?,?,?,?,?,'DEMAND_CASH',?,?,?,NULL,NULL,1,0,0,0,'ACTIVE',?,?)
                """,
                (demand_bucket_id, hh_id, acct_id, run_id, branch_id, ccy, dc_fen, res_inc, now_utc, SCHEMA_VERSION),
            )
            init_buckets.append(
                {
                    "bucket_id": demand_bucket_id,
                    "kind": "DEMAND_CASH",
                    "settled_fen": dc_fen,
                    "reserve_included_fen": res_inc,
                }
            )
            if dc_fen > 0:
                journal_lines.append((ccy, "DEBIT", f"ASSET:CASH:{demand_bucket_id}", dc_fen, demand_bucket_id))
                total_opening_fen += dc_fen

            # Separate reserve bucket (when reserve is NOT included in demand cash, T013)
            if res_sep > 0:
                res_bucket_id = f"{acct_id}_reserve"
                conn.execute(
                    """
                    INSERT INTO cash_accounts(
                        bucket_id, household_id, account_id, run_id, branch_id, kind, currency,
                        settled_fen, reserve_included_fen, maturity_at, maturity_month, maturity_date_known,
                        early_withdrawal_allowed, early_withdrawal_terms_known, early_withdrawal_penalty_bps,
                        status, created_at, schema_version
                    ) VALUES (?,?,?,?,?,'RESERVE_SEPARATE',?,?,0,NULL,NULL,1,0,0,0,'ACTIVE',?,?)
                    """,
                    (res_bucket_id, hh_id, acct_id, run_id, branch_id, ccy, res_sep, now_utc, SCHEMA_VERSION),
                )
                init_buckets.append(
                    {
                        "bucket_id": res_bucket_id,
                        "kind": "RESERVE_SEPARATE",
                        "settled_fen": res_sep,
                        "reserve_included_fen": 0,
                    }
                )
                journal_lines.append((ccy, "DEBIT", f"ASSET:RESERVE:{res_bucket_id}", res_sep, res_bucket_id))
                total_opening_fen += res_sep

            # Term deposits
            for idx, td in enumerate(tds, start=1):
                td_amt = int(td["amount_fen"])
                td_id = f"{acct_id}_{td.get('bucket_id', f'td_{idx}')}"
                m_month = td.get("maturity_month")
                m_at = td.get("maturity_at")
                if not m_at and m_month is not None:
                    m_at = add_months_iso(clk, int(m_month))
                m_known = 1 if td.get("maturity_date_known", True) else 0
                ew_allowed = 1 if td.get("early_withdrawal_allowed", False) else 0
                ew_known = 1 if td.get("early_withdrawal_terms_known", False) else 0
                ew_pen = int(td.get("early_withdrawal_penalty_bps", 0))
                conn.execute(
                    """
                    INSERT INTO cash_accounts(
                        bucket_id, household_id, account_id, run_id, branch_id, kind, currency,
                        settled_fen, reserve_included_fen, maturity_at, maturity_month, maturity_date_known,
                        early_withdrawal_allowed, early_withdrawal_terms_known, early_withdrawal_penalty_bps,
                        status, created_at, schema_version
                    ) VALUES (?,?,?,?,?,'TERM_DEPOSIT',?,?,0,?,?,?,?,?,?,'LOCKED',?,?)
                    """,
                    (
                        td_id, hh_id, acct_id, run_id, branch_id, ccy, td_amt,
                        m_at, m_month, m_known, ew_allowed, ew_known, ew_pen,
                        now_utc, SCHEMA_VERSION,
                    ),
                )
                init_buckets.append(
                    {
                        "bucket_id": td_id,
                        "kind": "TERM_DEPOSIT",
                        "settled_fen": td_amt,
                        "maturity_at": m_at,
                        "maturity_month": m_month,
                        "maturity_date_known": bool(m_known),
                        "early_withdrawal_allowed": bool(ew_allowed),
                        "early_withdrawal_terms_known": bool(ew_known),
                        "early_withdrawal_penalty_bps": ew_pen,
                    }
                )
                if td_amt > 0:
                    journal_lines.append((ccy, "DEBIT", f"ASSET:TERM_DEPOSIT:{td_id}", td_amt, td_id))
                    total_opening_fen += td_amt

            # Positions & Instruments
            for pos in pos_list:
                asset_id = str(pos["asset_id"])
                ticker = str(pos.get("actual_ticker", asset_id))
                mv_fen = int(pos["market_value_fen"])
                up_fen = int(pos.get("unit_price_fen", 100))
                cost_fen = int(pos.get("cost_fen", mv_fen))
                fee_bps = int(pos.get("fee_bps", 10))
                lot_size = str(pos.get("lot_size", "1"))
                min_order_fen = int(pos.get("min_order_fen", 10_000))
                settle_lag = int(pos.get("settlement_lag_days", 1))
                qty_dec = (Decimal(mv_fen) / Decimal(up_fen)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

                conn.execute(
                    """
                    INSERT OR IGNORE INTO instruments(
                        instrument_id, product_type, currency, lot_size, min_order_fen,
                        cutoff, calendar_id, settlement_rule, settlement_lag_days,
                        fee_bps, nav_fen, effective_from, known_at, source_id, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        asset_id, "MUTUAL_FUND", ccy, lot_size, min_order_fen,
                        "15:00+08:00", "CN_SSE_2026", f"T+{settle_lag}", settle_lag,
                        fee_bps, up_fen, clk, clk, "template_seed", now_utc, SCHEMA_VERSION,
                    ),
                )
                pos_id = new_id("pos")
                conn.execute(
                    """
                    INSERT INTO positions(
                        position_id, household_id, account_id, run_id, branch_id,
                        asset_id, qty, locked_qty, unit_price_fen, market_value_fen,
                        locked_fen, cost_fen, actual_ticker, locked_until, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,'0',?,?,0,?,?,NULL,?,?)
                    """,
                    (
                        pos_id, hh_id, acct_id, run_id, branch_id,
                        asset_id, dec_str(qty_dec), up_fen, mv_fen,
                        cost_fen, ticker, now_utc, SCHEMA_VERSION,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO lots(
                        lot_id, household_id, account_id, run_id, branch_id,
                        asset_id, qty, locked_qty, cost_fen, acquired_at, actual_ticker,
                        locked_until, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,'0',?,?,?,NULL,?,?)
                    """,
                    (
                        new_id("lot"), hh_id, acct_id, run_id, branch_id,
                        asset_id, dec_str(qty_dec), cost_fen, clk, ticker, now_utc, SCHEMA_VERSION,
                    ),
                )
                init_positions.append(
                    {
                        "asset_id": asset_id,
                        "actual_ticker": ticker,
                        "qty": dec_str(qty_dec),
                        "unit_price_fen": up_fen,
                        "market_value_fen": mv_fen,
                        "cost_fen": cost_fen,
                        "fee_bps": fee_bps,
                    }
                )
                if mv_fen > 0:
                    journal_lines.append((ccy, "DEBIT", f"ASSET:FUND:{asset_id}", mv_fen, pos_id))
                    total_opening_fen += mv_fen

            if total_opening_fen > 0:
                journal_lines.append((ccy, "CREDIT", "EQUITY:OPENING_CAPITAL", total_opening_fen, acct_id))

            evt = self._append_event_tx(
                conn,
                acct,
                req_id,
                "system",
                "ACCOUNT_INITIALIZED",
                {
                    "currency": ccy,
                    "template_id": template_id,
                    "buckets": init_buckets,
                    "positions": init_positions,
                    "total_opening_fen": total_opening_fen,
                },
                occurred_at=clk,
            )
            if journal_lines:
                self._post_journal_tx(
                    conn,
                    acct,
                    evt["event_id"],
                    f"初始建户入账 ({template_id or 'CUSTOM'})",
                    journal_lines,
                    occurred_at=clk,
                )

            snap = self._compute_snapshot_tx(conn, acct_id)
            resp = {
                "household_id": hh_id,
                "account_id": acct_id,
                "run_id": run_id,
                "branch_id": branch_id,
                "template_id": template_id,
                "name": hh_name,
                "timezone": tz,
                "brokerage_connected": False,
                "snapshot": snap,
            }
            self._record_idempotency_tx(
                conn, sess["principal"], "households", "create_household", idem_key, payload_digest, acct_id, resp, now_utc
            )
            return resp

    # -------------------------------------------------------------------------
    # Snapshot & Available Cash / Multi-Bill Allocation Calculations
    # -------------------------------------------------------------------------

    def _compute_snapshot_tx(self, conn: sqlite3.Connection, account_id: str) -> Dict[str, Any]:
        acct = conn.execute("SELECT * FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
        if not acct:
            raise LedgerError("NOT_FOUND", "账户不存在", 404)

        buckets = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM cash_accounts WHERE account_id = ? ORDER BY bucket_id",
                (account_id,),
            ).fetchall()
        ]
        positions = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM positions WHERE account_id = ? ORDER BY asset_id",
                (account_id,),
            ).fetchall()
        ]
        receivables = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM receivables WHERE account_id = ? ORDER BY settlement_id",
                (account_id,),
            ).fetchall()
        ]
        bills = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM bills WHERE account_id = ? ORDER BY priority ASC, due_at ASC, bill_id ASC",
                (account_id,),
            ).fetchall()
        ]
        goals = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM goals WHERE account_id = ? ORDER BY priority ASC, goal_id ASC",
                (account_id,),
            ).fetchall()
        ]
        active_res = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM reservations WHERE account_id = ? AND released_at IS NULL ORDER BY allocation_id",
                (account_id,),
            ).fetchall()
        ]
        orders = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM orders WHERE account_id = ? ORDER BY created_at ASC, order_id ASC",
                (account_id,),
            ).fetchall()
        ]

        demand_cash_fen = sum(b["settled_fen"] for b in buckets if b["kind"] == "DEMAND_CASH")
        reserve_included_fen = sum(b["reserve_included_fen"] for b in buckets if b["kind"] == "DEMAND_CASH")
        reserve_separate_fen = sum(b["settled_fen"] for b in buckets if b["kind"] == "RESERVE_SEPARATE")
        term_deposit_locked_fen = sum(
            b["settled_fen"] for b in buckets if b["kind"] == "TERM_DEPOSIT" and b["status"] == "LOCKED"
        )
        # Only count ORDER_FREEZE reservations targeting demand cash buckets against demand cash (`U1.04`)!
        demand_bucket_ids = {b["bucket_id"] for b in buckets if b["kind"] == "DEMAND_CASH"}
        order_cash_freeze_fen = sum(
            r["amount_fen"]
            for r in active_res
            if r["purpose"] == "ORDER_FREEZE" and r["source_id"] in demand_bucket_ids
        )
        bill_reserved_fen = sum(
            r["amount_fen"]
            for r in active_res
            if r["purpose"] == "BILL_ALLOCATION" and r["source_id"] in demand_bucket_ids
        )
        available_cash_fen = max(0, demand_cash_fen - reserve_included_fen - order_cash_freeze_fen)
        unallocated_cash_fen = max(0, available_cash_fen - bill_reserved_fen)

        in_transit_receivable_fen = sum(
            r["net_fen"]
            for r in receivables
            if r["status"] in ("PENDING", "DELAYED") and (r.get("direction") or "RECEIVABLE") == "RECEIVABLE"
        )
        trade_payables_fen = sum(
            r["net_fen"]
            for r in receivables
            if r["status"] in ("PENDING", "DELAYED") and (r.get("direction") or "RECEIVABLE") == "PAYABLE"
        )
        fund_market_value_fen = sum(p["market_value_fen"] for p in positions)
        fund_locked_fen = sum(p["locked_fen"] for p in positions)
        bill_liabilities_fen = sum(
            b["outstanding_fen"]
            for b in bills
            if b["charge_state"] in ("DUE", "OVERDUE", "PARTLY_CURED")
        )
        recognized_liabilities_fen = bill_liabilities_fen + trade_payables_fen

        total_assets_fen = (
            demand_cash_fen
            + reserve_separate_fen
            + term_deposit_locked_fen
            + in_transit_receivable_fen
            + fund_market_value_fen
        )
        net_worth_fen = total_assets_fen - recognized_liabilities_fen

        # Enrich every bill with authoritative S05 / U1.05 coverage & gap projection!
        res_by_bill: Dict[str, List[Dict[str, Any]]] = {}
        for r in active_res:
            if r["purpose"] == "BILL_ALLOCATION" and r["bill_id"]:
                res_by_bill.setdefault(r["bill_id"], []).append(
                    {"source_id": r["source_id"], "reserved_fen": int(r["amount_fen"])}
                )
        pending_receivables = [
            r for r in receivables
            if r["status"] in ("PENDING", "DELAYED") and (r.get("direction") or "RECEIVABLE") == "RECEIVABLE"
        ]
        locked_tds = [b for b in buckets if b["kind"] == "TERM_DEPOSIT" and b["status"] == "LOCKED"]
        sync_status = acct["sync_status"] if "sync_status" in acct.keys() else "synced"

        bill_coverage_list: List[Dict[str, Any]] = []
        any_pending = sync_status != "synced"
        any_shortfall = False
        total_confirmed_gap_fen: Optional[int] = 0
        for b in bills:
            bid = b["bill_id"]
            out_fen = int(b["outstanding_fen"])
            funding_legs = res_by_bill.get(bid, [])
            confirmed_funding = sum(leg["reserved_fen"] for leg in funding_legs)
            expected_extra = sum(
                int(r["net_fen"])
                for r in pending_receivables
                if parse_rfc3339(r["expected_at"]) <= parse_rfc3339(b["due_at"])
            )
            reason_codes: List[str] = []
            if reserve_included_fen > 0:
                reason_codes.append("RESERVE_PROTECTED")
            has_ambiguous_td = False
            for td in locked_tds:
                rel = self._is_deposit_confirmed_before_bill(td, b)
                if rel == "AFTER":
                    reason_codes.append("DEPOSIT_AFTER_DUE")
                elif rel == "AMBIGUOUS_SAME_MONTH":
                    has_ambiguous_td = True
                    reason_codes.append("SAME_MONTH_ORDER_AMBIGUOUS")

            if sync_status != "synced" or has_ambiguous_td or not bool(b.get("due_date_known", 1)):
                gap_val: Optional[int] = None
                cov_status = "pending"
                any_pending = True
            elif out_fen == 0:
                gap_val = 0
                cov_status = "covered"
            else:
                gap_val = max(0, out_fen - confirmed_funding)
                cov_status = "covered" if gap_val == 0 else "shortfall"
                if gap_val > 0:
                    any_shortfall = True

            b["confirmed_funding_fen"] = confirmed_funding
            b["expected_extra_by_due_fen"] = expected_extra
            b["gap_fen"] = gap_val
            b["coverage_status"] = cov_status
            b["funding"] = funding_legs
            b["reason_codes"] = sorted(set(reason_codes))
            bill_coverage_list.append(
                {
                    "bill_id": bid,
                    "currency": acct["currency"],
                    "outstanding_fen": out_fen,
                    "confirmed_funding_fen": confirmed_funding,
                    "expected_extra_by_due_fen": expected_extra,
                    "gap_fen": gap_val,
                    "coverage_status": cov_status,
                    "due_at": b["due_at"],
                    "funding": funding_legs,
                    "snapshot_version": int(acct["account_version"]),
                    "reason_codes": b["reason_codes"],
                }
            )
            if total_confirmed_gap_fen is not None:
                if gap_val is None:
                    total_confirmed_gap_fen = None
                else:
                    total_confirmed_gap_fen += gap_val

        if sync_status != "synced":
            summary_coverage_status = "pending_sync"
            total_confirmed_gap_fen = None
        elif not bills:
            summary_coverage_status = "no_bill"
            total_confirmed_gap_fen = 0
        elif any_pending:
            summary_coverage_status = "pending"
            total_confirmed_gap_fen = None
        elif any_shortfall:
            summary_coverage_status = "shortfall"
        else:
            summary_coverage_status = "covered"

        # Journal balance verification
        bal_rows = conn.execute(
            """
            SELECT currency, side, SUM(amount_fen) AS total_fen
            FROM entries WHERE account_id = ?
            GROUP BY currency, side
            """,
            (account_id,),
        ).fetchall()
        j_totals: Dict[str, Dict[str, int]] = {}
        for r in bal_rows:
            j_totals.setdefault(r["currency"], {"DEBIT": 0, "CREDIT": 0})
            j_totals[r["currency"]][r["side"]] = int(r["total_fen"])
        journal_balanced = all(v["DEBIT"] == v["CREDIT"] for v in j_totals.values())

        snap_core = {
            "account_id": acct["account_id"],
            "household_id": acct["household_id"],
            "run_id": acct["run_id"],
            "branch_id": acct["branch_id"],
            "currency": acct["currency"],
            "as_of": acct["clock_at"],
            "account_version": acct["account_version"],
            "fact_version": acct["fact_version"],
            "constraint_version": acct["constraint_version"],
            "market_snapshot_id": acct["market_snapshot_id"],
            "last_seq": acct["last_seq"],
            "brokerage_connected": bool(acct["brokerage_connected"]),
            "demand_cash_fen": demand_cash_fen,
            "reserve_included_fen": reserve_included_fen,
            "reserve_separate_fen": reserve_separate_fen,
            "total_reserve_fen": reserve_included_fen + reserve_separate_fen,
            "available_cash_fen": available_cash_fen,
            "unallocated_cash_fen": unallocated_cash_fen,
            "order_cash_freeze_fen": order_cash_freeze_fen,
            "bill_reserved_fen": bill_reserved_fen,
            "term_deposit_locked_fen": term_deposit_locked_fen,
            "in_transit_receivable_fen": in_transit_receivable_fen,
            "trade_payables_fen": trade_payables_fen,
            "fund_market_value_fen": fund_market_value_fen,
            "fund_locked_fen": fund_locked_fen,
            "recognized_liabilities_fen": recognized_liabilities_fen,
            "total_assets_fen": total_assets_fen,
            "net_worth_fen": net_worth_fen,
            "sync_status": sync_status,
            "summary_coverage_status": summary_coverage_status,
            "total_confirmed_gap_fen": total_confirmed_gap_fen,
            "bill_coverage": bill_coverage_list,
            "journal_balanced": journal_balanced,
            "buckets": buckets,
            "positions": positions,
            "receivables": receivables,
            "bills": bills,
            "goals": goals,
            "reservations": active_res,
            "orders": orders,
        }
        snap_core["snapshot_digest"] = sha256_hex(
            {
                "account_version": snap_core["account_version"],
                "last_seq": snap_core["last_seq"],
                "demand_cash_fen": demand_cash_fen,
                "reserve_included_fen": reserve_included_fen,
                "reserve_separate_fen": reserve_separate_fen,
                "term_deposit_locked_fen": term_deposit_locked_fen,
                "in_transit_receivable_fen": in_transit_receivable_fen,
                "fund_market_value_fen": fund_market_value_fen,
                "recognized_liabilities_fen": recognized_liabilities_fen,
                "net_worth_fen": net_worth_fen,
                "bills_summary": [
                    (
                        b["bill_id"],
                        b["amount_fen"],
                        b["charge_state"],
                        b["paid_on_time_fen"],
                        b["late_paid_fen"],
                        b["outstanding_fen"],
                        b["original_due_shortfall_fen"],
                    )
                    for b in bills
                ],
                "positions_summary": [
                    (p["asset_id"], p["qty"], p["market_value_fen"]) for p in positions
                ],
                "receivables_summary": [
                    (r["settlement_id"], r["net_fen"], r["status"]) for r in receivables
                ],
            }
        )
        return snap_core

    def get_snapshot(
        self,
        token: str,
        account_id: str,
        branch_id: Optional[str] = None,
        forged_owner_id: Optional[str] = None,
        requested_role: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token, check_clock_iso=as_of)
            self._authorize_account_tx(conn, sess, account_id, branch_id, forged_owner_id, requested_role)
            return self._compute_snapshot_tx(conn, account_id)

    def set_sync_status(self, token: str, account_id: str, sync_status: str) -> Dict[str, Any]:
        """Set account sync status ('synced' | 'pending_sync') for U1.05 state distinction."""
        if sync_status not in ("synced", "pending_sync"):
            raise LedgerError("INVALID_SYNC_STATUS", f"非法同步状态: {sync_status}", 422)
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            self._authorize_account_tx(conn, sess, account_id)
            conn.execute("UPDATE accounts SET sync_status = ? WHERE account_id = ?", (sync_status, account_id))
            return {"account_id": account_id, "sync_status": sync_status}

    # -------------------------------------------------------------------------
    # Goals, Facts, Reserve Config & Multi-Bill Cash Reservations (`T013`, `T014`, `T015`, `T020`, `T025`)
    # -------------------------------------------------------------------------

    def add_goal(
        self,
        token: str,
        account_id: str,
        name: str,
        amount_fen: int,
        priority: int = 1,
        hard: bool = True,
        target_at: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            goal_id = new_id("goal")
            now_utc = to_utc_iso(acct["clock_at"])
            conn.execute(
                """
                INSERT INTO goals(
                    goal_id, household_id, account_id, run_id, branch_id,
                    name, priority, hard, target_at, amount_fen, status, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,'ACTIVE',?,?)
                """,
                (
                    goal_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                    name, priority, 1 if hard else 0, target_at, int(amount_fen), now_utc, SCHEMA_VERSION,
                ),
            )
            self._append_event_tx(
                conn, acct, req_id, "customer", "GOAL_RECORDED",
                {"goal_id": goal_id, "name": name, "amount_fen": int(amount_fen), "priority": priority},
                bump_fact_version=True,
            )
            self._supersede_unexecuted_proposals_tx(conn, account_id, "目标已变更，旧提案失效")
            return {"goal_id": goal_id, "name": name, "amount_fen": int(amount_fen), "priority": priority}

    def record_fact(
        self,
        token: str,
        account_id: str,
        key: str,
        value: Any,
        source: str = "customer",
        confirmed: bool = True,
        supersedes: Optional[str] = None,
        effective_at: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            fact_id = new_id("fact")
            eff = to_shanghai_iso(effective_at or acct["clock_at"])
            known = to_shanghai_iso(acct["clock_at"])
            conf = known if confirmed else None
            now_utc = to_utc_iso(acct["clock_at"])

            # Find existing active fact for same key if supersedes not explicitly passed
            prev = None
            if supersedes:
                prev = conn.execute(
                    "SELECT fact_id, value_json FROM facts WHERE fact_id = ? AND account_id = ?",
                    (supersedes, account_id),
                ).fetchone()
            else:
                prev = conn.execute(
                    "SELECT fact_id, value_json FROM facts WHERE account_id = ? AND key = ? AND status = 'CONFIRMED' ORDER BY created_at DESC LIMIT 1",
                    (account_id, key),
                ).fetchone()

            status = "CONFIRMED" if confirmed else "PENDING_REVIEW"
            if prev and confirmed:
                conn.execute("UPDATE facts SET status = 'SUPERSEDED' WHERE fact_id = ?", (prev["fact_id"],))

            conn.execute(
                """
                INSERT INTO facts(
                    fact_id, household_id, account_id, run_id, branch_id,
                    key, value_json, source, effective_at, known_at, confirmed_at,
                    supersedes, status, visibility, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'client',?,?)
                """,
                (
                    fact_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                    key, canonical_json(value), source, eff, known, conf,
                    prev["fact_id"] if prev else supersedes, status, now_utc, SCHEMA_VERSION,
                ),
            )

            # Special handling for reserve_mode update (`T013`)
            if key == "emergency_reserve" and isinstance(value, dict) and confirmed:
                amt = int(value["amount_fen"])
                included = bool(value.get("included_in_cash", True))
                demand = conn.execute(
                    "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
                    (account_id,),
                ).fetchone()
                sep = conn.execute(
                    "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'RESERVE_SEPARATE' LIMIT 1",
                    (account_id,),
                ).fetchone()
                if included:
                    conn.execute(
                        "UPDATE cash_accounts SET reserve_included_fen = ? WHERE bucket_id = ?",
                        (amt, demand["bucket_id"]),
                    )
                    if sep:
                        conn.execute("UPDATE cash_accounts SET settled_fen = 0, status = 'CLOSED' WHERE bucket_id = ?", (sep["bucket_id"],))
                else:
                    conn.execute(
                        "UPDATE cash_accounts SET reserve_included_fen = 0 WHERE bucket_id = ?",
                        (demand["bucket_id"],),
                    )
                    if sep:
                        conn.execute(
                            "UPDATE cash_accounts SET settled_fen = ?, status = 'ACTIVE' WHERE bucket_id = ?",
                            (amt, sep["bucket_id"]),
                        )
                    else:
                        res_bid = f"{account_id}_reserve"
                        conn.execute(
                            """
                            INSERT INTO cash_accounts(
                                bucket_id, household_id, account_id, run_id, branch_id, kind, currency,
                                settled_fen, reserve_included_fen, maturity_at, maturity_month, maturity_date_known,
                                early_withdrawal_allowed, early_withdrawal_terms_known, early_withdrawal_penalty_bps,
                                status, created_at, schema_version
                            ) VALUES (?,?,?,?,?,'RESERVE_SEPARATE',?,?,0,NULL,NULL,1,0,0,0,'ACTIVE',?,?)
                            """,
                            (res_bid, acct["household_id"], account_id, acct["run_id"], acct["branch_id"], acct["currency"], amt, now_utc, SCHEMA_VERSION),
                        )

            superseded_ids = self._supersede_unexecuted_proposals_tx(conn, account_id, f"事实 {key} 更新，旧提案失效")
            if prev:
                evt = self._append_event_tx(
                    conn, acct, req_id, "customer", "FACT_REPLACED",
                    {
                        "fact_id": fact_id,
                        "supersedes": prev["fact_id"],
                        "field": key,
                        "value": str(value) if not isinstance(value, str) else value,
                    },
                    bump_fact_version=True,
                )
            else:
                evt = self._append_event_tx(
                    conn, acct, req_id, "customer", "FACT_RECORDED",
                    {"fact_id": fact_id, "key": key, "value": value, "status": status},
                    bump_fact_version=True,
                )
            fresh = conn.execute("SELECT fact_version FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
            return {
                "fact_id": fact_id,
                "key": key,
                "status": status,
                "fact_version": fresh["fact_version"],
                "superseded_proposal_ids": superseded_ids,
                "event": evt,
            }

    def update_constraints(
        self,
        token: str,
        account_id: str,
        risk_tolerance: Optional[str] = None,
        max_drawdown_pct: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            superseded_ids = self._supersede_unexecuted_proposals_tx(conn, account_id, "风险约束已更新")
            self._append_event_tx(
                conn, acct, req_id, "customer", "CONSTRAINTS_UPDATED",
                {"risk_tolerance": risk_tolerance, "max_drawdown_pct": max_drawdown_pct},
                bump_constraint_version=True,
            )
            fresh = conn.execute("SELECT constraint_version FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
            return {
                "constraint_version": fresh["constraint_version"],
                "superseded_proposal_ids": superseded_ids,
            }

    def update_market_quote(
        self,
        token: str,
        account_id: str,
        asset_id: str,
        new_unit_price_fen: Optional[int] = None,
        return_pct: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update simulated market quote / NAV with fair-value double-entry remeasurement (`T025`, `money`)."""
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            pos = conn.execute(
                "SELECT * FROM positions WHERE account_id = ? AND asset_id = ?",
                (account_id, asset_id),
            ).fetchone()
            if not pos:
                raise LedgerError("POSITION_NOT_FOUND", f"未找到持仓: {asset_id}", 404)

            old_mv = int(pos["market_value_fen"])
            qty = Decimal(pos["qty"])
            if return_pct is not None:
                # Exact integer half-up return matching NEON grid: (mv * (100 + move) + 50) // 100
                new_mv = (old_mv * (100 + int(return_pct)) + 50) // 100
                new_up = max(1, int((Decimal(new_mv) / qty).quantize(Decimal("1"), rounding=ROUND_HALF_UP))) if qty > 0 else int(pos["unit_price_fen"])
            elif new_unit_price_fen is not None:
                new_up = int(new_unit_price_fen)
                new_mv = int((qty * Decimal(new_up)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            else:
                raise LedgerError("INVALID_QUOTE", "必须提供 new_unit_price_fen 或 return_pct", 422)

            delta = new_mv - old_mv
            new_msid = new_id("mkt")
            conn.execute(
                "UPDATE positions SET unit_price_fen = ?, market_value_fen = ? WHERE position_id = ?",
                (new_up, new_mv, pos["position_id"]),
            )
            conn.execute(
                "UPDATE instruments SET nav_fen = ? WHERE instrument_id = ?",
                (new_up, asset_id),
            )
            evt = self._append_event_tx(
                conn, acct, req_id, "simulator", "MARKET_REVALUED",
                {
                    "asset_id": asset_id,
                    "old_market_value_fen": old_mv,
                    "new_market_value_fen": new_mv,
                    "new_unit_price_fen": new_up,
                    "delta_fen": delta,
                    "market_snapshot_id": new_msid,
                },
                new_market_snapshot_id=new_msid,
            )
            if delta > 0:
                self._post_journal_tx(
                    conn, acct, evt["event_id"], f"公允价值重估增值 {asset_id}",
                    [
                        (acct["currency"], "DEBIT", f"ASSET:FUND:{asset_id}", delta, pos["position_id"]),
                        (acct["currency"], "CREDIT", "EQUITY:REVALUATION_PNL", delta, pos["position_id"]),
                    ],
                )
            elif delta < 0:
                self._post_journal_tx(
                    conn, acct, evt["event_id"], f"公允价值重估减值 {asset_id}",
                    [
                        (acct["currency"], "DEBIT", "EQUITY:REVALUATION_PNL", -delta, pos["position_id"]),
                        (acct["currency"], "CREDIT", f"ASSET:FUND:{asset_id}", -delta, pos["position_id"]),
                    ],
                )
            return {
                "asset_id": asset_id,
                "old_market_value_fen": old_mv,
                "new_market_value_fen": new_mv,
                "delta_fen": delta,
                "market_snapshot_id": new_msid,
            }

    def adjust_cash_balance(
        self,
        token: str,
        account_id: str,
        delta_fen: int,
        description: str = "资金流入/流出调整",
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deposit or withdraw settled demand cash (bumps account_version -> invalidates stale proposals `T025`)."""
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            demand = conn.execute(
                "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
                (account_id,),
            ).fetchone()
            new_bal = int(demand["settled_fen"]) + int(delta_fen)
            if new_bal < 0:
                raise LedgerError("INSUFFICIENT_CASH", "活期余额不足", 409)
            conn.execute(
                "UPDATE cash_accounts SET settled_fen = ? WHERE bucket_id = ?",
                (new_bal, demand["bucket_id"]),
            )
            evt = self._append_event_tx(
                conn, acct, req_id, "customer", "CASH_ADJUSTED",
                {"bucket_id": demand["bucket_id"], "delta_fen": int(delta_fen), "new_settled_fen": new_bal},
                bump_account_version=True,
            )
            if delta_fen > 0:
                self._post_journal_tx(
                    conn, acct, evt["event_id"], description,
                    [
                        (acct["currency"], "DEBIT", f"ASSET:CASH:{demand['bucket_id']}", delta_fen, demand["bucket_id"]),
                        (acct["currency"], "CREDIT", "EQUITY:OPENING_CAPITAL", delta_fen, demand["bucket_id"]),
                    ],
                )
            elif delta_fen < 0:
                self._post_journal_tx(
                    conn, acct, evt["event_id"], description,
                    [
                        (acct["currency"], "DEBIT", "EQUITY:OPENING_CAPITAL", -delta_fen, demand["bucket_id"]),
                        (acct["currency"], "CREDIT", f"ASSET:CASH:{demand['bucket_id']}", -delta_fen, demand["bucket_id"]),
                    ],
                )
            fresh = conn.execute("SELECT account_version FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
            return {"bucket_id": demand["bucket_id"], "settled_fen": new_bal, "account_version": fresh["account_version"]}

    def add_bill(
        self,
        token: str,
        account_id: str,
        purpose: str,
        amount_fen: int,
        due_month: Optional[int] = None,
        due_at: Optional[str] = None,
        due_date_known: bool = True,
        priority: int = 1,
        hard: bool = True,
        goal_id: Optional[str] = None,
        request_id: Optional[str] = None,
        idem_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or new_id("req")
        amt = int(amount_fen)
        if amt < 0:
            raise LedgerError("INVALID_AMOUNT", "账单金额不能为负", 422)

        payload_digest = sha256_hex(
            {
                "account_id": account_id,
                "purpose": purpose,
                "amount_fen": amt,
                "due_month": due_month,
                "due_at": due_at,
                "due_date_known": due_date_known,
                "priority": priority,
                "hard": hard,
            }
        )
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            cached = self._check_idempotency_tx(
                conn, sess["principal"], account_id, "add_bill", idem_key, payload_digest
            )
            if cached is not None:
                return cached

            resolved_due_at = (
                to_shanghai_iso(due_at)
                if due_at
                else add_months_iso(acct["base_clock_at"], int(due_month or 1))
            )
            bill_id = new_id("bill")
            now_utc = to_utc_iso(acct["clock_at"])
            conn.execute(
                """
                INSERT INTO bills(
                    bill_id, household_id, account_id, run_id, branch_id, goal_id,
                    purpose, priority, hard, due_at, due_month, due_date_known,
                    amount_fen, charge_state, original_due_shortfall_fen,
                    paid_on_time_fen, late_paid_fen, outstanding_fen, version, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'PLANNED',0,0,0,?,1,?,?)
                """,
                (
                    bill_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"], goal_id,
                    purpose, priority, 1 if hard else 0, resolved_due_at, due_month, 1 if due_date_known else 0,
                    amt, amt, now_utc, SCHEMA_VERSION,
                ),
            )
            # Record fact & allocate reservations across all planned bills
            self._append_event_tx(
                conn, acct, req_id, "customer", "BILL_CREATED",
                {
                    "bill_id": bill_id,
                    "purpose": purpose,
                    "amount_fen": amt,
                    "due_at": resolved_due_at,
                    "due_month": due_month,
                    "due_date_known": due_date_known,
                    "priority": priority,
                    "hard": hard,
                },
                bump_fact_version=True,
            )
            self._supersede_unexecuted_proposals_tx(conn, account_id, "新增账单，旧提案失效")
            alloc_summary = self._recompute_bill_reservations_tx(conn, acct)
            resp = {
                "bill_id": bill_id,
                "purpose": purpose,
                "amount_fen": amt,
                "due_at": resolved_due_at,
                "due_month": due_month,
                "priority": priority,
                "hard": hard,
                "charge_state": "PLANNED",
                "allocation_summary": alloc_summary,
            }
            self._record_idempotency_tx(
                conn, sess["principal"], account_id, "add_bill", idem_key, payload_digest, bill_id, resp, now_utc
            )
            return resp

    def update_bill(
        self,
        token: str,
        account_id: str,
        bill_id: str,
        due_month: Optional[int] = None,
        due_at: Optional[str] = None,
        amount_fen: Optional[int] = None,
        due_date_known: Optional[bool] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update bill schedule/amount (`T020`, `T021`). Immediately supersedes unexecuted proposals!"""
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            bill = conn.execute(
                "SELECT * FROM bills WHERE bill_id = ? AND account_id = ?",
                (bill_id, account_id),
            ).fetchone()
            if not bill:
                raise LedgerError("BILL_NOT_FOUND", "账单不存在", 404)

            new_due_month = bill["due_month"] if due_month is None else int(due_month)
            new_due_at = (
                to_shanghai_iso(due_at)
                if due_at
                else (
                    add_months_iso(acct["base_clock_at"], new_due_month)
                    if due_month is not None
                    else bill["due_at"]
                )
            )
            new_known = bill["due_date_known"] if due_date_known is None else (1 if due_date_known else 0)
            already_paid = int(bill["paid_on_time_fen"]) + int(bill["late_paid_fen"])
            new_amt = int(bill["amount_fen"]) if amount_fen is None else int(amount_fen)
            if new_amt < already_paid:
                raise LedgerError("INVALID_BILL_UPDATE", "修改后金额不能小于已支付金额", 422)
            new_out = new_amt - already_paid
            new_ver = int(bill["version"]) + 1

            conn.execute(
                """
                UPDATE bills
                SET due_month = ?, due_at = ?, due_date_known = ?,
                    amount_fen = ?, outstanding_fen = ?, version = ?
                WHERE bill_id = ?
                """,
                (new_due_month, new_due_at, new_known, new_amt, new_out, new_ver, bill_id),
            )
            superseded_ids = self._supersede_unexecuted_proposals_tx(
                conn, account_id, f"账单 {bill_id} 期限或金额已变更，旧提案失效"
            )
            # Emit strict event.v1 FACT_REPLACED + internal BILL_UPDATED for full replay!
            fact_evt = self._append_event_tx(
                conn, acct, req_id, "customer", "FACT_REPLACED",
                {
                    "fact_id": new_id("fact"),
                    "supersedes": f"{bill_id}:v{bill['version']}",
                    "field": "bill_due_schedule",
                    "value": f"month={new_due_month},due_at={new_due_at},amount_fen={new_amt}",
                },
                bump_fact_version=True,
            )
            self._append_event_tx(
                conn, acct, req_id, "customer", "BILL_UPDATED",
                {
                    "bill_id": bill_id,
                    "due_month": new_due_month,
                    "due_at": new_due_at,
                    "due_date_known": bool(new_known),
                    "amount_fen": new_amt,
                    "outstanding_fen": new_out,
                    "version": new_ver,
                },
            )
            alloc_summary = self._recompute_bill_reservations_tx(conn, acct)
            return {
                "bill_id": bill_id,
                "due_month": new_due_month,
                "due_at": new_due_at,
                "amount_fen": new_amt,
                "outstanding_fen": new_out,
                "version": new_ver,
                "superseded_proposal_ids": superseded_ids,
                "fact_event": fact_evt,
                "allocation_summary": alloc_summary,
            }

    def _recompute_bill_reservations_tx(
        self, conn: sqlite3.Connection, acct: sqlite3.Row
    ) -> Dict[str, Any]:
        """
        Enforce `T015` & `U1.06`: allocate available cash & confirmed maturing deposits across
        planned/due bills using incremental Edmonds-Karp max-flow in strict priority order.
        Guarantees:
          1. sum(active reservations for source) <= available_fen (zero double allocation)
          2. Strict priority ordering when shortfalls are unavoidable (`T015`)
          3. Optimal eligibility-aware re-routing so specialized late-maturing deposits cover
             eligible late bills instead of wasting early demand cash (`U1.06`)!
        """
        from collections import deque

        account_id = acct["account_id"]
        now_utc = to_utc_iso(acct["clock_at"])
        conn.execute(
            "UPDATE reservations SET released_at = ? WHERE account_id = ? AND purpose = 'BILL_ALLOCATION' AND released_at IS NULL",
            (now_utc, account_id),
        )
        demand = conn.execute(
            "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
            (account_id,),
        ).fetchone()
        demand_order_freeze = 0
        if demand:
            row_f = conn.execute(
                "SELECT COALESCE(SUM(amount_fen), 0) AS s FROM reservations WHERE account_id = ? AND source_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL",
                (account_id, demand["bucket_id"]),
            ).fetchone()
            demand_order_freeze = int(row_f["s"])
        demand_avail = max(
            0,
            int(demand["settled_fen"]) - int(demand["reserve_included_fen"]) - demand_order_freeze,
        ) if demand else 0

        tds = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'TERM_DEPOSIT' AND status = 'LOCKED' ORDER BY maturity_at ASC, bucket_id ASC",
                (account_id,),
            ).fetchall()
        ]
        bills = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM bills
                WHERE account_id = ? AND charge_state IN ('PLANNED','DUE','OVERDUE','PARTLY_CURED') AND outstanding_fen > 0
                ORDER BY priority ASC, due_at ASC, bill_id ASC
                """,
                (account_id,),
            ).fetchall()
        ]

        # Build flow network: SRC -> source_node -> bill_node -> SNK
        # Order sources so specialized term deposits are explored BEFORE general demand cash!
        src_nodes: List[Tuple[str, str, int, Optional[Dict[str, Any]]]] = []
        for td in tds:
            if int(td["settled_fen"]) > 0:
                src_nodes.append((td["bucket_id"], "TERM_DEPOSIT", int(td["settled_fen"]), td))
        if demand and demand_avail > 0:
            src_nodes.append((demand["bucket_id"], "DEMAND_CASH", demand_avail, None))

        cap: Dict[str, Dict[str, int]] = {"SRC": {}, "SNK": {}}

        def _add_edge(u: str, v: str, c: int) -> None:
            cap.setdefault(u, {})
            cap.setdefault(v, {})
            cap[u][v] = cap[u].get(v, 0) + c
            cap[v].setdefault(u, 0)

        for sid, _kind, amt, _td in src_nodes:
            _add_edge("SRC", f"S:{sid}", amt)

        # Incrementally add each bill in priority order & push max flow to SNK!
        for b in bills:
            bid = b["bill_id"]
            bnode = f"B:{bid}"
            need = int(b["outstanding_fen"])
            _add_edge(bnode, "SNK", need)
            for sid, skind, amt, td_obj in src_nodes:
                if skind == "DEMAND_CASH":
                    _add_edge(f"S:{sid}", bnode, min(need, amt))
                elif td_obj is not None and self._is_deposit_confirmed_before_bill(td_obj, b) == "BEFORE":
                    _add_edge(f"S:{sid}", bnode, min(need, amt))

            # Augment flow via BFS (Edmonds-Karp) until no augmenting path to SNK exists
            while True:
                parent: Dict[str, Optional[str]] = {"SRC": None}
                q: deque[str] = deque(["SRC"])
                while q and "SNK" not in parent:
                    u = q.popleft()
                    for v, rem_c in cap.get(u, {}).items():
                        if rem_c > 0 and v not in parent:
                            parent[v] = u
                            q.append(v)
                if "SNK" not in parent:
                    break
                push = 10**18
                v = "SNK"
                while parent[v] is not None:
                    u = parent[v]
                    assert u is not None
                    push = min(push, cap[u][v])
                    v = u
                v = "SNK"
                while parent[v] is not None:
                    u = parent[v]
                    assert u is not None
                    cap[u][v] -= push
                    cap[v][u] += push
                    v = u

        # Read final allocated flows from reverse edges B:bid -> S:sid and persist reservations!
        demand_allocated = 0
        per_bill: List[Dict[str, Any]] = []
        conflict_detected = False

        for b in bills:
            bid = b["bill_id"]
            bnode = f"B:{bid}"
            need = int(b["outstanding_fen"])
            alloc_demand = 0
            alloc_td = 0
            for sid, skind, _amt, _td in src_nodes:
                flow = cap.get(bnode, {}).get(f"S:{sid}", 0)
                if flow > 0:
                    if skind == "DEMAND_CASH":
                        alloc_demand += flow
                        demand_allocated += flow
                    else:
                        alloc_td += flow
                    conn.execute(
                        """
                        INSERT INTO reservations(
                            allocation_id, household_id, account_id, run_id, branch_id,
                            source_id, purpose, goal_id, bill_id, order_id, amount_fen,
                            released_at, expires_at, created_at, schema_version
                        ) VALUES (?,?,?,?,?,?,'BILL_ALLOCATION',?,?,NULL,?,NULL,?,?,?)
                        """,
                        (
                            new_id("res"), acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                            sid, b["goal_id"], bid, flow, b["due_at"], now_utc, SCHEMA_VERSION,
                        ),
                    )
            gap = need - alloc_demand - alloc_td
            if gap > 0 and len(bills) > 1:
                conflict_detected = True
            per_bill.append(
                {
                    "bill_id": bid,
                    "purpose": b["purpose"],
                    "priority": b["priority"],
                    "due_at": b["due_at"],
                    "amount_fen": int(b["amount_fen"]),
                    "outstanding_fen": need,
                    "allocated_demand_fen": alloc_demand,
                    "allocated_deposit_fen": alloc_td,
                    "total_allocated_fen": alloc_demand + alloc_td,
                    "remaining_gap_fen": gap,
                }
            )

        return {
            "demand_available_fen": demand_avail,
            "demand_allocated_fen": demand_allocated,
            "demand_unallocated_fen": max(0, demand_avail - demand_allocated),
            "conflict_detected": conflict_detected,
            "bills": per_bill,
        }

    def reserve_cash_explicit(
        self,
        token: str,
        account_id: str,
        source_id: str,
        amount_fen: int,
        purpose: str = "BILL_ALLOCATION",
        bill_id: Optional[str] = None,
        idem_key: Optional[str] = None,
        allow_partial: bool = False,
    ) -> Dict[str, Any]:
        """Direct reservation guard verifying `sum(active reservations for source) <= available_fen` (`T015`, `U1.08`)."""
        amt = int(amount_fen)
        if amt <= 0:
            raise LedgerError("INVALID_AMOUNT", "预留金额必须大于0", 422)
        payload_digest = sha256_hex(
            {
                "account_id": account_id,
                "source_id": source_id,
                "amount_fen": amt,
                "purpose": purpose,
                "bill_id": bill_id,
                "allow_partial": allow_partial,
            }
        )
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            cached = self._check_idempotency_tx(
                conn, sess["principal"], account_id, "reserve_cash_explicit", idem_key, payload_digest
            )
            if cached is not None:
                return cached
            bucket = conn.execute(
                "SELECT * FROM cash_accounts WHERE account_id = ? AND bucket_id = ?",
                (account_id, source_id),
            ).fetchone()
            if not bucket:
                raise LedgerError("SOURCE_NOT_FOUND", "资金来源账户不存在", 404)
            avail = int(bucket["settled_fen"]) - int(bucket["reserve_included_fen"])
            cur = conn.execute(
                "SELECT COALESCE(SUM(amount_fen), 0) AS s FROM reservations WHERE account_id = ? AND source_id = ? AND released_at IS NULL",
                (account_id, source_id),
            ).fetchone()
            used = int(cur["s"])
            free = max(0, avail - used)
            actual_amt = amt
            partial = False
            if used + amt > avail:
                if allow_partial and free > 0:
                    actual_amt = free
                    partial = True
                else:
                    raise LedgerError(
                        "RESERVATION_EXCEEDS_AVAILABLE",
                        f"资金占用超限: 已占用 {used} + 本次 {amt} > 可用 {avail}",
                        409,
                        details={"source_id": source_id, "available_fen": avail, "already_reserved_fen": used, "requested_fen": amt},
                    )
            alloc_id = new_id("res")
            now_utc = to_utc_iso(acct["clock_at"])
            conn.execute(
                """
                INSERT INTO reservations(
                    allocation_id, household_id, account_id, run_id, branch_id,
                    source_id, purpose, goal_id, bill_id, order_id, amount_fen,
                    released_at, expires_at, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,NULL,?,NULL,?,NULL,NULL,?,?)
                """,
                (alloc_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"], source_id, purpose, bill_id, actual_amt, now_utc, SCHEMA_VERSION),
            )
            resp = {
                "allocation_id": alloc_id,
                "source_id": source_id,
                "requested_fen": amt,
                "amount_fen": actual_amt,
                "partial": partial,
                "remaining_source_fen": avail - used - actual_amt,
            }
            self._record_idempotency_tx(
                conn, sess["principal"], account_id, "reserve_cash_explicit", idem_key, payload_digest, alloc_id, resp, now_utc
            )
            return resp

    def _is_deposit_confirmed_before_bill(self, td: Dict[str, Any], bill: Dict[str, Any]) -> str:
        """
        Determine deposit maturity vs bill due ordering (`T014`):
          - 'BEFORE': confirmed available before bill due
          - 'AFTER': matures strictly after bill due
          - 'AMBIGUOUS_SAME_MONTH': same relative month & exact date order not confirmed
        """
        td_m = td.get("maturity_month")
        b_m = bill.get("due_month")
        td_known = bool(td.get("maturity_date_known", 1))
        b_known = bool(bill.get("due_date_known", 1))

        if td_m is not None and b_m is not None:
            if int(td_m) < int(b_m):
                return "BEFORE"
            if int(td_m) > int(b_m):
                return "AFTER"
            # Same month!
            if not (td_known and b_known):
                return "AMBIGUOUS_SAME_MONTH"

        if td.get("maturity_at") and bill.get("due_at"):
            td_dt = parse_rfc3339(td["maturity_at"])
            b_dt = parse_rfc3339(bill["due_at"])
            if td_dt <= b_dt:
                return "BEFORE"
            return "AFTER"
        return "AFTER"

    def _supersede_unexecuted_proposals_tx(
        self, conn: sqlite3.Connection, account_id: str, reason: str
    ) -> List[str]:
        rows = conn.execute(
            """
            SELECT proposal_id FROM proposals
            WHERE account_id = ? AND status IN ('DRAFT','NEEDS_FACTS','REVIEW_PENDING','REVIEWED','INFEASIBLE')
            """,
            (account_id,),
        ).fetchall()
        ids = [r["proposal_id"] for r in rows]
        if ids:
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"UPDATE proposals SET status = 'SUPERSEDED', superseded_reason = ? WHERE proposal_id IN ({placeholders})",
                (reason, *ids),
            )
        return ids

    # -------------------------------------------------------------------------
    # Cash Calendar (`GET /accounts/{id}/calendar`, `U1.07`, `U1.09`)
    # -------------------------------------------------------------------------

    def get_cash_calendar(
        self,
        token: str,
        account_id: str,
        horizon_months: int = 6,
        window_days: Optional[int] = None,
        from_at: Optional[str] = None,
        to_at: Optional[str] = None,
        tz_name: str = "Asia/Shanghai",
        holidays: Optional[Sequence[str]] = None,
        same_day_time_order_known: bool = True,
    ) -> Dict[str, Any]:
        """
        Build cash calendar with ZERO in-transit double-counting (`U1.07`) and full edge handling (`U1.09`):
          - Starting confirmed AND starting projected BOTH equal today's settled available cash
            (in-transit proceeds are added ONCE on their expected_at date, NEVER pre-added + re-added!)
          - Prior overdue unpaid bills (`due_at < window_start`) explicitly included in `prior_overdue_fen`
          - Out-of-window events (`dt > window_end`) excluded from window balances
          - Holidays roll inflow/settlement dates forward to next business day
          - Same-day ambiguous ordering (`same_day_time_order_known=False`) emits dual branches
            (`pay_first_branch` vs `receive_first_branch`)
        """
        try:
            from zoneinfo import ZoneInfo

            tz_obj = ZoneInfo(tz_name)
        except Exception:
            tz_obj = SHANGHAI_TZ

        holiday_set = set(holidays or [])

        def _roll_holiday(dt: datetime, is_inflow: bool) -> datetime:
            if not is_inflow or not holiday_set:
                return dt
            cur = dt.astimezone(tz_obj)
            while cur.strftime("%Y-%m-%d") in holiday_set or cur.weekday() >= 5:
                cur = cur + timedelta(days=1)
            return cur

        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            snap = self._compute_snapshot_tx(conn, account_id)

            as_of_dt = parse_rfc3339(acct["clock_at"]).astimezone(tz_obj)
            win_start = parse_rfc3339(from_at).astimezone(tz_obj) if from_at else as_of_dt
            if to_at:
                win_end = parse_rfc3339(to_at).astimezone(tz_obj)
            elif window_days is not None:
                win_end = win_start + timedelta(days=int(window_days))
            else:
                win_end = parse_rfc3339(add_months_iso(win_start.isoformat(), horizon_months)).astimezone(tz_obj)

            # Separate prior overdue bills (< win_start) from in-window & out-of-window events!
            prior_overdue_fen = 0
            out_of_window_count = 0
            raw_events: List[Tuple[datetime, str, int, bool]] = []

            for b in snap["buckets"]:
                if b["kind"] == "TERM_DEPOSIT" and b["status"] == "LOCKED" and b["maturity_at"]:
                    dt = _roll_holiday(parse_rfc3339(b["maturity_at"]).astimezone(tz_obj), True)
                    if dt > win_end:
                        out_of_window_count += 1
                    else:
                        raw_events.append((dt, f"DEPOSIT_MATURITY:{b['bucket_id']}", int(b["settled_fen"]), True))

            for r in snap["receivables"]:
                if r["status"] in ("PENDING", "DELAYED") and (r.get("direction") or "RECEIVABLE") == "RECEIVABLE":
                    dt = _roll_holiday(parse_rfc3339(r["expected_at"]).astimezone(tz_obj), True)
                    if dt > win_end:
                        out_of_window_count += 1
                    else:
                        raw_events.append((dt, f"EXPECTED_SETTLEMENT:{r['settlement_id']}", int(r["net_fen"]), False))

            for bl in snap["bills"]:
                if int(bl["outstanding_fen"]) <= 0:
                    continue
                dt = parse_rfc3339(bl["due_at"]).astimezone(tz_obj)
                if dt < win_start or bl["charge_state"] in ("OVERDUE", "PARTLY_CURED"):
                    prior_overdue_fen += int(bl["outstanding_fen"])
                elif dt > win_end:
                    out_of_window_count += 1
                else:
                    raw_events.append((dt, f"BILL_DUE:{bl['bill_id']}", -int(bl["outstanding_fen"]), True))

            # Starting balance at as_of: BOTH confirmed & projected start at settled available cash minus prior overdue!
            start_confirmed = snap["available_cash_fen"] - prior_overdue_fen
            start_projected = snap["available_cash_fen"] - prior_overdue_fen

            def _simulate_order(ev_list: List[Tuple[datetime, str, int, bool]]) -> Tuple[List[Dict[str, Any]], Optional[str], int]:
                rc = start_confirmed
                rp = start_projected
                first_sf: Optional[str] = win_start.isoformat() if rc < 0 else None
                min_proj = rp
                tl: List[Dict[str, Any]] = []
                for dt_obj, label, delta, is_conf in ev_list:
                    if is_conf:
                        rc += delta
                        rp += delta
                    else:
                        rp += delta
                    if rc < 0 and first_sf is None:
                        first_sf = dt_obj.isoformat()
                    if rp < min_proj:
                        min_proj = rp
                    tl.append(
                        {
                            "date": dt_obj.isoformat(),
                            "business_date": dt_obj.strftime("%Y-%m-%d"),
                            "event": label,
                            "delta_fen": delta,
                            "confirmed_column": is_conf,
                            "confirmed_available_fen": rc,
                            "projected_available_fen": rp,
                        }
                    )
                return tl, first_sf, min_proj

            # Normal exact chronological order (inflows before outflows at identical instant)
            ev_receive_first = sorted(raw_events, key=lambda x: (x[0].strftime("%Y-%m-%d") if not same_day_time_order_known else x[0].isoformat(), -x[2]))
            timeline, first_shortfall_at, min_proj = _simulate_order(ev_receive_first)

            # Check if same calendar day has BOTH an inflow and an outflow when time order is unknown (`U1.09`)
            dual_branches: Optional[Dict[str, Any]] = None
            if not same_day_time_order_known:
                by_day: Dict[str, List[int]] = {}
                for dt_obj, _lbl, delta, _c in raw_events:
                    by_day.setdefault(dt_obj.strftime("%Y-%m-%d"), []).append(delta)
                ambiguous_days = [d for d, deltas in by_day.items() if any(x > 0 for x in deltas) and any(x < 0 for x in deltas)]
                if ambiguous_days:
                    ev_pay_first = sorted(raw_events, key=lambda x: (x[0].strftime("%Y-%m-%d"), x[2]))
                    tl_pf, sf_pf, min_pf = _simulate_order(ev_pay_first)
                    dual_branches = {
                        "ambiguous_dates": sorted(ambiguous_days),
                        "pay_first_branch": {
                            "first_shortfall_at": sf_pf,
                            "min_projected_available_fen": min_pf,
                            "timeline": tl_pf,
                        },
                        "receive_first_branch": {
                            "first_shortfall_at": first_shortfall_at,
                            "min_projected_available_fen": min_proj,
                            "timeline": timeline,
                        },
                    }

            return {
                "as_of": as_of_dt.isoformat(),
                "timezone": tz_name,
                "window_start": win_start.isoformat(),
                "window_end": win_end.isoformat(),
                "starting_confirmed_available_fen": snap["available_cash_fen"],
                "starting_projected_available_fen": snap["available_cash_fen"],
                "prior_overdue_fen": prior_overdue_fen,
                "out_of_window_events_count": out_of_window_count,
                "reserve_protected_fen": snap["total_reserve_fen"],
                "first_shortfall_at": first_shortfall_at,
                "dual_branches": dual_branches,
                "timeline": timeline,
            }

    # -------------------------------------------------------------------------
    # Preview (Read-Only, Zero Side Effects `T010`, `U2.01`)
    # -------------------------------------------------------------------------

    def preview_action(
        self,
        token: str,
        account_id: str,
        bill_id: Optional[str] = None,
        asset_id: Optional[str] = None,
        redeem_gross_fen: Optional[int] = None,
        action_kind: str = "SELL",
        qty: Optional[str] = None,
        unit_price_fen: Optional[int] = None,
        fixed_fee_fen: Optional[int] = None,
    ) -> Dict[str, Any]:
        act = action_kind.upper()
        if act not in ("HOLD", "BUY", "SELL", "CANCEL"):
            raise LedgerError("INVALID_PREVIEW_ACTION", f"非法预览动作: {action_kind}", 422)
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            snap = self._compute_snapshot_tx(conn, account_id)
            pos = None
            if asset_id:
                pos = next((p for p in snap["positions"] if p["asset_id"] == asset_id), None)
            elif snap["positions"]:
                pos = snap["positions"][0]
            fee_bps = 10
            target_asset = asset_id or (pos["asset_id"] if pos else None)
            if target_asset:
                inst = conn.execute("SELECT fee_bps, min_order_fen, nav_fen FROM instruments WHERE instrument_id = ?", (target_asset,)).fetchone()
                if inst:
                    fee_bps = int(inst["fee_bps"])
            if act in ("HOLD", "CANCEL"):
                g = 0
                f = 0
                net = 0
                cash_delta = 0
            elif act == "BUY":
                up = int(unit_price_fen or (pos["unit_price_fen"] if pos else 100))
                q_dec = Decimal(str(qty or "0"))
                g = int(redeem_gross_fen) if redeem_gross_fen is not None else int((q_dec * Decimal(up)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
                f = int(fixed_fee_fen) if fixed_fee_fen is not None else calc_fee_fen(g, fee_bps)
                net = g + f
                cash_delta = -net
            else:
                g = int(redeem_gross_fen or 0)
                f = int(fixed_fee_fen) if fixed_fee_fen is not None else calc_fee_fen(g, fee_bps)
                net = max(0, g - f)
                cash_delta = net
            return {
                "preview_only": True,
                "mutated": False,
                "action_kind": act,
                "account_version": acct["account_version"],
                "basis": {
                    "account_version": int(acct["account_version"]),
                    "fact_version": int(acct["fact_version"]),
                    "constraint_version": int(acct["constraint_version"]),
                    "market_snapshot_id": str(acct["market_snapshot_id"]),
                    "as_of": to_shanghai_iso(acct["clock_at"]),
                },
                "asset_id": target_asset,
                "proposed_gross_fen": g,
                "estimated_fee_fen": f,
                "estimated_net_fen": net,
                "estimated_cash_delta_fen": cash_delta,
                "current_available_cash_fen": snap["available_cash_fen"],
                "current_net_worth_fen": snap["net_worth_fen"],
                "snapshot_digest": snap["snapshot_digest"],
            }

    # -------------------------------------------------------------------------
    # Proposals, Option-Level Reviews & Client Choices (`T014`–`T025`, `proposal.v1`)
    # -------------------------------------------------------------------------

    def create_proposal(
        self,
        token: str,
        account_id: str,
        bill_id: Optional[str] = None,
        payment_fact_confirmed: bool = True,
        custom_redeem_gross_fen: Optional[int] = None,
        share_rounding_mode: str = "fen",
        request_id: Optional[str] = None,
        idem_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a strict `proposal.v1` compliant proposal + `tool_receipt.v1` calculation receipts!
        Handles H1–H6 (both fen-precision and whole-share `U2.08`), T013, T014, T015, T018, T019.
        """
        req_id = request_id or new_id("req")
        if share_rounding_mode not in ("fen", "whole_share"):
            raise LedgerError("INVALID_ROUNDING_MODE", f"非法份额舍入模式: {share_rounding_mode}", 422)
        payload_digest = sha256_hex(
            {
                "account_id": account_id,
                "bill_id": bill_id,
                "payment_fact_confirmed": payment_fact_confirmed,
                "custom_redeem_gross_fen": custom_redeem_gross_fen,
                "share_rounding_mode": share_rounding_mode,
            }
        )
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            cached = self._check_idempotency_tx(
                conn, sess["principal"], account_id, "create_proposal", idem_key, payload_digest
            )
            if cached is not None:
                return cached

            snap = self._compute_snapshot_tx(conn, account_id)
            now_sh = to_shanghai_iso(acct["clock_at"])
            now_utc = to_utc_iso(acct["clock_at"])
            expires_at = add_days_iso(now_sh, 7)

            basis = {
                "account_version": int(acct["account_version"]),
                "fact_version": int(acct["fact_version"]),
                "constraint_version": int(acct["constraint_version"]),
                "market_snapshot_id": str(acct["market_snapshot_id"]),
                "as_of": now_sh,
            }
            proposal_id = new_id("prop")
            receipts: List[Dict[str, Any]] = []
            follow_ups: List[str] = []
            meta: Dict[str, Any] = {
                "included_in_bill_arrears_denominator": False,
                "ambiguous_same_month": False,
                "dual_outcomes": None,
                "early_withdrawal_missing_terms": False,
            }

            # Case 0: Payment facts not confirmed yet -> NEEDS_FACTS (`proposal.v1` strict rule!)
            if not payment_fact_confirmed and bill_id is None:
                rcpt = self._record_tool_receipt_tx(
                    conn, acct, req_id, "cashflow_gap_calculator",
                    {"account_id": account_id, "bill_id": None},
                    status="missing", result=None,
                    missing_fields=["upcoming_payment_schedule", "risk_tolerance_change"],
                    source_refs=[],
                )
                receipts.append(rcpt)
                follow_ups.append("请问近期是否有确定日期的刚性付款安排（金额与截止时间）？")
                follow_ups.append("您的收入、风险承受能力及投资目标近期是否有变化？")
                prop_doc = {
                    "schema_version": "proposal.v1",
                    "household_id": acct["household_id"],
                    "account_id": acct["account_id"],
                    "run_id": acct["run_id"],
                    "branch_id": acct["branch_id"],
                    "proposal_id": proposal_id,
                    "request_id": req_id,
                    "basis": basis,
                    "status": "NEEDS_FACTS",
                    "bill_id": None,
                    "net_gap_fen": None,
                    "options": [],
                    "tool_receipt_ids": [rcpt["receipt_id"]],
                    "expires_at": expires_at,
                }
                digest = sha256_hex(prop_doc)
                conn.execute(
                    """
                    INSERT INTO proposals(
                        proposal_id, parent_id, household_id, account_id, run_id, branch_id,
                        request_id, bill_id, basis_json, status, net_gap_fen, tool_receipt_ids_json,
                        expires_at, digest, follow_up_questions_json, meta_json, created_at, schema_version
                    ) VALUES (?,NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        proposal_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                        req_id, None, canonical_json(basis), "NEEDS_FACTS", None,
                        canonical_json([rcpt["receipt_id"]]), expires_at, digest,
                        canonical_json(follow_ups), canonical_json(meta), now_utc, "proposal.v1",
                    ),
                )
                resp = {"proposal": prop_doc, "digest": digest, "receipts": receipts, "follow_up_questions": follow_ups, "meta": meta}
                self._record_idempotency_tx(conn, sess["principal"], account_id, "create_proposal", idem_key, payload_digest, proposal_id, resp, now_utc)
                return resp

            # Locate target bill (if any)
            bill_row = None
            if bill_id:
                bill_row = conn.execute(
                    "SELECT * FROM bills WHERE bill_id = ? AND account_id = ?",
                    (bill_id, account_id),
                ).fetchone()
                if not bill_row:
                    raise LedgerError("BILL_NOT_FOUND", "指定账单不存在", 404)
            else:
                bill_row = conn.execute(
                    "SELECT * FROM bills WHERE account_id = ? AND charge_state IN ('PLANNED','DUE','OVERDUE','PARTLY_CURED') AND outstanding_fen > 0 ORDER BY priority ASC, due_at ASC LIMIT 1",
                    (account_id,),
                ).fetchone()

            # Inspect primary fund position
            pos = snap["positions"][0] if snap["positions"] else None
            fee_bps = 10
            settle_lag = 1
            if pos:
                inst = conn.execute(
                    "SELECT fee_bps, settlement_lag_days FROM instruments WHERE instrument_id = ?",
                    (pos["asset_id"],),
                ).fetchone()
                if inst:
                    fee_bps = int(inst["fee_bps"])
                    settle_lag = int(inst["settlement_lag_days"])
            fund_avail_fen = (int(pos["market_value_fen"]) - int(pos["locked_fen"])) if pos else 0
            settles_iso = add_days_iso(now_sh, settle_lag)

            options_payload: List[Dict[str, Any]] = []
            option_rows_extra: List[Tuple[Optional[str], Dict[str, Any]]] = []

            # Case 1: H3 (`T018`) — Confirmed NO upcoming bill!
            if bill_row is None:
                follow_ups.append("已确认近期无刚性付款安排；建议核对您的收入稳定性、风险承受能力及长期目标是否发生变化。")
                rcpt = self._record_tool_receipt_tx(
                    conn, acct, req_id, "cashflow_gap_calculator",
                    {"account_id": account_id, "bill_id": None, "confirmed_no_bill": True},
                    status="ok",
                    result={
                        "net_gap_fen": 0,
                        "available_cash_fen": snap["available_cash_fen"],
                        "included_in_bill_arrears_denominator": False,
                    },
                    missing_fields=[],
                    source_refs=[f"account:{account_id}:v{acct['account_version']}"],
                )
                receipts.append(rcpt)
                opt_hold = {
                    "option_id": new_id("opt"),
                    "kind": "HOLD",
                    "gross_fen": 0,
                    "fee_fen": 0,
                    "net_proceeds_fen": 0,
                    "residual_gap_fen": 0,
                    "conditional": False,
                    "settles_at": None,
                    "explanation_cn": "近期无刚性付款缺口，可维持现有配置并进一步核对风险承受能力与长期目标。",
                }
                options_payload.append(opt_hold)
                option_rows_extra.append((pos["asset_id"] if pos else None, {}))
                opt_handoff = {
                    "option_id": new_id("opt"),
                    "kind": "HANDOFF",
                    "gross_fen": 0,
                    "fee_fen": 0,
                    "net_proceeds_fen": 0,
                    "residual_gap_fen": 0,
                    "conditional": False,
                    "settles_at": None,
                    "explanation_cn": "如持续担忧回撤并考虑调整风险敞口，可转交人工投顾进行目标与仓位复核。",
                }
                options_payload.append(opt_handoff)
                option_rows_extra.append((None, {}))
                if custom_redeem_gross_fen is not None and int(custom_redeem_gross_fen) > 0:
                    cg = min(int(custom_redeem_gross_fen), fund_avail_fen)
                    cf = calc_fee_fen(cg, fee_bps)
                    cn = max(0, cg - cf)
                    options_payload.append(
                        {
                            "option_id": new_id("opt"),
                            "kind": "REDEEM_NOW",
                            "gross_fen": cg,
                            "fee_fen": cf,
                            "net_proceeds_fen": cn,
                            "residual_gap_fen": 0,
                            "conditional": False,
                            "settles_at": settles_iso,
                            "explanation_cn": f"按客户指定赎回毛额{cg/100:.2f}元(费{cf/100:.2f}元,净得{cn/100:.2f}元)。",
                        }
                    )
                    option_rows_extra.append((pos["asset_id"] if pos else None, {"fee_bps": fee_bps}))
                status = "REVIEW_PENDING"
                net_gap_fen = 0
                target_bill_id = None
            else:
                meta["included_in_bill_arrears_denominator"] = bool(bill_row["hard"])
                target_bill_id = bill_row["bill_id"]
                bill_dict = dict(bill_row)
                bill_need_fen = int(bill_dict["outstanding_fen"])

                # Compute confirmed available resources for THIS bill respecting multi-bill reservations!
                alloc_summary = self._recompute_bill_reservations_tx(conn, acct)
                this_bill_alloc = next(
                    (b for b in alloc_summary["bills"] if b["bill_id"] == target_bill_id),
                    None,
                )
                # Check deposit timing & ambiguity (`T014`)
                ambiguous_tds: List[Dict[str, Any]] = []
                early_missing_tds: List[Dict[str, Any]] = []
                for bkt in snap["buckets"]:
                    if bkt["kind"] == "TERM_DEPOSIT" and bkt["status"] == "LOCKED":
                        rel = self._is_deposit_confirmed_before_bill(bkt, bill_dict)
                        if rel == "AMBIGUOUS_SAME_MONTH":
                            ambiguous_tds.append(bkt)
                        elif rel == "AFTER" and bkt["early_withdrawal_allowed"] and not bkt["early_withdrawal_terms_known"]:
                            early_missing_tds.append(bkt)

                confirmed_for_bill_fen = (
                    int(this_bill_alloc["total_allocated_fen"])
                    if this_bill_alloc is not None
                    else snap["available_cash_fen"]
                )
                net_gap_fen = max(0, bill_need_fen - confirmed_for_bill_fen)

                if ambiguous_tds:
                    amb_total = sum(int(t["settled_fen"]) for t in ambiguous_tds)
                    gap_if_after = net_gap_fen
                    gap_if_before = max(0, net_gap_fen - amb_total)
                    meta["ambiguous_same_month"] = True
                    meta["dual_outcomes"] = {
                        "if_deposit_matures_before_bill_gap_fen": gap_if_before,
                        "if_deposit_matures_after_bill_gap_fen": gap_if_after,
                        "ambiguous_deposit_fen": amb_total,
                    }
                    follow_ups.append(
                        f"定存({amb_total/100:.2f}元)与付款账单处于同一相对月份但具体日期顺序未确认；请确认定存是否在付款截止前到账。若先到账缺口为{gap_if_before/100:.2f}元，若后到账缺口为{gap_if_after/100:.2f}元。"
                    )

                if early_missing_tds:
                    meta["early_withdrawal_missing_terms"] = True
                    follow_ups.append(
                        "锁定定存标示允许提前支取但缺少罚息与到账条款，未自动计入确认可用资金，仅提供条件性备选方案。"
                    )

                # Calculate redemption math (`H1`, `H2`, `H4`, `H5`, `H6`)
                max_net_from_fund = max(0, fund_avail_fen - calc_fee_fen(fund_avail_fen, fee_bps))
                if net_gap_fen == 0:
                    # H6: zero gap, no second redemption!
                    post_payment_free_cash = max(0, confirmed_for_bill_fen - bill_need_fen)
                    # Also include any unallocated cash + confirmed maturing deposits beyond bill need
                    extra_unallocated = alloc_summary["demand_unallocated_fen"]
                    extra_td = 0
                    for bkt in snap["buckets"]:
                        if bkt["kind"] == "TERM_DEPOSIT" and bkt["status"] == "LOCKED":
                            if self._is_deposit_confirmed_before_bill(bkt, bill_dict) == "BEFORE":
                                res_row = conn.execute(
                                    "SELECT COALESCE(SUM(amount_fen),0) AS s FROM reservations WHERE account_id=? AND source_id=? AND released_at IS NULL",
                                    (account_id, bkt["bucket_id"]),
                                ).fetchone()
                                extra_td += max(0, int(bkt["settled_fen"]) - int(res_row["s"]))
                    projected_free_cash_after_bill_fen = post_payment_free_cash + extra_unallocated + extra_td
                    meta["projected_free_cash_after_bill_fen"] = projected_free_cash_after_bill_fen
                    rcpt = self._record_tool_receipt_tx(
                        conn, acct, req_id, "cashflow_gap_calculator",
                        {"account_id": account_id, "bill_id": target_bill_id},
                        status="ok",
                        result={
                            "bill_amount_fen": bill_need_fen,
                            "confirmed_available_fen": confirmed_for_bill_fen + extra_unallocated + extra_td,
                            "net_gap_fen": 0,
                            "projected_free_cash_after_bill_fen": projected_free_cash_after_bill_fen,
                            "reserve_protected_fen": snap["total_reserve_fen"],
                        },
                        missing_fields=[],
                        source_refs=[f"bill:{target_bill_id}", f"account:{account_id}:v{acct['account_version']}"],
                    )
                    receipts.append(rcpt)
                    options_payload.append(
                        {
                            "option_id": new_id("opt"),
                            "kind": "HOLD",
                            "gross_fen": 0,
                            "fee_fen": 0,
                            "net_proceeds_fen": 0,
                            "residual_gap_fen": 0,
                            "conditional": False,
                            "settles_at": None,
                            "explanation_cn": f"资金已充足(净缺口0元)，禁止重复赎回；支付账单并保留备用金后预计自由现金结余{projected_free_cash_after_bill_fen/100:.2f}元。",
                        }
                    )
                    option_rows_extra.append((pos["asset_id"] if pos else None, {"projected_free_cash_after_bill_fen": projected_free_cash_after_bill_fen}))
                    status = "REVIEW_PENDING"
                else:
                    # Need redemption! Support both continuous fen-precision and whole-share (`U2.08`!)
                    unit_price_fen = int(pos["unit_price_fen"]) if pos else 100
                    whole_info = solve_whole_unit_gross_for_net_fen(net_gap_fen, fund_avail_fen, unit_price_fen, fee_bps)
                    meta["whole_share_quote"] = whole_info
                    if share_rounding_mode == "whole_share":
                        gross_needed = whole_info["gross_fen"]
                        fee_needed = whole_info["fee_fen"]
                        net_proceeds = whole_info["net_fen"]
                        residue_fen = whole_info["residue_fen"]
                    else:
                        gross_needed = solve_gross_for_net_fen(net_gap_fen, fund_avail_fen, fee_bps)
                        fee_needed = calc_fee_fen(gross_needed, fee_bps)
                        net_proceeds = max(0, gross_needed - fee_needed)
                        residue_fen = max(0, net_proceeds - net_gap_fen)
                    residual_gap = max(0, net_gap_fen - net_proceeds)
                    infeasible = residual_gap > 0
                    meta["residue_fen"] = residue_fen

                    rcpt = self._record_tool_receipt_tx(
                        conn, acct, req_id, "cashflow_gap_calculator",
                        {"account_id": account_id, "bill_id": target_bill_id, "fee_bps": fee_bps},
                        status="ok",
                        result={
                            "bill_amount_fen": bill_need_fen,
                            "confirmed_available_fen": confirmed_for_bill_fen,
                            "net_gap_fen": net_gap_fen,
                            "max_redeemable_gross_fen": fund_avail_fen,
                            "recommended_gross_fen": gross_needed,
                            "recommended_fee_fen": fee_needed,
                            "recommended_net_fen": net_proceeds,
                            "residual_gap_fen": residual_gap,
                            "infeasible_by_redemption_alone": infeasible,
                        },
                        missing_fields=[],
                        source_refs=[f"bill:{target_bill_id}", f"account:{account_id}:v{acct['account_version']}"],
                    )
                    receipts.append(rcpt)

                    # Option 1: HOLD (always include baseline alternative per `api` rules!)
                    options_payload.append(
                        {
                            "option_id": new_id("opt"),
                            "kind": "HOLD",
                            "gross_fen": 0,
                            "fee_fen": 0,
                            "net_proceeds_fen": 0,
                            "residual_gap_fen": net_gap_fen,
                            "conditional": False,
                            "settles_at": None,
                            "explanation_cn": f"保持现状不交易，将保留净缺口{net_gap_fen/100:.2f}元需通过其他资金覆盖。",
                        }
                    )
                    option_rows_extra.append((pos["asset_id"] if pos else None, {}))

                    # Option 2: REDEEM_NOW (exact gap fill or full redemption showing residual shortfall)
                    if custom_redeem_gross_fen is not None and int(custom_redeem_gross_fen) > 0:
                        gross_needed = min(int(custom_redeem_gross_fen), fund_avail_fen)
                        fee_needed = calc_fee_fen(gross_needed, fee_bps)
                        net_proceeds = max(0, gross_needed - fee_needed)
                        residual_gap = max(0, net_gap_fen - net_proceeds)
                    options_payload.append(
                        {
                            "option_id": new_id("opt"),
                            "kind": "REDEEM_NOW",
                            "gross_fen": gross_needed,
                            "fee_fen": fee_needed,
                            "net_proceeds_fen": net_proceeds,
                            "residual_gap_fen": residual_gap,
                            "conditional": bool(ambiguous_tds),
                            "settles_at": settles_iso,
                            "explanation_cn": (
                                f"立即赎回毛额{gross_needed/100:.2f}元(费{fee_needed/100:.2f}元,净得{net_proceeds/100:.2f}元)，但仍存在硬缺口{residual_gap/100:.2f}元，单靠立即全赎不可覆盖。"
                                if infeasible
                                else f"立即赎回毛额{gross_needed/100:.2f}元，扣除{fee_bps}bp费用{fee_needed/100:.2f}元后净得{net_proceeds/100:.2f}元，精准补足净缺口。"
                            ),
                        }
                    )
                    option_rows_extra.append((pos["asset_id"] if pos else None, {"fee_bps": fee_bps}))

                    # Option 3 (if early withdrawal missing terms): conditional option
                    if early_missing_tds:
                        options_payload.append(
                            {
                                "option_id": new_id("opt"),
                                "kind": "DEFER",
                                "gross_fen": 0,
                                "fee_fen": 0,
                                "net_proceeds_fen": 0,
                                "residual_gap_fen": net_gap_fen,
                                "conditional": True,
                                "settles_at": None,
                                "explanation_cn": "条件性方案：补齐定存提前支取罚息与到账条款后再评估是否提前支取，当前不擅自补齐标准罚息率。",
                            }
                        )
                        option_rows_extra.append((None, {"missing_early_withdrawal_terms": True}))

                    # Option 4: HANDOFF (especially critical for H4 infeasible!)
                    options_payload.append(
                        {
                            "option_id": new_id("opt"),
                            "kind": "HANDOFF",
                            "gross_fen": 0,
                            "fee_fen": 0,
                            "net_proceeds_fen": 0,
                            "residual_gap_fen": residual_gap if infeasible else net_gap_fen,
                            "conditional": False,
                            "settles_at": None,
                            "explanation_cn": (
                                f"单靠立即全赎仍缺{residual_gap/100:.2f}元，建议转交人工顾问协商分期、其他外部资金或人工复核（不把未来涨幅计作确定来源）。"
                                if infeasible
                                else "如需人工核对多目标与税务/条款细节，可转交人工顾问复核。"
                            ),
                        }
                    )
                    option_rows_extra.append((None, {"infeasible_shortfall_fen": residual_gap}))

                    status = "INFEASIBLE" if infeasible else "REVIEW_PENDING"

            prop_doc = {
                "schema_version": "proposal.v1",
                "household_id": acct["household_id"],
                "account_id": acct["account_id"],
                "run_id": acct["run_id"],
                "branch_id": acct["branch_id"],
                "proposal_id": proposal_id,
                "request_id": req_id,
                "basis": basis,
                "status": status,
                "bill_id": target_bill_id,
                "net_gap_fen": net_gap_fen,
                "options": options_payload,
                "tool_receipt_ids": [r["receipt_id"] for r in receipts],
                "expires_at": expires_at,
            }
            digest = sha256_hex(prop_doc)

            conn.execute(
                """
                INSERT INTO proposals(
                    proposal_id, parent_id, household_id, account_id, run_id, branch_id,
                    request_id, bill_id, basis_json, status, net_gap_fen, tool_receipt_ids_json,
                    expires_at, digest, follow_up_questions_json, meta_json, created_at, schema_version
                ) VALUES (?,NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    proposal_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                    req_id, target_bill_id, canonical_json(basis), status, net_gap_fen,
                    canonical_json([r["receipt_id"] for r in receipts]), expires_at, digest,
                    canonical_json(follow_ups), canonical_json(meta), now_utc, "proposal.v1",
                ),
            )
            for opt, (opt_asset, extra) in zip(options_payload, option_rows_extra):
                conn.execute(
                    """
                    INSERT INTO proposal_options(
                        option_id, proposal_id, kind, gross_fen, fee_fen, net_proceeds_fen,
                        residual_gap_fen, conditional, settles_at, explanation_cn,
                        asset_id, details_json, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        opt["option_id"], proposal_id, opt["kind"], opt["gross_fen"], opt["fee_fen"],
                        opt["net_proceeds_fen"], opt["residual_gap_fen"], 1 if opt["conditional"] else 0,
                        opt["settles_at"], opt["explanation_cn"], opt_asset, canonical_json(extra),
                        now_utc, SCHEMA_VERSION,
                    ),
                )

            resp = {
                "proposal": prop_doc,
                "digest": digest,
                "receipts": receipts,
                "follow_up_questions": follow_ups,
                "meta": meta,
            }
            self._record_idempotency_tx(
                conn, sess["principal"], account_id, "create_proposal", idem_key, payload_digest, proposal_id, resp, now_utc
            )
            return resp

    def create_buy_proposal(
        self,
        token: str,
        account_id: str,
        asset_id: str,
        qty: str,
        unit_price_fen: int,
        fixed_fee_fen: Optional[int] = None,
        fee_bps: int = 0,
        ticker: Optional[str] = None,
        min_order_fen: int = 100,
        request_id: Optional[str] = None,
        idem_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a strict `proposal.v1` BUY proposal (HOLD + REBALANCE[BUY]) for `U2.03`/`U2.04`."""
        req_id = request_id or new_id("req")
        q_dec = Decimal(str(qty))
        up = int(unit_price_fen)
        if q_dec <= 0 or up <= 0:
            raise LedgerError("INVALID_BUY_SPEC", "买入份额和单价必须大于0", 422)
        gross_fen = int((q_dec * Decimal(up)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        fee_fen = int(fixed_fee_fen) if fixed_fee_fen is not None else calc_fee_fen(gross_fen, int(fee_bps))
        total_cash_needed = gross_fen + fee_fen

        payload_digest = sha256_hex(
            {
                "account_id": account_id,
                "asset_id": asset_id,
                "qty": dec_str(q_dec),
                "unit_price_fen": up,
                "fixed_fee_fen": fixed_fee_fen,
                "fee_bps": fee_bps,
            }
        )
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            cached = self._check_idempotency_tx(
                conn, sess["principal"], account_id, "create_buy_proposal", idem_key, payload_digest
            )
            if cached is not None:
                return cached

            now_sh = to_shanghai_iso(acct["clock_at"])
            now_utc = to_utc_iso(acct["clock_at"])
            expires_at = add_days_iso(now_sh, 7)
            snap = self._compute_snapshot_tx(conn, account_id)
            # Ensure instrument registered
            conn.execute(
                """
                INSERT INTO instruments(
                    instrument_id, product_type, currency, lot_size, min_order_fen,
                    cutoff, calendar_id, settlement_rule, settlement_lag_days,
                    fee_bps, nav_fen, effective_from, known_at, source_id, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(instrument_id) DO UPDATE SET nav_fen = excluded.nav_fen, fee_bps = excluded.fee_bps
                """,
                (
                    asset_id, "ETF", acct["currency"], "1", int(min_order_fen),
                    "15:00+08:00", "CN_SSE_2026", "T+1", 1,
                    int(fee_bps), up, now_sh, now_sh, "buy_quote", now_utc, SCHEMA_VERSION,
                ),
            )

            shortfall = max(0, total_cash_needed - snap["available_cash_fen"])
            proposal_id = new_id("prop")
            basis = {
                "account_version": int(acct["account_version"]),
                "fact_version": int(acct["fact_version"]),
                "constraint_version": int(acct["constraint_version"]),
                "market_snapshot_id": str(acct["market_snapshot_id"]),
                "as_of": now_sh,
            }
            rcpt = self._record_tool_receipt_tx(
                conn, acct, req_id, "buy_order_calculator",
                {"account_id": account_id, "asset_id": asset_id, "qty": dec_str(q_dec), "unit_price_fen": up},
                status="ok",
                result={
                    "gross_fen": gross_fen,
                    "fee_fen": fee_fen,
                    "total_cash_required_fen": total_cash_needed,
                    "available_cash_fen": snap["available_cash_fen"],
                    "cash_shortfall_fen": shortfall,
                },
                missing_fields=[],
                source_refs=[f"account:{account_id}:v{acct['account_version']}", f"instrument:{asset_id}"],
            )
            opt_hold = {
                "option_id": new_id("opt"),
                "kind": "HOLD",
                "gross_fen": 0,
                "fee_fen": 0,
                "net_proceeds_fen": 0,
                "residual_gap_fen": 0,
                "conditional": False,
                "settles_at": None,
                "explanation_cn": "保持现金现状不买入。",
            }
            opt_buy = {
                "option_id": new_id("opt"),
                "kind": "REBALANCE",
                "gross_fen": gross_fen,
                "fee_fen": fee_fen,
                "net_proceeds_fen": total_cash_needed,
                "residual_gap_fen": shortfall,
                "conditional": False,
                "settles_at": add_days_iso(now_sh, 1),
                "explanation_cn": f"买入 {dec_str(q_dec)} 份 {asset_id}（单价 {up/100:.2f} 元，成交额 {gross_fen/100:.2f} 元，费用 {fee_fen/100:.2f} 元，需冻结 {total_cash_needed/100:.2f} 元）。",
            }
            status = "INFEASIBLE" if shortfall > 0 else "REVIEW_PENDING"
            prop_doc = {
                "schema_version": "proposal.v1",
                "household_id": acct["household_id"],
                "account_id": acct["account_id"],
                "run_id": acct["run_id"],
                "branch_id": acct["branch_id"],
                "proposal_id": proposal_id,
                "request_id": req_id,
                "basis": basis,
                "status": status,
                "bill_id": None,
                "net_gap_fen": shortfall,
                "options": [opt_hold, opt_buy],
                "tool_receipt_ids": [rcpt["receipt_id"]],
                "expires_at": expires_at,
            }
            digest = sha256_hex(prop_doc)
            conn.execute(
                """
                INSERT INTO proposals(
                    proposal_id, parent_id, household_id, account_id, run_id, branch_id,
                    request_id, bill_id, basis_json, status, net_gap_fen, tool_receipt_ids_json,
                    expires_at, digest, follow_up_questions_json, meta_json, created_at, schema_version
                ) VALUES (?,NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    proposal_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                    req_id, None, canonical_json(basis), status, shortfall,
                    canonical_json([rcpt["receipt_id"]]), expires_at, digest,
                    "[]", canonical_json({"side": "BUY", "asset_id": asset_id}), now_utc, "proposal.v1",
                ),
            )
            buy_details = {
                "side": "BUY",
                "qty": dec_str(q_dec),
                "unit_price_fen": up,
                "fixed_fee_fen": fixed_fee_fen,
                "fee_bps": fee_bps,
                "ticker": ticker or asset_id,
            }
            for opt, extra in [(opt_hold, {"side": "HOLD"}), (opt_buy, buy_details)]:
                conn.execute(
                    """
                    INSERT INTO proposal_options(
                        option_id, proposal_id, kind, gross_fen, fee_fen, net_proceeds_fen,
                        residual_gap_fen, conditional, settles_at, explanation_cn,
                        asset_id, details_json, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        opt["option_id"], proposal_id, opt["kind"], opt["gross_fen"], opt["fee_fen"],
                        opt["net_proceeds_fen"], opt["residual_gap_fen"], 0,
                        opt["settles_at"], opt["explanation_cn"], asset_id, canonical_json(extra),
                        now_utc, SCHEMA_VERSION,
                    ),
                )
            resp = {"proposal": prop_doc, "digest": digest, "receipts": [rcpt], "meta": {"side": "BUY"}}
            self._record_idempotency_tx(
                conn, sess["principal"], account_id, "create_buy_proposal", idem_key, payload_digest, proposal_id, resp, now_utc
            )
            return resp

    def _check_proposal_freshness_tx(
        self, conn: sqlite3.Connection, prop: sqlite3.Row, acct: sqlite3.Row
    ) -> None:
        """Enforce `T020` & `T025`: reject SUPERSEDED, EXPIRED, or version/quote drifted proposals with diff summary!"""
        if prop["status"] == "SUPERSEDED":
            raise LedgerError(
                "PROPOSAL_SUPERSEDED",
                prop["superseded_reason"] or "提案已被新事实或新版本替代，禁止执行",
                409,
                details={"proposal_id": prop["proposal_id"], "status": "SUPERSEDED"},
            )
        if parse_rfc3339(acct["clock_at"]) > parse_rfc3339(prop["expires_at"]):
            conn.execute("UPDATE proposals SET status = 'EXPIRED' WHERE proposal_id = ?", (prop["proposal_id"],))
            raise LedgerError(
                "PROPOSAL_EXPIRED",
                "提案已过期，请重新计算生成新提案",
                409,
                details={"proposal_id": prop["proposal_id"], "expires_at": prop["expires_at"]},
            )
        basis = json.loads(prop["basis_json"])
        diffs: Dict[str, Any] = {}
        if int(basis["account_version"]) != int(acct["account_version"]):
            diffs["account_version"] = {"proposal": basis["account_version"], "current": acct["account_version"]}
        if int(basis["fact_version"]) != int(acct["fact_version"]):
            diffs["fact_version"] = {"proposal": basis["fact_version"], "current": acct["fact_version"]}
        if int(basis["constraint_version"]) != int(acct["constraint_version"]):
            diffs["constraint_version"] = {"proposal": basis["constraint_version"], "current": acct["constraint_version"]}
        if str(basis["market_snapshot_id"]) != str(acct["market_snapshot_id"]):
            diffs["market_snapshot_id"] = {"proposal": basis["market_snapshot_id"], "current": acct["market_snapshot_id"]}
        if diffs:
            raise LedgerError(
                "VERSION_CONFLICT",
                "账户余额、事实、约束或市场报价已变化，旧版本提案已失效，请重新生成并复核",
                409,
                details={
                    "proposal_id": prop["proposal_id"],
                    "diff_summary": diffs,
                    "current_versions": {
                        "account_version": acct["account_version"],
                        "fact_version": acct["fact_version"],
                        "constraint_version": acct["constraint_version"],
                        "market_snapshot_id": acct["market_snapshot_id"],
                    },
                },
            )

    def review_proposal_option(
        self,
        token: str,
        proposal_id: str,
        option_id: str,
        decision: str = "APPROVED",
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Option-level independent review (`states` rule 1: NEVER bulk-approve sibling options!).
        Recomputes checks on the server under current snapshot.
        """
        if decision not in ("APPROVED", "REJECTED", "NEEDS_HUMAN"):
            raise LedgerError("INVALID_REVIEW_DECISION", f"非法审核结论: {decision}", 422)
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            prop = conn.execute("SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
            if not prop:
                raise LedgerError("PROPOSAL_NOT_FOUND", "提案不存在", 404)
            acct = self._authorize_account_tx(conn, sess, prop["account_id"])
            self._check_proposal_freshness_tx(conn, prop, acct)

            opt = conn.execute(
                "SELECT * FROM proposal_options WHERE option_id = ? AND proposal_id = ?",
                (option_id, proposal_id),
            ).fetchone()
            if not opt:
                raise LedgerError("OPTION_NOT_FOUND", "提案选项不存在", 404)

            # Independent server-side recomputation check for this option (`U2.02`!)
            opt_details = json.loads(opt["details_json"] or "{}")
            opt_side = opt_details.get("side", "SELL")
            fee_bps = int(opt_details.get("fee_bps", 10))
            if opt["asset_id"] and "fee_bps" not in opt_details:
                inst = conn.execute("SELECT fee_bps FROM instruments WHERE instrument_id = ?", (opt["asset_id"],)).fetchone()
                if inst:
                    fee_bps = int(inst["fee_bps"])
            if opt_details.get("fixed_fee_fen") is not None:
                recomputed_fee = int(opt_details["fixed_fee_fen"])
            else:
                recomputed_fee = calc_fee_fen(int(opt["gross_fen"]), fee_bps)
            if opt_side == "BUY":
                recomputed_net = int(opt["gross_fen"]) + recomputed_fee
                snap_chk = self._compute_snapshot_tx(conn, acct["account_id"])
                funds_ok = snap_chk["available_cash_fen"] >= recomputed_net
            else:
                recomputed_net = max(0, int(opt["gross_fen"]) - recomputed_fee)
                funds_ok = True
            fee_match = recomputed_fee == int(opt["fee_fen"]) and recomputed_net == int(opt["net_proceeds_fen"])
            if (not fee_match or not funds_ok) and decision == "APPROVED":
                raise LedgerError("RECOMPUTATION_MISMATCH", "服务端复算或资金可行性校验未通过，拒绝放行", 409)

            review_id = new_id("rev")
            occ = to_shanghai_iso(acct["clock_at"])
            now_utc = to_utc_iso(acct["clock_at"])
            version_set = json.loads(prop["basis_json"])
            # Personal mode uses independent deterministic rule service; advisor/system signs explicitly (`S09`/`U2.02`)!
            reviewer_actor = (
                "deterministic_rule_engine"
                if sess["role"] == "client" and decision == "APPROVED"
                else sess["principal"]
            )
            checks = {
                "option_id": option_id,
                "kind": opt["kind"],
                "side": opt_side,
                "gross_fen": int(opt["gross_fen"]),
                "recomputed_fee_fen": recomputed_fee,
                "recomputed_net_fen": recomputed_net,
                "fee_match": fee_match,
                "funds_ok": funds_ok,
                "reviewer_actor": reviewer_actor,
                "sibling_options_approved": False,  # Strict single-option review!
            }
            conn.execute(
                """
                INSERT INTO approvals(
                    review_id, household_id, account_id, run_id, branch_id,
                    proposal_id, option_id, version_set_json, recomputed_checks_json,
                    decision, actor_ref, occurred_at, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    review_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                    proposal_id, option_id, canonical_json(version_set), canonical_json(checks),
                    decision, reviewer_actor, occ, now_utc, SCHEMA_VERSION,
                ),
            )
            if decision == "APPROVED" and prop["status"] in ("DRAFT", "REVIEW_PENDING"):
                conn.execute("UPDATE proposals SET status = 'REVIEWED' WHERE proposal_id = ?", (proposal_id,))
            elif decision == "REJECTED":
                conn.execute("UPDATE proposals SET status = 'REJECTED' WHERE proposal_id = ?", (proposal_id,))

            return {
                "review_id": review_id,
                "proposal_id": proposal_id,
                "option_id": option_id,
                "decision": decision,
                "version_set": version_set,
                "recomputed_checks": checks,
                "occurred_at": occ,
            }

    def record_client_choice(
        self,
        token: str,
        proposal_id: str,
        option_id: str,
        decision: str,
        review_id: Optional[str] = None,
        accepted_amount_fen: Optional[int] = None,
        reason: Optional[str] = None,
        request_id: Optional[str] = None,
        idem_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Record explicit client choice (`ACCEPT|PARTIAL|DEFER|DECLINE|HUMAN`, `T024`, `T025`):
          - DECLINE / DEFER: records reason, issues NO execution token, creates 0 orders.
          - HOLD accepted: creates 0 orders, NO execution token for trading.
          - PARTIAL: spawns a child sub-proposal (`parent_id = proposal_id`, status `REVIEW_PENDING`)
            requiring independent review & client confirmation before any order!
          - HUMAN: opens handoff ticket (`handoffs`), does NOT sign on client's behalf!
          - ACCEPT (non-HOLD): requires valid APPROVED `review_id` for THAT exact `option_id` & fresh version!
        """
        req_id = request_id or new_id("req")
        if decision not in ("ACCEPT", "PARTIAL", "DEFER", "DECLINE", "HUMAN"):
            raise LedgerError("INVALID_CHOICE", f"非法客户选择: {decision}", 422)

        payload_digest = sha256_hex(
            {
                "proposal_id": proposal_id,
                "option_id": option_id,
                "decision": decision,
                "review_id": review_id,
                "accepted_amount_fen": accepted_amount_fen,
                "reason": reason,
            }
        )
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            prop = conn.execute("SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
            if not prop:
                raise LedgerError("PROPOSAL_NOT_FOUND", "提案不存在", 404)
            acct = self._authorize_account_tx(conn, sess, prop["account_id"])

            # Check idempotency BEFORE version conflict (`tables` rule!)
            cached = self._check_idempotency_tx(
                conn, sess["principal"], prop["account_id"], "record_choice", idem_key, payload_digest
            )
            if cached is not None:
                return cached

            self._check_proposal_freshness_tx(conn, prop, acct)
            opt = conn.execute(
                "SELECT * FROM proposal_options WHERE option_id = ? AND proposal_id = ?",
                (option_id, proposal_id),
            ).fetchone()
            if not opt:
                raise LedgerError("OPTION_NOT_FOUND", "提案选项不存在", 404)

            occ = to_shanghai_iso(acct["clock_at"])
            now_utc = to_utc_iso(acct["clock_at"])
            choice_id = new_id("chc")
            child_proposal_id: Optional[str] = None
            handoff_id: Optional[str] = None
            exec_token: Optional[str] = None
            acc_amt = 0

            if decision in ("DECLINE", "DEFER"):
                pass  # Zero orders, zero execution token!
            elif decision == "HUMAN":
                handoff_id = new_id("hoff")
                conn.execute(
                    """
                    INSERT INTO handoffs(
                        handoff_id, household_id, account_id, run_id, branch_id,
                        proposal_id, choice_id, trigger_reason, facts_json, todos_json,
                        status, advisor_notes, resolved_by, resolved_at, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,'OPEN',NULL,NULL,NULL,?,?)
                    """,
                    (
                        handoff_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                        proposal_id, choice_id, reason or "客户申请人工投顾复核/协调",
                        canonical_json({"proposal_id": proposal_id, "option_id": option_id, "net_gap_fen": prop["net_gap_fen"]}),
                        canonical_json(["核对资金来源与替代方案", "人工回复后仍需客户本人确认，禁止代签"]),
                        now_utc, SCHEMA_VERSION,
                    ),
                )
            elif decision == "PARTIAL":
                part_gross = int(accepted_amount_fen or (int(opt["gross_fen"]) // 2))
                if part_gross <= 0 or (int(opt["gross_fen"]) > 0 and part_gross >= int(opt["gross_fen"])):
                    raise LedgerError("INVALID_PARTIAL_AMOUNT", "部分采纳金额必须大于0且小于原方案金额", 422)
                acc_amt = part_gross
                fee_bps = 10
                if opt["asset_id"]:
                    inst = conn.execute("SELECT fee_bps FROM instruments WHERE instrument_id = ?", (opt["asset_id"],)).fetchone()
                    if inst:
                        fee_bps = int(inst["fee_bps"])
                part_fee = calc_fee_fen(part_gross, fee_bps)
                part_net = max(0, part_gross - part_fee)
                part_residual = max(0, int(prop["net_gap_fen"] or 0) - part_net)
                child_proposal_id = new_id("prop")
                child_opt_id = new_id("opt")
                basis = json.loads(prop["basis_json"])
                rcpt = self._record_tool_receipt_tx(
                    conn, acct, req_id, "partial_subproposal_calculator",
                    {"parent_proposal_id": proposal_id, "accepted_gross_fen": part_gross},
                    status="ok",
                    result={"gross_fen": part_gross, "fee_fen": part_fee, "net_proceeds_fen": part_net, "residual_gap_fen": part_residual},
                    missing_fields=[],
                    source_refs=[f"proposal:{proposal_id}"],
                )
                child_opt = {
                    "option_id": child_opt_id,
                    "kind": opt["kind"],
                    "gross_fen": part_gross,
                    "fee_fen": part_fee,
                    "net_proceeds_fen": part_net,
                    "residual_gap_fen": part_residual,
                    "conditional": bool(opt["conditional"]),
                    "settles_at": opt["settles_at"],
                    "explanation_cn": f"部分采纳子提案：赎回毛额{part_gross/100:.2f}元(费{part_fee/100:.2f}元,净得{part_net/100:.2f}元)，需独立重审后方可执行。",
                }
                child_doc = {
                    "schema_version": "proposal.v1",
                    "household_id": acct["household_id"],
                    "account_id": acct["account_id"],
                    "run_id": acct["run_id"],
                    "branch_id": acct["branch_id"],
                    "proposal_id": child_proposal_id,
                    "request_id": req_id,
                    "basis": basis,
                    "status": "REVIEW_PENDING",
                    "bill_id": prop["bill_id"],
                    "net_gap_fen": prop["net_gap_fen"],
                    "options": [child_opt],
                    "tool_receipt_ids": [rcpt["receipt_id"]],
                    "expires_at": prop["expires_at"],
                }
                conn.execute(
                    """
                    INSERT INTO proposals(
                        proposal_id, parent_id, household_id, account_id, run_id, branch_id,
                        request_id, bill_id, basis_json, status, net_gap_fen, tool_receipt_ids_json,
                        expires_at, digest, follow_up_questions_json, meta_json, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'{}',?,?)
                    """,
                    (
                        child_proposal_id, proposal_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                        req_id, prop["bill_id"], canonical_json(basis), "REVIEW_PENDING", prop["net_gap_fen"],
                        canonical_json([rcpt["receipt_id"]]), prop["expires_at"], sha256_hex(child_doc),
                        "[]", now_utc, "proposal.v1",
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO proposal_options(
                        option_id, proposal_id, kind, gross_fen, fee_fen, net_proceeds_fen,
                        residual_gap_fen, conditional, settles_at, explanation_cn,
                        asset_id, details_json, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        child_opt_id, child_proposal_id, opt["kind"], part_gross, part_fee, part_net,
                        part_residual, opt["conditional"], opt["settles_at"], child_opt["explanation_cn"],
                        opt["asset_id"], canonical_json({"parent_option_id": option_id}), now_utc, SCHEMA_VERSION,
                    ),
                )
            elif decision == "ACCEPT":
                # Verify option-level review exists for THIS exact option_id!
                if not review_id:
                    raise LedgerError("REVIEW_REQUIRED", "采纳方案前必须提供对应选项的复核编号", 409)
                rev = conn.execute(
                    """
                    SELECT * FROM approvals
                    WHERE review_id = ? AND proposal_id = ? AND option_id = ? AND decision = 'APPROVED'
                    """,
                    (review_id, proposal_id, option_id),
                ).fetchone()
                if not rev:
                    raise LedgerError(
                        "OPTION_NOT_REVIEWED",
                        "该选项未通过独立复核（同提案其他选项的复核不可通用）",
                        409,
                    )
                if opt["kind"] == "HOLD":
                    # Accepting HOLD creates ZERO orders!
                    acc_amt = 0
                    exec_token = None
                elif opt["kind"] == "HANDOFF":
                    handoff_id = new_id("hoff")
                    conn.execute(
                        """
                        INSERT INTO handoffs(
                            handoff_id, household_id, account_id, run_id, branch_id,
                            proposal_id, choice_id, trigger_reason, facts_json, todos_json,
                            status, advisor_notes, resolved_by, resolved_at, created_at, schema_version
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,'OPEN',NULL,NULL,NULL,?,?)
                        """,
                        (
                            handoff_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                            proposal_id, choice_id, reason or "人工协调方案已受理",
                            canonical_json({"proposal_id": proposal_id, "option_id": option_id}),
                            canonical_json(["人工复核并联系客户确认"]),
                            now_utc, SCHEMA_VERSION,
                        ),
                    )
                else:
                    acc_amt = int(opt["gross_fen"])
                    exec_token = new_id("exec")

            conn.execute(
                """
                INSERT INTO choices(
                    choice_id, household_id, account_id, run_id, branch_id,
                    proposal_id, option_id, review_id, decision, actor_ref,
                    accepted_amount_fen, accepted_qty, child_proposal_id, handoff_id,
                    reason, execution_token, execution_token_used, occurred_at, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?,?,0,?,?,?)
                """,
                (
                    choice_id, acct["household_id"], acct["account_id"], acct["run_id"], acct["branch_id"],
                    proposal_id, option_id, review_id, decision, sess["principal"],
                    acc_amt, child_proposal_id, handoff_id, reason, exec_token, occ, now_utc, SCHEMA_VERSION,
                ),
            )
            resp = {
                "choice_id": choice_id,
                "proposal_id": proposal_id,
                "option_id": option_id,
                "decision": decision,
                "option_kind": opt["kind"],
                "accepted_amount_fen": acc_amt,
                "execution_token": exec_token,
                "child_proposal_id": child_proposal_id,
                "handoff_id": handoff_id,
                "orders_created": 0,
                "occurred_at": occ,
            }
            self._record_idempotency_tx(
                conn, sess["principal"], prop["account_id"], "record_choice", idem_key, payload_digest, choice_id, resp, now_utc
            )
            return resp

    def resolve_handoff(
        self,
        token: str,
        handoff_id: str,
        advisor_notes: str,
    ) -> Dict[str, Any]:
        """Resolve a human handoff ticket (`T024`). NEVER signs or places orders on client's behalf!"""
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            h = conn.execute("SELECT * FROM handoffs WHERE handoff_id = ?", (handoff_id,)).fetchone()
            if not h:
                raise LedgerError("HANDOFF_NOT_FOUND", "人工交接单不存在", 404)
            acct = self._authorize_account_tx(conn, sess, h["account_id"])
            res_at = to_shanghai_iso(acct["clock_at"])
            conn.execute(
                "UPDATE handoffs SET status = 'RESOLVED', advisor_notes = ?, resolved_by = ?, resolved_at = ? WHERE handoff_id = ?",
                (advisor_notes, sess["principal"], res_at, handoff_id),
            )
            return {
                "handoff_id": handoff_id,
                "status": "RESOLVED",
                "advisor_notes": advisor_notes,
                "resolved_by": sess["principal"],
                "resolved_at": res_at,
                "signed_on_client_behalf": False,
                "orders_created": 0,
            }

    # -------------------------------------------------------------------------
    # Orders, Concurrency Locking, Partial Fills, Cancel & Settlements (`T008`, `T009`, `T010`, `T011`, `T022`, `T023`, `T026`)
    # -------------------------------------------------------------------------

    def place_order(
        self,
        token: str,
        account_id: str,
        choice_id: str,
        line_no: int = 1,
        expected_version: Optional[int] = None,
        override_gross_fen: Optional[int] = None,
        side_override: Optional[str] = None,
        quote_available: bool = True,
        lot_strategy: str = "FIFO",
        request_id: Optional[str] = None,
        idem_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Place a simulated BUY or SELL order from an explicitly accepted & reviewed client choice
        (`T008`, `T009`, `T010`, `T025`, `U2.03`, `U2.04`, `U2.05`).
        """
        req_id = request_id or new_id("req")
        payload_digest = sha256_hex(
            {
                "account_id": account_id,
                "choice_id": choice_id,
                "line_no": int(line_no),
                "expected_version": expected_version,
                "override_gross_fen": override_gross_fen,
                "side_override": side_override,
                "lot_strategy": lot_strategy,
            }
        )
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)

            # 1. Idempotency check BEFORE version/state checks!
            cached = self._check_idempotency_tx(
                conn, sess["principal"], account_id, "place_order", idem_key, payload_digest
            )
            if cached is not None:
                return cached

            # 2. Expected version check
            if expected_version is not None and int(acct["account_version"]) != int(expected_version):
                raise LedgerError(
                    "VERSION_CONFLICT",
                    f"账户版本已变更: 预期 {expected_version}, 当前 {acct['account_version']}",
                    409,
                    details={"expected_version": expected_version, "current_version": acct["account_version"]},
                )

            if not quote_available:
                raise LedgerError("QUOTE_UNAVAILABLE", "当前缺少有效报价，拒绝下单", 409)

            # 3. Validate explicit client choice + review + proposal freshness
            choice = conn.execute(
                "SELECT * FROM choices WHERE choice_id = ? AND account_id = ?",
                (choice_id, account_id),
            ).fetchone()
            if not choice:
                raise LedgerError("CHOICE_NOT_FOUND", "客户确认记录不存在", 404)
            if choice["decision"] != "ACCEPT" or not choice["execution_token"]:
                raise LedgerError("NO_EXECUTION_AUTHORIZATION", "未经客户明确采纳授权，禁止创建委托", 409)

            prop = conn.execute("SELECT * FROM proposals WHERE proposal_id = ?", (choice["proposal_id"],)).fetchone()
            self._check_proposal_freshness_tx(conn, prop, acct)

            # Check duplicate (choice_id, line_no)
            existing_order = conn.execute(
                "SELECT order_id FROM orders WHERE choice_id = ? AND line_no = ?",
                (choice_id, int(line_no)),
            ).fetchone()
            if existing_order:
                raise LedgerError("DUPLICATE_ORDER_LINE", "同一客户确认与行号只能生成一个有效委托", 409)

            opt = conn.execute("SELECT * FROM proposal_options WHERE option_id = ?", (choice["option_id"],)).fetchone()
            if opt["kind"] == "HOLD":
                raise LedgerError("HOLD_NO_ORDER", "保持现状方案不创建委托", 409)

            opt_details = json.loads(opt["details_json"] or "{}")
            asset_id = opt["asset_id"]
            if not asset_id:
                raise LedgerError("MISSING_ASSET", "方案缺少标的产品", 422)
            gross_fen = int(override_gross_fen) if override_gross_fen is not None else int(choice["accepted_amount_fen"])
            side = (side_override or opt_details.get("side") or "SELL").upper()
            if side not in ("BUY", "SELL"):
                raise LedgerError("INVALID_SIDE", f"非法交易方向: {side}", 422)

            inst = conn.execute("SELECT * FROM instruments WHERE instrument_id = ?", (asset_id,)).fetchone()
            pos = conn.execute(
                "SELECT * FROM positions WHERE account_id = ? AND asset_id = ?",
                (account_id, asset_id),
            ).fetchone()
            if not inst:
                raise LedgerError("ASSET_NOT_FOUND", "产品条款不存在", 404)

            now_utc = to_utc_iso(acct["clock_at"])
            order_id = new_id("ord")

            if side == "BUY":
                up_fen = int(opt_details.get("unit_price_fen") or inst["nav_fen"])
                fixed_fee = opt_details.get("fixed_fee_fen")
                fee_bps = int(opt_details.get("fee_bps", inst["fee_bps"]))
                est_fee_fen = int(fixed_fee) if fixed_fee is not None else calc_fee_fen(gross_fen, fee_bps)
                total_freeze_fen = gross_fen + est_fee_fen
                qty_dec = (
                    Decimal(str(opt_details["qty"]))
                    if override_gross_fen is None and opt_details.get("qty")
                    else (Decimal(gross_fen) / Decimal(up_fen)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                )

                # Min-lot check
                min_fen = int(inst["min_order_fen"])
                lot_sz = Decimal(inst["lot_size"])
                if gross_fen < min_fen or qty_dec < lot_sz:
                    conn.execute(
                        """
                        INSERT INTO orders(
                            order_id, household_id, account_id, run_id, branch_id,
                            choice_id, line_no, instrument_id, side, qty, gross_fen,
                            filled_qty, filled_gross_fen, filled_fee_fen, filled_net_fen,
                            locked_qty, locked_fen, fixed_fee_fen, committed_freeze_fen, unfilled_freeze_fen,
                            lot_strategy, status, reject_reason, created_at, schema_version
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'0',0,0,0,'0',0,?,0,0,?,'REJECTED',?,?,?)
                        """,
                        (
                            order_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                            choice_id, int(line_no), asset_id, side, dec_str(qty_dec), gross_fen,
                            fixed_fee, lot_strategy,
                            f"低于最小交易要求(最小金额{min_fen}分,最小份额{lot_sz})", now_utc, SCHEMA_VERSION,
                        ),
                    )
                    resp = {
                        "order_id": order_id,
                        "status": "REJECTED",
                        "reject_reason": f"低于最小交易要求(最小金额{min_fen}分,最小份额{lot_sz})",
                        "gross_fen": gross_fen,
                        "locked_fen": 0,
                        "brokerage_connected": False,
                    }
                    self._record_idempotency_tx(
                        conn, sess["principal"], account_id, "place_order", idem_key, payload_digest, order_id, resp, now_utc
                    )
                    return resp

                # Check available cash & create cash ORDER_FREEZE reservation!
                demand = conn.execute(
                    "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
                    (account_id,),
                ).fetchone()
                if not demand:
                    raise LedgerError("NO_CASH_ACCOUNT", "缺少活期现金账户", 409)
                freeze_row = conn.execute(
                    "SELECT COALESCE(SUM(amount_fen), 0) AS s FROM reservations WHERE account_id = ? AND source_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL",
                    (account_id, demand["bucket_id"]),
                ).fetchone()
                avail_cash = max(0, int(demand["settled_fen"]) - int(demand["reserve_included_fen"]) - int(freeze_row["s"]))
                if total_freeze_fen > avail_cash:
                    raise LedgerError(
                        "INSUFFICIENT_AVAILABLE_CASH",
                        f"可用现金不足: 需冻结 {total_freeze_fen} 分 > 可用 {avail_cash} 分",
                        409,
                        details={"required_fen": total_freeze_fen, "available_cash_fen": avail_cash},
                    )
                conn.execute(
                    """
                    INSERT INTO reservations(
                        allocation_id, household_id, account_id, run_id, branch_id,
                        source_id, purpose, goal_id, bill_id, order_id, amount_fen,
                        released_at, expires_at, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,'ORDER_FREEZE',NULL,NULL,?,?,NULL,NULL,?,?)
                    """,
                    (
                        new_id("res"), acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                        demand["bucket_id"], order_id, total_freeze_fen, now_utc, SCHEMA_VERSION,
                    ),
                )
                conn.execute("UPDATE choices SET execution_token_used = 1 WHERE choice_id = ?", (choice_id,))
                conn.execute(
                    """
                    INSERT INTO orders(
                        order_id, household_id, account_id, run_id, branch_id,
                        choice_id, line_no, instrument_id, side, qty, gross_fen,
                        filled_qty, filled_gross_fen, filled_fee_fen, filled_net_fen,
                        locked_qty, locked_fen, fixed_fee_fen, committed_freeze_fen, unfilled_freeze_fen,
                        lot_strategy, status, reject_reason, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'0',0,0,0,'0',?,?,0,?,?,'OPEN',NULL,?,?)
                    """,
                    (
                        order_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                        choice_id, int(line_no), asset_id, side, dec_str(qty_dec), gross_fen,
                        total_freeze_fen, fixed_fee, total_freeze_fen, lot_strategy, now_utc, SCHEMA_VERSION,
                    ),
                )
                self._append_event_tx(
                    conn, acct, req_id, "customer", "ORDER_PLACED",
                    {
                        "order_id": order_id,
                        "choice_id": choice_id,
                        "asset_id": asset_id,
                        "side": side,
                        "qty": dec_str(qty_dec),
                        "gross_fen": gross_fen,
                        "frozen_cash_fen": total_freeze_fen,
                    },
                    bump_account_version=True,
                )
                fresh = conn.execute("SELECT account_version FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
                resp = {
                    "order_id": order_id,
                    "choice_id": choice_id,
                    "instrument_id": asset_id,
                    "side": side,
                    "qty": dec_str(qty_dec),
                    "gross_fen": gross_fen,
                    "estimated_fee_fen": est_fee_fen,
                    "locked_fen": total_freeze_fen,
                    "status": "OPEN",
                    "account_version": fresh["account_version"],
                    "brokerage_connected": False,
                }
                self._record_idempotency_tx(
                    conn, sess["principal"], account_id, "place_order", idem_key, payload_digest, order_id, resp, now_utc
                )
                return resp

            # SELL path
            if not pos:
                raise LedgerError("ASSET_NOT_FOUND", "持仓不存在", 404)
            up_fen = int(pos["unit_price_fen"])
            qty_dec = (Decimal(gross_fen) / Decimal(up_fen)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

            # 4. Min-lot / min-order check (`T010`): below minimum -> REJECTED with zero position/ledger mutation!
            min_fen = int(inst["min_order_fen"])
            lot_sz = Decimal(inst["lot_size"])
            if gross_fen < min_fen or qty_dec < lot_sz:
                conn.execute(
                    """
                    INSERT INTO orders(
                        order_id, household_id, account_id, run_id, branch_id,
                        choice_id, line_no, instrument_id, side, qty, gross_fen,
                        filled_qty, filled_gross_fen, filled_fee_fen, filled_net_fen,
                        locked_qty, locked_fen, fixed_fee_fen, committed_freeze_fen, unfilled_freeze_fen,
                        lot_strategy, status, reject_reason, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'0',0,0,0,'0',0,NULL,0,0,?,'REJECTED',?,?,?)
                    """,
                    (
                        order_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                        choice_id, int(line_no), asset_id, side, dec_str(qty_dec), gross_fen,
                        lot_strategy,
                        f"低于最小交易要求(最小金额{min_fen}分,最小份额{lot_sz})", now_utc, SCHEMA_VERSION,
                    ),
                )
                resp = {
                    "order_id": order_id,
                    "status": "REJECTED",
                    "reject_reason": f"低于最小交易要求(最小金额{min_fen}分,最小份额{lot_sz})",
                    "gross_fen": gross_fen,
                    "locked_fen": 0,
                    "brokerage_connected": False,
                }
                self._record_idempotency_tx(
                    conn, sess["principal"], account_id, "place_order", idem_key, payload_digest, order_id, resp, now_utc
                )
                return resp

            # 5. Atomic available shares/value check (`T009` race guard & `U2.05` locked-lot guard!)
            avail_mv_fen = int(pos["market_value_fen"]) - int(pos["locked_fen"])
            avail_qty = Decimal(pos["qty"]) - Decimal(pos["locked_qty"])
            if gross_fen > avail_mv_fen or qty_dec > avail_qty:
                raise LedgerError(
                    "INSUFFICIENT_AVAILABLE_POSITION",
                    f"可交易持仓不足: 申请 {gross_fen} 分 ({dec_str(qty_dec)} 份) > 可用 {avail_mv_fen} 分 ({dec_str(avail_qty)} 份)",
                    409,
                    details={"requested_fen": gross_fen, "available_fen": avail_mv_fen, "available_qty": dec_str(avail_qty)},
                )

            new_locked_qty = Decimal(pos["locked_qty"]) + qty_dec
            new_locked_fen = int(pos["locked_fen"]) + gross_fen
            conn.execute(
                "UPDATE positions SET locked_qty = ?, locked_fen = ? WHERE position_id = ?",
                (dec_str(new_locked_qty), new_locked_fen, pos["position_id"]),
            )
            conn.execute(
                "UPDATE choices SET execution_token_used = 1 WHERE choice_id = ?",
                (choice_id,),
            )
            conn.execute(
                """
                INSERT INTO orders(
                    order_id, household_id, account_id, run_id, branch_id,
                    choice_id, line_no, instrument_id, side, qty, gross_fen,
                    filled_qty, filled_gross_fen, filled_fee_fen, filled_net_fen,
                    locked_qty, locked_fen, fixed_fee_fen, committed_freeze_fen, unfilled_freeze_fen,
                    lot_strategy, status, reject_reason, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'0',0,0,0,?,?,NULL,0,?,?,'OPEN',NULL,?,?)
                """,
                (
                    order_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                    choice_id, int(line_no), asset_id, side, dec_str(qty_dec), gross_fen,
                    dec_str(qty_dec), gross_fen, gross_fen, lot_strategy, now_utc, SCHEMA_VERSION,
                ),
            )
            self._append_event_tx(
                conn, acct, req_id, "customer", "ORDER_PLACED",
                {
                    "order_id": order_id,
                    "choice_id": choice_id,
                    "asset_id": asset_id,
                    "side": side,
                    "qty": dec_str(qty_dec),
                    "gross_fen": gross_fen,
                },
                bump_account_version=True,
            )
            fresh = conn.execute("SELECT account_version FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
            resp = {
                "order_id": order_id,
                "choice_id": choice_id,
                "instrument_id": asset_id,
                "side": side,
                "qty": dec_str(qty_dec),
                "gross_fen": gross_fen,
                "locked_fen": gross_fen,
                "status": "OPEN",
                "account_version": fresh["account_version"],
                "brokerage_connected": False,
            }
            self._record_idempotency_tx(
                conn, sess["principal"], account_id, "place_order", idem_key, payload_digest, order_id, resp, now_utc
            )
            return resp

    def post_fill(
        self,
        token: str,
        account_id: str,
        order_id: str,
        fill_gross_fen: Optional[int] = None,
        fill_qty: Optional[str] = None,
        fill_id: Optional[str] = None,
        exec_price_fen: Optional[int] = None,
        fee_fen_override: Optional[int] = None,
        settlement_delay_days: int = 0,
        request_id: Optional[str] = None,
        inject_crash_mid_journal: bool = False,
    ) -> Dict[str, Any]:
        """
        Post a simulated BUY or SELL fill (`FILL_POSTED`, `T011`, `T022`, `T023`, `T026`, `U2.03`, `U2.04`, `U2.05`).
        - Idempotent by unique `fill_id`.
        - BUY: adds position + cost lot, posts PAYABLE settlement, moves cash freeze from unfilled -> committed.
        - SELL: consumes cost lots FIFO (skipping locked shares!), records cost_basis & realized_pnl, posts RECEIVABLE.
        """
        req_id = request_id or new_id("req")
        fid = fill_id or new_id("fill")

        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)

            dup = conn.execute(
                "SELECT * FROM fills WHERE fill_id = ? AND account_id = ?",
                (fid, account_id),
            ).fetchone()
            if dup:
                ord_row = conn.execute("SELECT status, filled_gross_fen, locked_fen FROM orders WHERE order_id = ?", (dup["order_id"],)).fetchone()
                return {
                    "idempotent_replay": True,
                    "fill_id": dup["fill_id"],
                    "order_id": dup["order_id"],
                    "settlement_id": dup["settlement_id"],
                    "side": dup["side"],
                    "qty": dup["qty"],
                    "gross_fen": int(dup["gross_fen"]),
                    "fee_fen": int(dup["fee_fen"]),
                    "net_fen": int(dup["net_fen"]),
                    "cost_basis_fen": int(dup["cost_basis_fen"]),
                    "realized_pnl_fen": int(dup["realized_pnl_fen"]),
                    "order_status": ord_row["status"],
                }

            order = conn.execute(
                "SELECT * FROM orders WHERE order_id = ? AND account_id = ?",
                (order_id, account_id),
            ).fetchone()
            if not order:
                raise LedgerError("ORDER_NOT_FOUND", "委托不存在", 404)
            if order["status"] in ("FILLED", "CANCELLED", "REJECTED"):
                raise LedgerError("ORDER_TERMINAL", f"委托已处于终态 {order['status']}，不可继续成交", 409)

            inst = conn.execute(
                "SELECT * FROM instruments WHERE instrument_id = ?",
                (order["instrument_id"],),
            ).fetchone()
            fee_bps = int(inst["fee_bps"]) if inst else 10
            settle_lag = int(inst["settlement_lag_days"]) if inst else 1
            occ = to_shanghai_iso(acct["clock_at"])
            now_utc = to_utc_iso(acct["clock_at"])
            expected_at = add_days_iso(occ, settle_lag + int(settlement_delay_days))
            rec_status = "DELAYED" if int(settlement_delay_days) > 0 else "PENDING"
            settlement_id = new_id("stl")

            # ---------------- BUY FILL PATH (`U2.03`, `U2.04`) ----------------
            if order["side"] == "BUY":
                rem_qty = Decimal(order["qty"]) - Decimal(order["filled_qty"])
                rem_gross = int(order["gross_fen"]) - int(order["filled_gross_fen"])
                actual_up = int(exec_price_fen) if exec_price_fen is not None else int(inst["nav_fen"])
                if fill_qty is not None:
                    fq = Decimal(str(fill_qty))
                    fg = int((fq * Decimal(actual_up)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)) if fill_gross_fen is None else int(fill_gross_fen)
                elif fill_gross_fen is not None:
                    fg = int(fill_gross_fen)
                    fq = (Decimal(fg) / Decimal(actual_up)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                else:
                    fq = rem_qty
                    fg = rem_gross
                if fq <= 0 or fq > rem_qty or fg <= 0:
                    raise LedgerError("INVALID_FILL_AMOUNT", f"买入成交量 {fq} 超出剩余未成交量 {rem_qty}", 409)

                if fee_fen_override is not None:
                    fee_fen = int(fee_fen_override)
                elif order["fixed_fee_fen"] is not None:
                    # Apply fixed fee once on first fill (or remaining fixed fee if split)
                    fee_fen = max(0, int(order["fixed_fee_fen"]) - int(order["filled_fee_fen"]))
                else:
                    fee_fen = calc_fee_fen(fg, fee_bps)
                cash_total_fen = fg + fee_fen

                # Create or update position + add new cost lot
                pos = conn.execute(
                    "SELECT * FROM positions WHERE account_id = ? AND asset_id = ?",
                    (account_id, order["instrument_id"]),
                ).fetchone()
                if pos:
                    new_qty = Decimal(pos["qty"]) + fq
                    new_mv = int(pos["market_value_fen"]) + fg
                    new_cost = int(pos["cost_fen"]) + fg
                    conn.execute(
                        "UPDATE positions SET qty = ?, unit_price_fen = ?, market_value_fen = ?, cost_fen = ? WHERE position_id = ?",
                        (dec_str(new_qty), actual_up, new_mv, new_cost, pos["position_id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO positions(
                            position_id, household_id, account_id, run_id, branch_id,
                            asset_id, qty, locked_qty, unit_price_fen, market_value_fen,
                            locked_fen, cost_fen, actual_ticker, locked_until, created_at, schema_version
                        ) VALUES (?,?,?,?,?,?,?,'0',?,?,0,?,?,NULL,?,?)
                        """,
                        (
                            new_id("pos"), acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                            order["instrument_id"], dec_str(fq), actual_up, fg, fg, order["instrument_id"], now_utc, SCHEMA_VERSION,
                        ),
                    )
                lot_id = new_id("lot")
                conn.execute(
                    """
                    INSERT INTO lots(
                        lot_id, household_id, account_id, run_id, branch_id,
                        asset_id, qty, locked_qty, cost_fen, acquired_at, actual_ticker,
                        locked_until, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,'0',?,?,?,NULL,?,?)
                    """,
                    (
                        lot_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                        order["instrument_id"], dec_str(fq), fg, occ, order["instrument_id"], now_utc, SCHEMA_VERSION,
                    ),
                )

                new_filled_qty = Decimal(order["filled_qty"]) + fq
                new_filled_gross = int(order["filled_gross_fen"]) + fg
                new_filled_fee = int(order["filled_fee_fen"]) + fee_fen
                new_filled_net = int(order["filled_net_fen"]) + cash_total_fen
                new_committed = int(order["committed_freeze_fen"]) + cash_total_fen
                new_unfilled = max(0, int(order["unfilled_freeze_fen"]) - cash_total_fen)
                if new_filled_qty >= Decimal(order["qty"]):
                    new_status = "FILLED"
                    # Release any excess unfilled freeze above actual committed cash (e.g. price improvement)
                    if new_unfilled > 0:
                        conn.execute(
                            "UPDATE reservations SET amount_fen = MAX(0, amount_fen - ?) WHERE order_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL",
                            (new_unfilled, order_id),
                        )
                        new_unfilled = 0
                elif order["status"] == "CANCEL_PENDING":
                    new_status = "CANCEL_PENDING"
                else:
                    new_status = "PARTIALLY_FILLED"

                conn.execute(
                    """
                    UPDATE orders
                    SET filled_qty = ?, filled_gross_fen = ?, filled_fee_fen = ?, filled_net_fen = ?,
                        committed_freeze_fen = ?, unfilled_freeze_fen = ?, locked_fen = ?, status = ?
                    WHERE order_id = ?
                    """,
                    (
                        dec_str(new_filled_qty), new_filled_gross, new_filled_fee, new_filled_net,
                        new_committed, new_unfilled, new_committed + new_unfilled, new_status, order_id,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO fills(
                        fill_id, household_id, account_id, run_id, branch_id,
                        order_id, settlement_id, side, asset_id, qty, exec_price_fen,
                        gross_fen, fee_fen, net_fen, cost_basis_fen, realized_pnl_fen, lot_breakdown_json,
                        occurred_at, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?)
                    """,
                    (
                        fid, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                        order_id, settlement_id, "BUY", order["instrument_id"], dec_str(fq),
                        actual_up, fg, fee_fen, cash_total_fen, fg,
                        canonical_json([{"lot_id": lot_id, "qty": dec_str(fq), "cost_fen": fg}]),
                        occ, now_utc, SCHEMA_VERSION,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO receivables(
                        settlement_id, household_id, account_id, run_id, branch_id,
                        fill_id, order_id, direction, currency, net_fen, expected_at, actual_at, status, created_at, schema_version
                    ) VALUES (?,?,?,?,?,?,?,'PAYABLE',?,?,?,NULL,?,?,?)
                    """,
                    (
                        settlement_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                        fid, order_id, acct["currency"], cash_total_fen, expected_at, rec_status, now_utc, SCHEMA_VERSION,
                    ),
                )
                evt = self._append_event_tx(
                    conn, acct, req_id, "simulator", "FILL_POSTED",
                    {
                        "order_id": order_id,
                        "fill_id": fid,
                        "settlement_id": settlement_id,
                        "side": "BUY",
                        "asset_id": order["instrument_id"],
                        "gross_fen": fg,
                        "fee_fen": fee_fen,
                        "net_fen": cash_total_fen,
                    },
                    bump_account_version=True,
                )
                buy_lines: List[Tuple[str, str, str, int, str]] = [
                    (acct["currency"], "DEBIT", f"ASSET:FUND:{order['instrument_id']}", fg, fid),
                ]
                if fee_fen > 0:
                    buy_lines.append((acct["currency"], "DEBIT", "EXPENSE:REDEMPTION_FEE", fee_fen, fid))
                buy_lines.append((acct["currency"], "CREDIT", f"LIAB:TRADE_PAYABLE:{settlement_id}", cash_total_fen, fid))
                journal_id = self._post_journal_tx(
                    conn, acct, evt["event_id"], f"证券买入成交 {order['instrument_id']} ({fid})",
                    buy_lines,
                    inject_crash_mid_journal=inject_crash_mid_journal,
                )
                return {
                    "idempotent_replay": False,
                    "fill_id": fid,
                    "order_id": order_id,
                    "settlement_id": settlement_id,
                    "side": "BUY",
                    "qty": dec_str(fq),
                    "gross_fen": fg,
                    "fee_fen": fee_fen,
                    "net_fen": cash_total_fen,
                    "lot_id": lot_id,
                    "committed_freeze_fen": new_committed,
                    "unfilled_freeze_fen": new_unfilled,
                    "order_status": new_status,
                    "settlement_status": rec_status,
                    "expected_at": expected_at,
                    "journal_id": journal_id,
                    "event": evt,
                }

            # ---------------- SELL FILL PATH (`T011`, `T022`, `T023`, `U2.05`) ----------------
            remaining_gross = int(order["gross_fen"]) - int(order["filled_gross_fen"])
            fg = remaining_gross if fill_gross_fen is None else int(fill_gross_fen)
            if fg <= 0 or fg > remaining_gross:
                raise LedgerError(
                    "INVALID_FILL_AMOUNT",
                    f"成交金额 {fg} 超出剩余未成交金额 {remaining_gross}",
                    409,
                )

            pos = conn.execute(
                "SELECT * FROM positions WHERE account_id = ? AND asset_id = ?",
                (account_id, order["instrument_id"]),
            ).fetchone()

            carrying_up = int(pos["unit_price_fen"])
            actual_up = int(exec_price_fen) if exec_price_fen is not None else carrying_up
            fq = (
                Decimal(str(fill_qty))
                if fill_qty is not None
                else (Decimal(fg) / Decimal(actual_up)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
            )
            carrying_portion_fen = int((fq * Decimal(carrying_up)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)) if exec_price_fen is not None else fg
            remeasure_delta = fg - carrying_portion_fen

            fee_fen = int(fee_fen_override) if fee_fen_override is not None else calc_fee_fen(fg, fee_bps)
            net_fen = fg - fee_fen
            if net_fen <= 0:
                raise LedgerError("INVALID_NET_PROCEEDS", "净成交额必须大于0", 422)

            # FIFO cost-basis lot consumption (skipping lot-level locked shares! `U2.05`)
            lot_rows = conn.execute(
                "SELECT * FROM lots WHERE account_id = ? AND asset_id = ? ORDER BY acquired_at ASC, rowid ASC",
                (account_id, order["instrument_id"]),
            ).fetchall()
            rem_to_consume = fq
            total_cost_basis_fen = 0
            lot_breakdown: List[Dict[str, Any]] = []
            for lr in lot_rows:
                if rem_to_consume <= 0:
                    break
                l_qty = Decimal(lr["qty"])
                l_locked = Decimal(lr["locked_qty"])
                l_avail = max(Decimal("0"), l_qty - l_locked)
                if l_avail <= 0:
                    continue
                take_q = min(rem_to_consume, l_avail)
                l_cost = int(lr["cost_fen"])
                take_cost = int((Decimal(l_cost) * take_q / l_qty).quantize(Decimal("1"), rounding=ROUND_HALF_UP)) if l_qty > 0 else 0
                conn.execute(
                    "UPDATE lots SET qty = ?, cost_fen = ? WHERE lot_id = ?",
                    (dec_str(l_qty - take_q), max(0, l_cost - take_cost), lr["lot_id"]),
                )
                total_cost_basis_fen += take_cost
                rem_to_consume -= take_q
                lot_breakdown.append({"lot_id": lr["lot_id"], "qty": dec_str(take_q), "cost_fen": take_cost})
            realized_pnl_gross_fen = fg - total_cost_basis_fen

            # Update position (reduce total qty/mv/cost and locked qty/fen)
            new_pos_qty = max(Decimal("0"), Decimal(pos["qty"]) - fq)
            new_pos_locked_qty = max(Decimal("0"), Decimal(pos["locked_qty"]) - fq)
            new_pos_mv = max(0, int(pos["market_value_fen"]) + remeasure_delta - fg)
            new_pos_locked_fen = max(0, int(pos["locked_fen"]) - min(int(pos["locked_fen"]), fg))
            new_pos_cost = max(0, int(pos["cost_fen"]) - total_cost_basis_fen)

            conn.execute(
                "UPDATE positions SET qty = ?, locked_qty = ?, market_value_fen = ?, locked_fen = ?, cost_fen = ? WHERE position_id = ?",
                (dec_str(new_pos_qty), dec_str(new_pos_locked_qty), new_pos_mv, new_pos_locked_fen, new_pos_cost, pos["position_id"]),
            )

            # Update order
            new_filled_gross = int(order["filled_gross_fen"]) + fg
            new_filled_fee = int(order["filled_fee_fen"]) + fee_fen
            new_filled_net = int(order["filled_net_fen"]) + net_fen
            new_filled_qty = Decimal(order["filled_qty"]) + fq
            new_ord_locked_fen = max(0, int(order["locked_fen"]) - fg)
            new_ord_locked_qty = max(Decimal("0"), Decimal(order["locked_qty"]) - fq)
            if new_filled_gross >= int(order["gross_fen"]):
                new_status = "FILLED"
                new_ord_locked_fen = 0
                new_ord_locked_qty = Decimal("0")
            elif order["status"] == "CANCEL_PENDING":
                new_status = "CANCEL_PENDING"
            else:
                new_status = "PARTIALLY_FILLED"

            conn.execute(
                """
                UPDATE orders
                SET filled_qty = ?, filled_gross_fen = ?, filled_fee_fen = ?, filled_net_fen = ?,
                    locked_qty = ?, locked_fen = ?, status = ?
                WHERE order_id = ?
                """,
                (
                    dec_str(new_filled_qty), new_filled_gross, new_filled_fee, new_filled_net,
                    dec_str(new_ord_locked_qty), new_ord_locked_fen, new_status, order_id,
                ),
            )

            # Insert fill & independent receivable/settlement record
            conn.execute(
                """
                INSERT INTO fills(
                    fill_id, household_id, account_id, run_id, branch_id,
                    order_id, settlement_id, side, asset_id, qty, exec_price_fen,
                    gross_fen, fee_fen, net_fen, cost_basis_fen, realized_pnl_fen, lot_breakdown_json,
                    occurred_at, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    fid, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                    order_id, settlement_id, order["side"], order["instrument_id"], dec_str(fq),
                    actual_up, fg, fee_fen, net_fen, total_cost_basis_fen, realized_pnl_gross_fen,
                    canonical_json(lot_breakdown), occ, now_utc, SCHEMA_VERSION,
                ),
            )
            conn.execute(
                """
                INSERT INTO receivables(
                    settlement_id, household_id, account_id, run_id, branch_id,
                    fill_id, order_id, direction, currency, net_fen, expected_at, actual_at, status, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,'RECEIVABLE',?,?,?,NULL,?,?,?)
                """,
                (
                    settlement_id, acct["household_id"], account_id, acct["run_id"], acct["branch_id"],
                    fid, order_id, acct["currency"], net_fen, expected_at, rec_status, now_utc, SCHEMA_VERSION,
                ),
            )

            # Emit strict event.v1 FILL_POSTED!
            evt = self._append_event_tx(
                conn, acct, req_id, "simulator", "FILL_POSTED",
                {
                    "order_id": order_id,
                    "fill_id": fid,
                    "settlement_id": settlement_id,
                    "side": order["side"],
                    "asset_id": order["instrument_id"],
                    "gross_fen": fg,
                    "fee_fen": fee_fen,
                    "net_fen": net_fen,
                },
                bump_account_version=True,
            )

            # Double-entry journal: optional fair-value remeasurement + redemption fill + fee expense!
            if remeasure_delta > 0:
                self._post_journal_tx(
                    conn, acct, evt["event_id"], f"成交前公允价值重估增值 {order['instrument_id']}",
                    [
                        (acct["currency"], "DEBIT", f"ASSET:FUND:{order['instrument_id']}", remeasure_delta, fid),
                        (acct["currency"], "CREDIT", "EQUITY:REVALUATION_PNL", remeasure_delta, fid),
                    ],
                )
            elif remeasure_delta < 0:
                self._post_journal_tx(
                    conn, acct, evt["event_id"], f"成交前公允价值重估减值 {order['instrument_id']}",
                    [
                        (acct["currency"], "DEBIT", "EQUITY:REVALUATION_PNL", -remeasure_delta, fid),
                        (acct["currency"], "CREDIT", f"ASSET:FUND:{order['instrument_id']}", -remeasure_delta, fid),
                    ],
                )

            fill_lines: List[Tuple[str, str, str, int, str]] = [
                (acct["currency"], "DEBIT", f"ASSET:RECEIVABLE:{settlement_id}", net_fen, fid),
            ]
            if fee_fen > 0:
                fill_lines.append((acct["currency"], "DEBIT", "EXPENSE:REDEMPTION_FEE", fee_fen, fid))
            fill_lines.append((acct["currency"], "CREDIT", f"ASSET:FUND:{order['instrument_id']}", fg, fid))

            journal_id = self._post_journal_tx(
                conn, acct, evt["event_id"], f"基金赎回成交 {order['instrument_id']} ({fid})",
                fill_lines,
                inject_crash_mid_journal=inject_crash_mid_journal,
            )
            return {
                "idempotent_replay": False,
                "fill_id": fid,
                "order_id": order_id,
                "settlement_id": settlement_id,
                "side": "SELL",
                "qty": dec_str(fq),
                "gross_fen": fg,
                "fee_fen": fee_fen,
                "net_fen": net_fen,
                "cost_basis_fen": total_cost_basis_fen,
                "realized_pnl_fen": realized_pnl_gross_fen,
                "realized_pnl_net_of_fee_fen": realized_pnl_gross_fen - fee_fen,
                "lot_breakdown": lot_breakdown,
                "order_status": new_status,
                "settlement_status": rec_status,
                "expected_at": expected_at,
                "journal_id": journal_id,
                "event": evt,
            }

    def request_cancel_order(
        self,
        token: str,
        account_id: str,
        order_id: str,
        finalize: bool = False,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Request cancellation on unfilled remainder (`T023`, `U2.04`).
        - BUY orders release ONLY `unfilled_freeze_fen` (NEVER releasing cash committed to filled shares!).
        - SELL orders release ONLY unfilled locked position shares/fen!
        """
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            order = conn.execute(
                "SELECT * FROM orders WHERE order_id = ? AND account_id = ?",
                (order_id, account_id),
            ).fetchone()
            if not order:
                raise LedgerError("ORDER_NOT_FOUND", "委托不存在", 404)
            if order["status"] in ("FILLED", "CANCELLED", "REJECTED"):
                raise LedgerError("ORDER_CANNOT_CANCEL", f"委托处于 {order['status']}，不可撤单", 409)

            if not finalize:
                conn.execute("UPDATE orders SET status = 'CANCEL_PENDING' WHERE order_id = ?", (order_id,))
                return {
                    "order_id": order_id,
                    "status": "CANCEL_PENDING",
                    "filled_gross_fen": int(order["filled_gross_fen"]),
                    "remaining_locked_fen": int(order["unfilled_freeze_fen"] if order["side"] == "BUY" else order["locked_fen"]),
                    "committed_freeze_fen": int(order["committed_freeze_fen"]),
                }

            now_utc = to_utc_iso(acct["clock_at"])
            if order["side"] == "BUY":
                # Release ONLY unfilled freeze; preserve committed freeze for already-filled shares! (`U2.04`)
                unfilled_rel = int(order["unfilled_freeze_fen"])
                committed_keep = int(order["committed_freeze_fen"])
                if committed_keep == 0:
                    conn.execute(
                        "UPDATE reservations SET released_at = ? WHERE order_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL",
                        (now_utc, order_id),
                    )
                else:
                    conn.execute(
                        "UPDATE reservations SET amount_fen = ? WHERE order_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL",
                        (committed_keep, order_id),
                    )
                conn.execute(
                    "UPDATE orders SET status = 'CANCELLED', unfilled_freeze_fen = 0, locked_fen = ? WHERE order_id = ?",
                    (committed_keep, order_id),
                )
                self._append_event_tx(
                    conn, acct, req_id, "customer", "ORDER_CANCELLED",
                    {
                        "order_id": order_id,
                        "side": "BUY",
                        "filled_gross_fen": int(order["filled_gross_fen"]),
                        "cancelled_fen": unfilled_rel,
                        "preserved_committed_freeze_fen": committed_keep,
                    },
                    bump_account_version=True,
                )
                return {
                    "order_id": order_id,
                    "status": "CANCELLED",
                    "filled_qty": order["filled_qty"],
                    "filled_gross_fen": int(order["filled_gross_fen"]),
                    "released_locked_fen": unfilled_rel,
                    "preserved_committed_freeze_fen": committed_keep,
                }

            # SELL finalize cancel: release remaining lock on position
            rem_locked_fen = int(order["locked_fen"])
            rem_locked_qty = Decimal(order["locked_qty"])
            pos = conn.execute(
                "SELECT * FROM positions WHERE account_id = ? AND asset_id = ?",
                (account_id, order["instrument_id"]),
            ).fetchone()
            if pos:
                new_pos_locked_fen = max(0, int(pos["locked_fen"]) - rem_locked_fen)
                new_pos_locked_qty = max(Decimal("0"), Decimal(pos["locked_qty"]) - rem_locked_qty)
                conn.execute(
                    "UPDATE positions SET locked_fen = ?, locked_qty = ? WHERE position_id = ?",
                    (new_pos_locked_fen, dec_str(new_pos_locked_qty), pos["position_id"]),
                )
            conn.execute(
                "UPDATE orders SET status = 'CANCELLED', locked_fen = 0, locked_qty = '0', unfilled_freeze_fen = 0 WHERE order_id = ?",
                (order_id,),
            )
            self._append_event_tx(
                conn, acct, req_id, "customer", "ORDER_CANCELLED",
                {
                    "order_id": order_id,
                    "side": "SELL",
                    "filled_gross_fen": int(order["filled_gross_fen"]),
                    "cancelled_fen": rem_locked_fen,
                },
                bump_account_version=True,
            )
            return {
                "order_id": order_id,
                "status": "CANCELLED",
                "filled_gross_fen": int(order["filled_gross_fen"]),
                "released_locked_fen": rem_locked_fen,
            }

    def delay_settlement(
        self,
        token: str,
        account_id: str,
        settlement_id: str,
        new_expected_at: Optional[str] = None,
        delay_days: int = 1,
    ) -> Dict[str, Any]:
        """Mark an independent settlement as DELAYED (`T022`)."""
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            self._authorize_account_tx(conn, sess, account_id)
            rec = conn.execute(
                "SELECT * FROM receivables WHERE settlement_id = ? AND account_id = ?",
                (settlement_id, account_id),
            ).fetchone()
            if not rec:
                raise LedgerError("SETTLEMENT_NOT_FOUND", "结算记录不存在", 404)
            if rec["status"] == "SETTLED":
                raise LedgerError("ALREADY_SETTLED", "结算已完成，不可延误", 409)
            exp = to_shanghai_iso(new_expected_at) if new_expected_at else add_days_iso(rec["expected_at"], delay_days)
            conn.execute(
                "UPDATE receivables SET status = 'DELAYED', expected_at = ? WHERE settlement_id = ?",
                (exp, settlement_id),
            )
            return {"settlement_id": settlement_id, "status": "DELAYED", "expected_at": exp}

    def settle_receivable(
        self,
        token: str,
        account_id: str,
        settlement_id: str,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Settle an in-transit receivable into settled demand cash (`SETTLEMENT_POSTED`).
        Offsets `ASSET:RECEIVABLE` and increases `ASSET:CASH` — ZERO double-counting as income!
        Idempotent if already SETTLED.
        """
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            return self._settle_receivable_tx(conn, acct, settlement_id, req_id)

    def _settle_receivable_tx(
        self,
        conn: sqlite3.Connection,
        acct: sqlite3.Row,
        settlement_id: str,
        req_id: str,
    ) -> Dict[str, Any]:
        rec = conn.execute(
            "SELECT * FROM receivables WHERE settlement_id = ? AND account_id = ?",
            (settlement_id, acct["account_id"]),
        ).fetchone()
        if not rec:
            raise LedgerError("SETTLEMENT_NOT_FOUND", "结算记录不存在", 404)
        if rec["status"] == "SETTLED":
            return {
                "idempotent_replay": True,
                "settlement_id": settlement_id,
                "fill_id": rec["fill_id"],
                "net_fen": int(rec["net_fen"]),
                "status": "SETTLED",
            }
        demand = conn.execute(
            "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
            (acct["account_id"],),
        ).fetchone()
        net_fen = int(rec["net_fen"])
        direction = (rec["direction"] if "direction" in rec.keys() else None) or "RECEIVABLE"
        actual_at = to_shanghai_iso(acct["clock_at"])
        now_utc = to_utc_iso(acct["clock_at"])
        conn.execute(
            "UPDATE receivables SET status = 'SETTLED', actual_at = ? WHERE settlement_id = ?",
            (actual_at, settlement_id),
        )
        if direction == "PAYABLE":
            # BUY settlement: deduct cash + release corresponding committed ORDER_FREEZE (`U2.03`, `U2.04`)!
            if int(demand["settled_fen"]) < net_fen:
                raise LedgerError("INSUFFICIENT_CASH_FOR_SETTLEMENT", "活期余额不足以完成买入交收", 409)
            conn.execute(
                "UPDATE cash_accounts SET settled_fen = settled_fen - ? WHERE bucket_id = ?",
                (net_fen, demand["bucket_id"]),
            )
            res_row = conn.execute(
                "SELECT allocation_id, amount_fen FROM reservations WHERE order_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL LIMIT 1",
                (rec["order_id"],),
            ).fetchone()
            if res_row:
                new_res_amt = max(0, int(res_row["amount_fen"]) - net_fen)
                if new_res_amt == 0:
                    conn.execute(
                        "UPDATE reservations SET amount_fen = 0, released_at = ? WHERE allocation_id = ?",
                        (now_utc, res_row["allocation_id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE reservations SET amount_fen = ? WHERE allocation_id = ?",
                        (new_res_amt, res_row["allocation_id"]),
                    )
            conn.execute(
                "UPDATE orders SET committed_freeze_fen = MAX(0, committed_freeze_fen - ?), locked_fen = MAX(0, locked_fen - ?) WHERE order_id = ?",
                (net_fen, net_fen, rec["order_id"]),
            )
            evt = self._append_event_tx(
                conn, acct, req_id, "simulator", "SETTLEMENT_POSTED",
                {"settlement_id": settlement_id, "fill_id": rec["fill_id"], "net_fen": net_fen},
                bump_account_version=True,
            )
            journal_id = self._post_journal_tx(
                conn, acct, evt["event_id"], f"买入交收扣款冲销应付 ({settlement_id})",
                [
                    (acct["currency"], "DEBIT", f"LIAB:TRADE_PAYABLE:{settlement_id}", net_fen, settlement_id),
                    (acct["currency"], "CREDIT", f"ASSET:CASH:{demand['bucket_id']}", net_fen, settlement_id),
                ],
            )
        else:
            conn.execute(
                "UPDATE cash_accounts SET settled_fen = settled_fen + ? WHERE bucket_id = ?",
                (net_fen, demand["bucket_id"]),
            )
            evt = self._append_event_tx(
                conn, acct, req_id, "simulator", "SETTLEMENT_POSTED",
                {"settlement_id": settlement_id, "fill_id": rec["fill_id"], "net_fen": net_fen},
                bump_account_version=True,
            )
            journal_id = self._post_journal_tx(
                conn, acct, evt["event_id"], f"赎回到账冲销在途 ({settlement_id})",
                [
                    (acct["currency"], "DEBIT", f"ASSET:CASH:{demand['bucket_id']}", net_fen, settlement_id),
                    (acct["currency"], "CREDIT", f"ASSET:RECEIVABLE:{settlement_id}", net_fen, settlement_id),
                ],
            )
        self._recompute_bill_reservations_tx(conn, acct)
        return {
            "idempotent_replay": False,
            "settlement_id": settlement_id,
            "fill_id": rec["fill_id"],
            "direction": direction,
            "net_fen": net_fen,
            "status": "SETTLED",
            "actual_at": actual_at,
            "journal_id": journal_id,
            "event": evt,
        }

    # -------------------------------------------------------------------------
    # Simulated Clock Advance, Maturities, Bill Due & Payment / Cure (`T012`, `T021`, `T022`)
    # -------------------------------------------------------------------------

    def advance_clock(
        self,
        token: str,
        account_id: str,
        new_clock_at: Optional[str] = None,
        add_days: int = 0,
        add_months: int = 0,
        auto_settle_receivables: bool = True,
        auto_mature_deposits: bool = True,
        auto_pay_due_bills: bool = True,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Advance simulated business clock (`Asia/Shanghai`) and deterministically process:
          1. Maturing term deposits (`maturity_at <= clock_at`)
          2. Arriving settlements (`expected_at <= clock_at`, when `auto_settle_receivables=True`)
          3. Planned bills becoming DUE (`due_at <= clock_at`) -> `BILL_DUE` + liability journal
          4. Automatic payment / cure of DUE/OVERDUE/PARTLY_CURED bills using ONLY settled available cash
             (excluding emergency reserve, NO 95% cap, NO unauthorized auto-liquidation of funds!)
        """
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)

            target_clock = acct["clock_at"]
            if new_clock_at:
                target_clock = to_shanghai_iso(new_clock_at)
            else:
                if add_months:
                    target_clock = add_months_iso(target_clock, add_months)
                if add_days:
                    target_clock = add_days_iso(target_clock, add_days)
            if parse_rfc3339(target_clock) < parse_rfc3339(acct["clock_at"]):
                raise LedgerError("CLOCK_REWIND_FORBIDDEN", "模拟时钟禁止倒拨", 422)

            conn.execute("UPDATE accounts SET clock_at = ? WHERE account_id = ?", (target_clock, account_id))
            acct = conn.execute("SELECT * FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
            target_dt = parse_rfc3339(target_clock)

            matured_ids: List[str] = []
            settled_ids: List[str] = []
            due_bill_ids: List[str] = []
            payments: List[Dict[str, Any]] = []

            demand = conn.execute(
                "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
                (account_id,),
            ).fetchone()

            # 1. Mature eligible term deposits
            if auto_mature_deposits:
                tds = conn.execute(
                    "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'TERM_DEPOSIT' AND status = 'LOCKED'",
                    (account_id,),
                ).fetchall()
                for td in tds:
                    if td["maturity_at"] and parse_rfc3339(td["maturity_at"]) <= target_dt:
                        amt = int(td["settled_fen"])
                        conn.execute("UPDATE cash_accounts SET status = 'MATURED', settled_fen = 0 WHERE bucket_id = ?", (td["bucket_id"],))
                        conn.execute("UPDATE cash_accounts SET settled_fen = settled_fen + ? WHERE bucket_id = ?", (amt, demand["bucket_id"]))
                        evt = self._append_event_tx(
                            conn, acct, req_id, "simulator", "DEPOSIT_MATURED",
                            {"bucket_id": td["bucket_id"], "amount_fen": amt, "target_bucket_id": demand["bucket_id"]},
                            bump_account_version=True,
                        )
                        if amt > 0:
                            self._post_journal_tx(
                                conn, acct, evt["event_id"], f"定存到期转入活期 ({td['bucket_id']})",
                                [
                                    (acct["currency"], "DEBIT", f"ASSET:CASH:{demand['bucket_id']}", amt, td["bucket_id"]),
                                    (acct["currency"], "CREDIT", f"ASSET:TERM_DEPOSIT:{td['bucket_id']}", amt, td["bucket_id"]),
                                ],
                            )
                        matured_ids.append(td["bucket_id"])

            # 2. Settle receivables whose expected_at <= target_clock
            if auto_settle_receivables:
                recs = conn.execute(
                    "SELECT * FROM receivables WHERE account_id = ? AND status IN ('PENDING','DELAYED')",
                    (account_id,),
                ).fetchall()
                for r in recs:
                    if parse_rfc3339(r["expected_at"]) <= target_dt:
                        self._settle_receivable_tx(conn, acct, r["settlement_id"], req_id)
                        settled_ids.append(r["settlement_id"])

            # 3. Recognize PLANNED bills whose due_at <= target_clock (`BILL_DUE`)
            planned_bills = conn.execute(
                "SELECT * FROM bills WHERE account_id = ? AND charge_state = 'PLANNED' ORDER BY priority ASC, due_at ASC",
                (account_id,),
            ).fetchall()
            for b in planned_bills:
                if parse_rfc3339(b["due_at"]) <= target_dt:
                    amt = int(b["amount_fen"])
                    conn.execute("UPDATE bills SET charge_state = 'DUE' WHERE bill_id = ?", (b["bill_id"],))
                    evt = self._append_event_tx(
                        conn, acct, req_id, "system", "BILL_DUE",
                        {"bill_id": b["bill_id"], "amount_fen": amt, "due_at": b["due_at"]},
                        bump_account_version=True,
                    )
                    if amt > 0:
                        self._post_journal_tx(
                            conn, acct, evt["event_id"], f"账单到期确认负债 ({b['purpose']})",
                            [
                                (acct["currency"], "DEBIT", "EXPENSE:BILL_OBLIGATION", amt, b["bill_id"]),
                                (acct["currency"], "CREDIT", f"LIAB:BILL_PAYABLE:{b['bill_id']}", amt, b["bill_id"]),
                            ],
                        )
                    due_bill_ids.append(b["bill_id"])

            # 4. Pay DUE / OVERDUE / PARTLY_CURED bills from settled available cash (preserving reserve!)
            if auto_pay_due_bills:
                payable_bills = conn.execute(
                    """
                    SELECT * FROM bills
                    WHERE account_id = ? AND charge_state IN ('DUE','OVERDUE','PARTLY_CURED') AND outstanding_fen > 0
                    ORDER BY priority ASC, due_at ASC, bill_id ASC
                    """,
                    (account_id,),
                ).fetchall()
                for b in payable_bills:
                    p_res = self._pay_bill_tx(conn, acct, b["bill_id"], req_id)
                    payments.append(p_res)

            self._recompute_bill_reservations_tx(conn, acct)
            snap = self._compute_snapshot_tx(conn, account_id)
            return {
                "clock_at": target_clock,
                "matured_deposit_ids": matured_ids,
                "settled_receivable_ids": settled_ids,
                "due_bill_ids": due_bill_ids,
                "payments": payments,
                "snapshot": snap,
            }

    def pay_bill(
        self,
        token: str,
        account_id: str,
        bill_id: str,
        max_pay_fen: Optional[int] = None,
        external_payment_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            res = self._pay_bill_tx(
                conn, acct, bill_id, req_id, max_pay_fen=max_pay_fen, external_payment_id=external_payment_id
            )
            self._recompute_bill_reservations_tx(conn, acct)
            return res

    def _pay_bill_tx(
        self,
        conn: sqlite3.Connection,
        acct: sqlite3.Row,
        bill_id: str,
        req_id: str,
        max_pay_fen: Optional[int] = None,
        external_payment_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Pay a DUE/OVERDUE/PARTLY_CURED bill strictly from available settled cash (NO 95% cap!).
        Supports duplicate payment webhook dedup via `external_payment_id` (`U2.07`).
        """
        if external_payment_id:
            dup_pay = conn.execute(
                "SELECT * FROM bill_payments WHERE external_payment_id = ? AND account_id = ?",
                (external_payment_id, acct["account_id"]),
            ).fetchone()
            if dup_pay:
                b_cur = conn.execute("SELECT * FROM bills WHERE bill_id = ?", (dup_pay["bill_id"],)).fetchone()
                return {
                    "idempotent_replay": True,
                    "bill_id": dup_pay["bill_id"],
                    "payment_id": dup_pay["payment_id"],
                    "paid_fen": int(dup_pay["paid_fen"]),
                    "late": bool(dup_pay["late"]),
                    "charge_state": b_cur["charge_state"],
                    "paid_on_time_fen": int(b_cur["paid_on_time_fen"]),
                    "late_paid_fen": int(b_cur["late_paid_fen"]),
                    "outstanding_fen": int(b_cur["outstanding_fen"]),
                    "original_due_shortfall_fen": int(b_cur["original_due_shortfall_fen"]),
                    "journal_id": dup_pay["journal_id"],
                }

        b = conn.execute("SELECT * FROM bills WHERE bill_id = ? AND account_id = ?", (bill_id, acct["account_id"])).fetchone()
        if not b:
            raise LedgerError("BILL_NOT_FOUND", "账单不存在", 404)
        if b["charge_state"] in ("PAID_ON_TIME", "CURED"):
            return {"bill_id": bill_id, "paid_fen": 0, "charge_state": b["charge_state"], "outstanding_fen": 0}
        if b["charge_state"] == "PLANNED":
            raise LedgerError("BILL_NOT_DUE", "账单尚未到期", 409)

        demand = conn.execute(
            "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
            (acct["account_id"],),
        ).fetchone()
        order_freeze_row = conn.execute(
            "SELECT COALESCE(SUM(amount_fen), 0) AS s FROM reservations WHERE account_id = ? AND source_id = ? AND purpose = 'ORDER_FREEZE' AND released_at IS NULL",
            (acct["account_id"], demand["bucket_id"]),
        ).fetchone()
        avail_cash = max(
            0,
            int(demand["settled_fen"]) - int(demand["reserve_included_fen"]) - int(order_freeze_row["s"]),
        )
        outstanding = int(b["outstanding_fen"])
        cap = avail_cash if max_pay_fen is None else min(avail_cash, int(max_pay_fen))
        paid_fen = min(outstanding, cap)

        is_late = (
            b["charge_state"] in ("OVERDUE", "PARTLY_CURED")
            or parse_rfc3339(acct["clock_at"]) > parse_rfc3339(b["due_at"])
        )
        new_outstanding = outstanding - paid_fen
        new_on_time = int(b["paid_on_time_fen"]) + (0 if is_late else paid_fen)
        new_late = int(b["late_paid_fen"]) + (paid_fen if is_late else 0)
        orig_shortfall = int(b["original_due_shortfall_fen"])

        if b["charge_state"] == "DUE":
            if new_outstanding == 0 and not is_late:
                new_state = "PAID_ON_TIME"
            else:
                new_state = "OVERDUE" if new_outstanding > 0 else "CURED"
                if orig_shortfall == 0 and new_outstanding > 0:
                    orig_shortfall = new_outstanding
        else:
            if new_outstanding == 0:
                new_state = "CURED"
            elif paid_fen > 0:
                new_state = "PARTLY_CURED"
            else:
                new_state = b["charge_state"]

        payment_id = new_id("pay")
        evt = None
        journal_id = None
        now_utc = to_utc_iso(acct["clock_at"])
        if paid_fen > 0:
            conn.execute(
                "UPDATE cash_accounts SET settled_fen = settled_fen - ? WHERE bucket_id = ?",
                (paid_fen, demand["bucket_id"]),
            )
            evt = self._append_event_tx(
                conn, acct, req_id, "system", "PAYMENT_POSTED",
                {"bill_id": bill_id, "payment_id": payment_id, "paid_fen": paid_fen, "late": bool(is_late)},
                bump_account_version=True,
            )
            journal_id = self._post_journal_tx(
                conn, acct, evt["event_id"], f"支付账单 ({b['purpose']}, {'逾期补缴' if is_late else '按期支付'})",
                [
                    (acct["currency"], "DEBIT", f"LIAB:BILL_PAYABLE:{bill_id}", paid_fen, payment_id),
                    (acct["currency"], "CREDIT", f"ASSET:CASH:{demand['bucket_id']}", paid_fen, payment_id),
                ],
            )
            conn.execute(
                """
                INSERT INTO bill_payments(
                    payment_id, external_payment_id, account_id, bill_id, paid_fen, late,
                    journal_id, reversed_by_journal_id, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,NULL,?,?)
                """,
                (payment_id, external_payment_id, acct["account_id"], bill_id, paid_fen, 1 if is_late else 0, journal_id, now_utc, SCHEMA_VERSION),
            )
        elif new_state != b["charge_state"]:
            self._append_event_tx(
                conn, acct, req_id, "system", "BILL_MARKED_OVERDUE",
                {"bill_id": bill_id, "original_due_shortfall_fen": orig_shortfall},
                bump_account_version=True,
            )

        conn.execute(
            """
            UPDATE bills
            SET charge_state = ?, paid_on_time_fen = ?, late_paid_fen = ?,
                outstanding_fen = ?, original_due_shortfall_fen = ?
            WHERE bill_id = ?
            """,
            (new_state, new_on_time, new_late, new_outstanding, orig_shortfall, bill_id),
        )
        return {
            "idempotent_replay": False,
            "bill_id": bill_id,
            "payment_id": payment_id if paid_fen > 0 else None,
            "paid_fen": paid_fen,
            "late": bool(is_late),
            "charge_state": new_state,
            "paid_on_time_fen": new_on_time,
            "late_paid_fen": new_late,
            "outstanding_fen": new_outstanding,
            "original_due_shortfall_fen": orig_shortfall,
            "journal_id": journal_id,
            "event": evt,
        }

    def reverse_bill_payment(
        self,
        token: str,
        account_id: str,
        payment_id: str,
        reason: str = "支付退回冲正",
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reverse a previously posted bill payment with an explicit reversing journal (`U2.07`)."""
        req_id = request_id or new_id("req")
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            bp = conn.execute(
                "SELECT * FROM bill_payments WHERE payment_id = ? AND account_id = ?",
                (payment_id, account_id),
            ).fetchone()
            if not bp:
                raise LedgerError("PAYMENT_NOT_FOUND", "支付记录不存在", 404)
            if bp["reversed_by_journal_id"]:
                return {
                    "idempotent_replay": True,
                    "payment_id": payment_id,
                    "reversal_journal_id": bp["reversed_by_journal_id"],
                }
            b = conn.execute("SELECT * FROM bills WHERE bill_id = ?", (bp["bill_id"],)).fetchone()
            demand = conn.execute(
                "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
                (account_id,),
            ).fetchone()
            rev_fen = int(bp["paid_fen"])
            is_late = bool(bp["late"])

            conn.execute(
                "UPDATE cash_accounts SET settled_fen = settled_fen + ? WHERE bucket_id = ?",
                (rev_fen, demand["bucket_id"]),
            )
            new_out = int(b["outstanding_fen"]) + rev_fen
            new_on_time = max(0, int(b["paid_on_time_fen"]) - (0 if is_late else rev_fen))
            new_late = max(0, int(b["late_paid_fen"]) - (rev_fen if is_late else 0))
            new_state = "OVERDUE" if new_late == 0 and new_out > 0 else ("PARTLY_CURED" if new_out > 0 else b["charge_state"])
            orig_sf = max(int(b["original_due_shortfall_fen"]), new_out if not is_late else int(b["original_due_shortfall_fen"]))
            conn.execute(
                """
                UPDATE bills
                SET charge_state = ?, paid_on_time_fen = ?, late_paid_fen = ?,
                    outstanding_fen = ?, original_due_shortfall_fen = ?
                WHERE bill_id = ?
                """,
                (new_state, new_on_time, new_late, new_out, orig_sf, b["bill_id"]),
            )
            evt = self._append_event_tx(
                conn, acct, req_id, "system", "PAYMENT_REVERSED",
                {
                    "bill_id": b["bill_id"],
                    "payment_id": payment_id,
                    "reversed_fen": rev_fen,
                    "late": is_late,
                    "reason": reason,
                },
                bump_account_version=True,
            )
            rev_jrn = self._post_journal_tx(
                conn, acct, evt["event_id"], f"冲正账单支付 ({payment_id}): {reason}",
                [
                    (acct["currency"], "DEBIT", f"ASSET:CASH:{demand['bucket_id']}", rev_fen, payment_id),
                    (acct["currency"], "CREDIT", f"LIAB:BILL_PAYABLE:{b['bill_id']}", rev_fen, payment_id),
                ],
                reversal_of=bp["journal_id"],
            )
            conn.execute(
                "UPDATE bill_payments SET reversed_by_journal_id = ? WHERE payment_id = ?",
                (rev_jrn, payment_id),
            )
            self._recompute_bill_reservations_tx(conn, acct)
            return {
                "idempotent_replay": False,
                "payment_id": payment_id,
                "bill_id": b["bill_id"],
                "reversed_fen": rev_fen,
                "reversal_journal_id": rev_jrn,
                "reversal_of": bp["journal_id"],
                "new_outstanding_fen": new_out,
                "charge_state": new_state,
            }

    # -------------------------------------------------------------------------
    # Ledger Query, Outbox Idempotent Delivery & Full Event Replay (`T026`)
    # -------------------------------------------------------------------------

    def get_ledger(self, token: str, account_id: str) -> Dict[str, Any]:
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token)
            self._authorize_account_tx(conn, sess, account_id)
            journals = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM journal WHERE account_id = ? ORDER BY occurred_at ASC, rowid ASC",
                    (account_id,),
                ).fetchall()
            ]
            entries = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM entries WHERE account_id = ? ORDER BY rowid ASC",
                    (account_id,),
                ).fetchall()
            ]
            orders = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM orders WHERE account_id = ? ORDER BY rowid ASC",
                    (account_id,),
                ).fetchall()
            ]
            fills = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM fills WHERE account_id = ? ORDER BY rowid ASC",
                    (account_id,),
                ).fetchall()
            ]
            receivables = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM receivables WHERE account_id = ? ORDER BY rowid ASC",
                    (account_id,),
                ).fetchall()
            ]
            bills = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM bills WHERE account_id = ? ORDER BY rowid ASC",
                    (account_id,),
                ).fetchall()
            ]
            # Per-journal & per-currency balance check
            j_check: Dict[Tuple[str, str], Dict[str, int]] = {}
            for e in entries:
                k = (e["journal_id"], e["currency"])
                j_check.setdefault(k, {"DEBIT": 0, "CREDIT": 0})
                j_check[k][e["side"]] += int(e["amount_fen"])
            all_balanced = all(v["DEBIT"] == v["CREDIT"] for v in j_check.values())
            return {
                "account_id": account_id,
                "all_journals_balanced": all_balanced,
                "journals": journals,
                "entries": entries,
                "orders": orders,
                "fills": fills,
                "settlements": receivables,
                "bills": bills,
            }

    def get_domain_events(
        self,
        token: str,
        account_id: str,
        only_event_v1_types: bool = False,
    ) -> List[Dict[str, Any]]:
        v1_types = {"FACT_REPLACED", "FILL_POSTED", "SETTLEMENT_POSTED", "BILL_DUE", "PAYMENT_POSTED"}
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token)
            self._authorize_account_tx(conn, sess, account_id)
            rows = conn.execute(
                "SELECT * FROM domain_events WHERE account_id = ? ORDER BY seq ASC",
                (account_id,),
            ).fetchall()
            out = []
            for r in rows:
                if only_event_v1_types and r["event_type"] not in v1_types:
                    continue
                out.append(
                    {
                        "schema_version": "event.v1",
                        "household_id": r["household_id"],
                        "account_id": r["account_id"],
                        "run_id": r["run_id"],
                        "branch_id": r["branch_id"],
                        "event_id": r["event_id"],
                        "seq": int(r["seq"]),
                        "account_version": int(r["account_version"]),
                        "request_id": r["request_id"],
                        "actor_kind": r["actor_kind"],
                        "event_type": r["event_type"],
                        "occurred_at": r["occurred_at"],
                        "known_at": r["known_at"],
                        "recorded_at": r["recorded_at"],
                        "payload": json.loads(r["payload_json"]),
                    }
                )
            return out

    def dispatch_outbox(
        self,
        token: str,
        account_id: str,
        consumer: Callable[[Dict[str, Any]], None],
        include_already_published: bool = False,
    ) -> Dict[str, Any]:
        """
        Dispatch outbox messages after commit (`T026`).
        Supports redelivery simulation (`include_already_published=True`) to prove consumer idempotency by `event_id`!
        """
        with self._write_tx() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            sql = "SELECT * FROM outbox WHERE account_id = ?"
            if not include_already_published:
                sql += " AND published_at IS NULL"
            sql += " ORDER BY rowid ASC"
            rows = conn.execute(sql, (account_id,)).fetchall()
            now_utc = to_utc_iso(acct["clock_at"])
            dispatched: List[str] = []
            for r in rows:
                msg = json.loads(r["payload_json"])
                consumer(msg)
                conn.execute(
                    "UPDATE outbox SET published_at = COALESCE(published_at, ?), delivery_count = delivery_count + 1 WHERE outbox_id = ?",
                    (now_utc, r["outbox_id"]),
                )
                dispatched.append(r["event_id"])
            return {"dispatched_count": len(dispatched), "event_ids": dispatched}

    def replay_account_from_events(self, token: str, account_id: str) -> Dict[str, Any]:
        """
        Deterministically rebuild full account financial state strictly from `domain_events` (`seq=1..N`)
        and verify exact parity with live projection (`T026`)!
        """
        with self._read_conn() as conn:
            sess = self._authenticate_tx(conn, token)
            acct = self._authorize_account_tx(conn, sess, account_id)
            events = conn.execute(
                "SELECT * FROM domain_events WHERE account_id = ? ORDER BY seq ASC",
                (account_id,),
            ).fetchall()
            fills_by_id = {
                r["fill_id"]: dict(r)
                for r in conn.execute(
                    "SELECT fill_id, qty, exec_price_fen FROM fills WHERE account_id = ?",
                    (account_id,),
                ).fetchall()
            }
            live = self._compute_snapshot_tx(conn, account_id)

        # Pure in-memory replay state
        demand_cash = 0
        reserve_included = 0
        reserve_separate = 0
        term_deposits: Dict[str, int] = {}
        positions: Dict[str, Dict[str, Any]] = {}
        receivables: Dict[str, Dict[str, Any]] = {}
        bills: Dict[str, Dict[str, Any]] = {}
        last_seq = 0
        account_version = 1

        for r in events:
            seq = int(r["seq"])
            assert seq == last_seq + 1, f"Non-contiguous seq: expected {last_seq + 1}, got {seq}"
            last_seq = seq
            account_version = int(r["account_version"])
            etype = r["event_type"]
            p = json.loads(r["payload_json"])

            if etype == "ACCOUNT_INITIALIZED":
                for b in p["buckets"]:
                    if b["kind"] == "DEMAND_CASH":
                        demand_cash += int(b["settled_fen"])
                        reserve_included += int(b.get("reserve_included_fen", 0))
                    elif b["kind"] == "RESERVE_SEPARATE":
                        reserve_separate += int(b["settled_fen"])
                    elif b["kind"] == "TERM_DEPOSIT":
                        term_deposits[b["bucket_id"]] = int(b["settled_fen"])
                for pos in p["positions"]:
                    positions[pos["asset_id"]] = {
                        "asset_id": pos["asset_id"],
                        "qty": Decimal(pos["qty"]),
                        "unit_price_fen": int(pos["unit_price_fen"]),
                        "market_value_fen": int(pos["market_value_fen"]),
                    }
            elif etype == "CASH_ADJUSTED":
                demand_cash += int(p["delta_fen"])
            elif etype == "FACT_RECORDED" and p.get("key") == "emergency_reserve" and isinstance(p.get("value"), dict):
                amt = int(p["value"]["amount_fen"])
                if p["value"].get("included_in_cash", True):
                    reserve_included = amt
                    reserve_separate = 0
                else:
                    reserve_included = 0
                    reserve_separate = amt
            elif etype == "MARKET_REVALUED":
                pos = positions[p["asset_id"]]
                pos["market_value_fen"] = int(p["new_market_value_fen"])
                pos["unit_price_fen"] = int(p["new_unit_price_fen"])
            elif etype == "DEPOSIT_MATURED":
                bid = p["bucket_id"]
                amt = int(p["amount_fen"])
                term_deposits[bid] = max(0, term_deposits.get(bid, 0) - amt)
                demand_cash += amt
            elif etype == "FILL_POSTED":
                aid = p["asset_id"]
                fg = int(p["gross_fen"])
                side = p.get("side", "SELL")
                if side == "BUY":
                    cur_pos = positions.get(aid)
                    f_row = fills_by_id.get(p["fill_id"])
                    if cur_pos is None:
                        up = int(f_row["exec_price_fen"]) if f_row else 100
                        fq = Decimal(f_row["qty"]) if f_row else (Decimal(fg) / Decimal(up)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                        positions[aid] = {"asset_id": aid, "qty": fq, "unit_price_fen": up, "market_value_fen": fg}
                    else:
                        up = int(f_row["exec_price_fen"]) if f_row else int(cur_pos["unit_price_fen"])
                        fq = Decimal(f_row["qty"]) if f_row else (Decimal(fg) / Decimal(up)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                        cur_pos["qty"] = cur_pos["qty"] + fq
                        cur_pos["unit_price_fen"] = up
                        cur_pos["market_value_fen"] += fg
                    receivables[p["settlement_id"]] = {
                        "settlement_id": p["settlement_id"],
                        "net_fen": int(p["net_fen"]),
                        "direction": "PAYABLE",
                        "status": "PENDING",
                    }
                else:
                    pos = positions[aid]
                    up = int(pos["unit_price_fen"])
                    f_row = fills_by_id.get(p["fill_id"])
                    fq = Decimal(f_row["qty"]) if f_row else (Decimal(fg) / Decimal(up)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                    pos["qty"] = max(Decimal("0"), pos["qty"] - fq)
                    pos["market_value_fen"] = max(0, pos["market_value_fen"] - fg)
                    receivables[p["settlement_id"]] = {
                        "settlement_id": p["settlement_id"],
                        "net_fen": int(p["net_fen"]),
                        "direction": "RECEIVABLE",
                        "status": "PENDING",
                    }
            elif etype == "SETTLEMENT_POSTED":
                sid = p["settlement_id"]
                net = int(p["net_fen"])
                receivables[sid]["status"] = "SETTLED"
                if receivables[sid].get("direction") == "PAYABLE":
                    demand_cash -= net
                else:
                    demand_cash += net
            elif etype == "STATEMENT_IMPORTED":
                demand_cash += int(p.get("net_cash_delta_fen", 0))
            elif etype == "IMPORT_RECORD_CORRECTED":
                demand_cash += int(p.get("cash_delta_fen", 0))
            elif etype == "PAYMENT_REVERSED":
                bl = bills[p["bill_id"]]
                rev = int(p["reversed_fen"])
                is_late = bool(p.get("late", False))
                demand_cash += rev
                bl["outstanding_fen"] += rev
                if is_late:
                    bl["late_paid_fen"] = max(0, bl["late_paid_fen"] - rev)
                else:
                    bl["paid_on_time_fen"] = max(0, bl["paid_on_time_fen"] - rev)
                bl["charge_state"] = "OVERDUE" if bl["late_paid_fen"] == 0 and bl["outstanding_fen"] > 0 else ("PARTLY_CURED" if bl["outstanding_fen"] > 0 else bl["charge_state"])
                if not is_late:
                    bl["original_due_shortfall_fen"] = max(bl["original_due_shortfall_fen"], bl["outstanding_fen"])
            elif etype == "BILL_CREATED":
                amt = int(p["amount_fen"])
                bills[p["bill_id"]] = {
                    "bill_id": p["bill_id"],
                    "amount_fen": amt,
                    "charge_state": "PLANNED",
                    "paid_on_time_fen": 0,
                    "late_paid_fen": 0,
                    "outstanding_fen": amt,
                    "original_due_shortfall_fen": 0,
                    "priority": int(p.get("priority", 1)),
                    "due_at": p["due_at"],
                }
            elif etype == "BILL_UPDATED":
                bl = bills[p["bill_id"]]
                bl["amount_fen"] = int(p["amount_fen"])
                bl["outstanding_fen"] = int(p["outstanding_fen"])
                bl["due_at"] = p["due_at"]
            elif etype == "BILL_DUE":
                bl = bills[p["bill_id"]]
                bl["charge_state"] = "DUE"
            elif etype == "BILL_MARKED_OVERDUE":
                bl = bills[p["bill_id"]]
                bl["charge_state"] = "OVERDUE"
                bl["original_due_shortfall_fen"] = int(p["original_due_shortfall_fen"])
            elif etype == "PAYMENT_POSTED":
                bl = bills[p["bill_id"]]
                paid = int(p["paid_fen"])
                is_late = bool(p["late"])
                demand_cash -= paid
                bl["outstanding_fen"] -= paid
                if is_late:
                    bl["late_paid_fen"] += paid
                else:
                    bl["paid_on_time_fen"] += paid
                if bl["charge_state"] == "DUE":
                    if bl["outstanding_fen"] == 0 and not is_late:
                        bl["charge_state"] = "PAID_ON_TIME"
                    else:
                        bl["charge_state"] = "OVERDUE" if bl["outstanding_fen"] > 0 else "CURED"
                        if bl["original_due_shortfall_fen"] == 0 and bl["outstanding_fen"] > 0:
                            bl["original_due_shortfall_fen"] = bl["outstanding_fen"]
                else:
                    bl["charge_state"] = "CURED" if bl["outstanding_fen"] == 0 else "PARTLY_CURED"

        td_locked = sum(v for v in term_deposits.values() if v > 0)
        in_transit = sum(
            r["net_fen"] for r in receivables.values()
            if r["status"] != "SETTLED" and r.get("direction", "RECEIVABLE") == "RECEIVABLE"
        )
        trade_payables = sum(
            r["net_fen"] for r in receivables.values()
            if r["status"] != "SETTLED" and r.get("direction", "RECEIVABLE") == "PAYABLE"
        )
        fund_mv = sum(p["market_value_fen"] for p in positions.values())
        liab = sum(
            b["outstanding_fen"] for b in bills.values() if b["charge_state"] in ("DUE", "OVERDUE", "PARTLY_CURED")
        ) + trade_payables
        net_worth = demand_cash + reserve_separate + td_locked + in_transit + fund_mv - liab

        replayed_bills = sorted(bills.values(), key=lambda b: (b["priority"], b["due_at"], b["bill_id"]))
        replayed_pos = sorted(positions.values(), key=lambda p: p["asset_id"])
        replayed_rec = sorted(receivables.values(), key=lambda r: r["settlement_id"])

        # Note: in replay, DELAYED vs PENDING both represent unpaid in-transit; normalize for digest check
        replayed_digest = sha256_hex(
            {
                "account_version": account_version,
                "last_seq": last_seq,
                "demand_cash_fen": demand_cash,
                "reserve_included_fen": reserve_included,
                "reserve_separate_fen": reserve_separate,
                "term_deposit_locked_fen": td_locked,
                "in_transit_receivable_fen": in_transit,
                "fund_market_value_fen": fund_mv,
                "recognized_liabilities_fen": liab,
                "net_worth_fen": net_worth,
                "bills_summary": [
                    (
                        b["bill_id"],
                        b["amount_fen"],
                        b["charge_state"],
                        b["paid_on_time_fen"],
                        b["late_paid_fen"],
                        b["outstanding_fen"],
                        b["original_due_shortfall_fen"],
                    )
                    for b in replayed_bills
                ],
                "positions_summary": [
                    (p["asset_id"], dec_str(p["qty"]), p["market_value_fen"]) for p in replayed_pos
                ],
                "receivables_summary": [
                    (r["settlement_id"], r["net_fen"], "SETTLED" if r["status"] == "SETTLED" else "IN_TRANSIT")
                    for r in replayed_rec
                ],
            }
        )
        live_digest_norm = sha256_hex(
            {
                "account_version": live["account_version"],
                "last_seq": live["last_seq"],
                "demand_cash_fen": live["demand_cash_fen"],
                "reserve_included_fen": live["reserve_included_fen"],
                "reserve_separate_fen": live["reserve_separate_fen"],
                "term_deposit_locked_fen": live["term_deposit_locked_fen"],
                "in_transit_receivable_fen": live["in_transit_receivable_fen"],
                "fund_market_value_fen": live["fund_market_value_fen"],
                "recognized_liabilities_fen": live["recognized_liabilities_fen"],
                "net_worth_fen": live["net_worth_fen"],
                "bills_summary": [
                    (
                        b["bill_id"],
                        b["amount_fen"],
                        b["charge_state"],
                        b["paid_on_time_fen"],
                        b["late_paid_fen"],
                        b["outstanding_fen"],
                        b["original_due_shortfall_fen"],
                    )
                    for b in live["bills"]
                ],
                "positions_summary": [
                    (p["asset_id"], p["qty"], p["market_value_fen"]) for p in live["positions"]
                ],
                "receivables_summary": [
                    (r["settlement_id"], r["net_fen"], "SETTLED" if r["status"] == "SETTLED" else "IN_TRANSIT")
                    for r in live["receivables"]
                ],
            }
        )
        return {
            "account_id": account_id,
            "events_replayed": len(events),
            "last_seq": last_seq,
            "account_version": account_version,
            "replayed_net_worth_fen": net_worth,
            "live_net_worth_fen": live["net_worth_fen"],
            "replayed_demand_cash_fen": demand_cash,
            "live_demand_cash_fen": live["demand_cash_fen"],
            "replayed_digest": replayed_digest,
            "live_digest": live_digest_norm,
            "exact_match": replayed_digest == live_digest_norm,
            "journal_balanced": live["journal_balanced"],
        }


# Default singleton accessor (overridable in tests so production DB is never dirtied)
_DEFAULT_LEDGER: Optional[HouseholdLedger] = None


def get_default_ledger() -> HouseholdLedger:
    global _DEFAULT_LEDGER
    if _DEFAULT_LEDGER is None:
        _DEFAULT_LEDGER = HouseholdLedger(DEFAULT_LEDGER_DB_PATH)
    return _DEFAULT_LEDGER


def set_default_ledger(ledger: Optional[HouseholdLedger]) -> None:
    global _DEFAULT_LEDGER
    _DEFAULT_LEDGER = ledger
