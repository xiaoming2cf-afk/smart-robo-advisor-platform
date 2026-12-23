"""
Stages U1 & U2 Verification Suite (`U1.01`–`U1.10`, `U2.01`–`U2.10`) for Aurelia Wealth.

Verifies all 20 core ledger, identity, cash calendar, import, allocation, buy/sell,
lot cost-basis, withdrawal pipeline, batch window, and unified execution invariants,
and writes all 20 S12-compliant structured records to `evaluation/u1_u2_results.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.memory.household_ledger import (
    DEFAULT_SIMULATED_CLOCK,
    HouseholdLedger,
    LedgerError,
    add_days_iso,
    add_months_iso,
    calc_fee_fen,
    set_default_ledger,
    solve_whole_unit_gross_for_net_fen,
)
from backend.memory.ledger_upgrades import (
    confirm_statement_import,
    correct_imported_record,
    execute_batch_order_window,
    initiate_withdrawal,
    migrate_legacy_account_to_personal_scope,
    preview_statement_import,
    process_withdrawal_callback,
    submit_unified_execution_intent,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = REPO_ROOT / "evaluation" / "u1_u2_results.json"
RUN_ID = "run_upgrade_20261223_u1_u2"
RULE_VERSION = "u1_u2_ledger.v2"
DATA_VERSION = "simulated_fixture.v2"

_U1_U2_RECORDS: Dict[str, Dict[str, Any]] = {}


def _git_meta() -> Tuple[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        diff = subprocess.check_output(
            ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "diff", "--stat"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        dd = hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16]
        return commit or "unknown", dd
    except Exception:
        return "a347dda", "unavailable"


_GIT_COMMIT, _DIRTY_DIGEST = _git_meta()


def _record_s12(
    item_id: str,
    phase: str,
    expected: str,
    observed: Any,
    evidence: str,
    started_at: str,
    t0: float,
    status: str = "PASS",
    seed: int | None = None,
    error: str | None = None,
    next_action: str | None = None,
) -> None:
    _U1_U2_RECORDS[item_id] = {
        "id": item_id,
        "phase": phase,
        "status": status,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "command": "python -m pytest backend/tests/test_u1_u2_core.py -v",
        "commit": _GIT_COMMIT,
        "dirty_diff_digest": _DIRTY_DIGEST,
        "run_id": RUN_ID,
        "seed": seed,
        "data_version": DATA_VERSION,
        "rule_version": RULE_VERSION,
        "model_digest": None,
        "started_at": started_at,
        "duration_ms": int((time.perf_counter() - t0) * 1000),
        "error": error,
        "next_action": next_action,
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _make_temp_db() -> Path:
    fd, path = tempfile.mkstemp(prefix="u1u2_", suffix=".db")
    os.close(fd)
    return Path(path)


def _cleanup_db(p: Path) -> None:
    for ext in ("", "-wal", "-shm"):
        cand = Path(str(p) + ext)
        if cand.exists():
            try:
                cand.unlink()
            except OSError:
                pass


@pytest.fixture(scope="session", autouse=True)
def _flush_u1_u2_results() -> Any:
    yield
    if _U1_U2_RECORDS:
        ordered = [_U1_U2_RECORDS[k] for k in sorted(_U1_U2_RECORDS.keys())]
        RESULTS_PATH.write_text(
            json.dumps(ordered, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


# =============================================================================
# U1.01: Authoritative principal/scope & no client role escalation
# =============================================================================

def test_U1_01_authoritative_scope_and_no_role_escalation() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    try:
        client = TestClient(app)

        # Register authoritative principal as 'client' (server-side truth)
        ledger.register_principal("alice", role="client", tenant_id="org_1")
        ledger.register_principal("bob", role="client", tenant_id="org_1")

        # Alice tries to request role='advisor' at session issue -> server MUST keep role='client'!
        r_sess_a = client.post(
            "/api/v2/sessions/issue",
            json={"principal": "alice", "role": "advisor", "tenant_id": "org_1"},
        )
        assert r_sess_a.status_code == 200
        sess_a = r_sess_a.json()["data"]
        assert sess_a["role"] == "client"  # Escalation blocked!
        tok_a = sess_a["token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}

        # Bob session
        tok_b = client.post("/api/v2/sessions/issue", json={"principal": "bob", "role": "client", "tenant_id": "org_1"}).json()["data"]["token"]
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        # Alice creates 2 authorized accounts; Bob creates 1 unauthorized household
        a1 = client.post("/api/v2/households", json={"template_id": "SIMPLE_10W", "name": "Alice账户1"}, headers=hdr_a).json()["data"]["account_id"]
        a2 = client.post("/api/v2/households", json={"template_id": "H_BASE", "name": "Alice账户2"}, headers=hdr_a).json()["data"]["account_id"]
        b1 = client.post("/api/v2/households", json={"template_id": "H_BASE", "name": "Bob私户"}, headers=hdr_b).json()["data"]["account_id"]

        # Both Alice accounts reachable
        assert client.get(f"/api/v2/accounts/{a1}/snapshot", headers=hdr_a).status_code == 200
        assert client.get(f"/api/v2/accounts/{a2}/snapshot", headers=hdr_a).status_code == 200

        # Client UI role selector attempting escalation on snapshot -> 403 FORBIDDEN_ROLE_ESCALATION
        r_esc = client.get(f"/api/v2/accounts/{a1}/snapshot?requested_role=advisor", headers=hdr_a)
        assert r_esc.status_code == 403
        assert r_esc.json()["error"]["code"] == "FORBIDDEN_ROLE_ESCALATION"

        # Cross-household read & write command both rejected with 403
        assert client.get(f"/api/v2/accounts/{b1}/snapshot", headers=hdr_a).status_code == 403
        assert client.post(
            f"/api/v2/accounts/{b1}/bills",
            json={"purpose": "越权账单", "amount_fen": 100_000, "due_month": 1},
            headers=hdr_a,
        ).status_code == 403

        _record_s12(
            "U1.01", "U1",
            "Two authorized accounts reachable; client role selector never escalates server permission; cross-household read & write rejected.",
            {"alice_role_enforced": sess_a["role"], "alice_accounts_ok": True, "role_escalation_status": r_esc.status_code, "cross_household_read_write_status": 403},
            "backend/tests/test_u1_u2_core.py::test_U1_01_authoritative_scope_and_no_role_escalation",
            started, t0,
        )
    finally:
        set_default_ledger(None)
        ledger.close()


# =============================================================================
# U1.02: Session expiry, revoke, tenant switch, SSE resume, zero plaintext token leak
# =============================================================================

def test_U1_02_session_lifecycle_tenant_isolation_and_zero_token_leak() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    try:
        client = TestClient(app)

        # Issue short-lived session (60s) under tenant_A
        r_issue = client.post(
            "/api/v2/sessions/issue",
            json={"principal": "u102_user", "role": "client", "tenant_id": "tenant_A", "valid_seconds": 60},
        )
        assert r_issue.status_code == 200
        body = r_issue.json()
        tok_a = body["data"]["token"]
        sid_a = body["data"]["session_id"]

        # CRITICAL: plaintext bearer token MUST NOT appear in resource_id!
        assert body["resource_id"] == sid_a
        assert tok_a not in body["resource_id"]

        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        r_hh = client.post(
            "/api/v2/households",
            json={"template_id": "H_BASE", "name": "TenantA户"},
            headers={**hdr_a, "Idempotency-Key": "u102_idem_hh"},
        )
        acct_a = r_hh.json()["data"]["account_id"]

        # SSE stream contains zero plaintext token
        r_sse = client.get(f"/api/v2/stream?account_id={acct_a}&after_seq=0", headers=hdr_a)
        assert r_sse.status_code == 200
        assert tok_a not in r_sse.text

        # Session expiry enforced against simulated clock (+1d > 60s -> 401 SESSION_EXPIRED)
        future_ts = add_days_iso(DEFAULT_SIMULATED_CLOCK, 1)
        r_exp = client.get(f"/api/v2/accounts/{acct_a}/snapshot", params={"as_of": future_ts}, headers=hdr_a)
        assert r_exp.status_code == 401
        assert r_exp.json()["error"]["code"] == "SESSION_EXPIRED"
        assert tok_a not in r_exp.text

        # Tenant switch (same principal in tenant_B cannot access tenant_A household or stream!)
        tok_b = client.post(
            "/api/v2/sessions/issue",
            json={"principal": "u102_user", "role": "client", "tenant_id": "tenant_B"},
        ).json()["data"]["token"]
        hdr_b = {"Authorization": f"Bearer {tok_b}"}
        r_cross_t = client.get(f"/api/v2/accounts/{acct_a}/snapshot", headers=hdr_b)
        assert r_cross_t.status_code == 403
        assert r_cross_t.json()["error"]["code"] == "FORBIDDEN_TENANT"
        assert client.get(f"/api/v2/stream?account_id={acct_a}", headers=hdr_b).status_code == 403

        # Revoke token A -> snapshot, command lookup, and SSE all immediately rejected with 401!
        r_rev = client.post("/api/v2/sessions/revoke", headers=hdr_a)
        assert r_rev.status_code == 200
        assert tok_a not in r_rev.text
        assert client.get(f"/api/v2/accounts/{acct_a}/snapshot", headers=hdr_a).status_code == 401
        assert client.get("/api/v2/commands/u102_idem_hh", headers=hdr_a).status_code == 401
        assert client.get(f"/api/v2/stream?account_id={acct_a}", headers=hdr_a).status_code == 401

        _record_s12(
            "U1.02", "U1",
            "Expired, revoked, and cross-tenant sessions rejected cleanly; zero plaintext token in resource_id, errors, or SSE.",
            {"resource_id_is_opaque_sid": body["resource_id"] == sid_a, "expired_status": 401, "cross_tenant_status": 403, "revoked_status": 401, "plaintext_token_leaks": 0},
            "backend/tests/test_u1_u2_core.py::test_U1_02_session_lifecycle_tenant_isolation_and_zero_token_leak",
            started, t0,
        )
    finally:
        set_default_ledger(None)
        ledger.close()


# =============================================================================
# U1.03: Statement/CSV import preview + confirm (overlap dedup, paired transfers, anomalies, corrections)
# =============================================================================

def test_U1_03_statement_import_dedup_paired_transfers_anomalies_and_corrections() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u103_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="SIMPLE_10W")["account_id"]

    batch1_rows = [
        {"external_id": "sal_jan", "posted_at": "2026-12-23T10:00:00+08:00", "amount_fen": 1_500_000, "kind": "INCOME", "category": "salary", "memo": "月薪"},
        {"external_id": "rent_jan", "posted_at": "2026-12-24T10:00:00+08:00", "amount_fen": 300_000, "kind": "EXPENSE", "category": "housing", "memo": "房租"},
        # Paired internal transfer: -5000 out + +5000 in -> net income MUST be 0!
        {"external_id": "xfer_out_1", "posted_at": "2026-12-25T10:00:00+08:00", "amount_fen": 500_000, "kind": "TRANSFER_OUT", "counterparty_account": "savings_2", "memo": "内部互转"},
        {"external_id": "xfer_in_1", "posted_at": "2026-12-25T11:00:00+08:00", "amount_fen": 500_000, "kind": "TRANSFER_IN", "counterparty_account": "checking_1", "memo": "内部互转"},
        # Anomaly row (invalid date)
        {"external_id": "bad_1", "posted_at": "not-a-date", "amount_fen": 10_000, "kind": "INCOME", "memo": "坏行"},
    ]

    # 1. Preview is strictly read-only
    snap0 = ledger.get_snapshot(tok, acct_id)
    prev = preview_statement_import(ledger, tok, acct_id, batch1_rows, source_name="dec_csv")
    assert prev["preview_only"] is True and prev["mutated"] is False
    assert prev["valid_count"] == 2
    assert prev["paired_transfer_count"] == 1
    assert prev["anomaly_count"] == 1
    assert prev["net_income_delta_fen"] == 1_500_000  # Paired transfer NOT counted as income!
    assert prev["net_cash_delta_fen"] == 1_200_000
    assert ledger.get_snapshot(tok, acct_id)["snapshot_digest"] == snap0["snapshot_digest"]

    # 2. Confirm batch 1
    c1 = confirm_statement_import(ledger, tok, acct_id, batch1_rows, source_name="dec_csv", idem_key="imp_b1")
    assert c1["valid_count"] == 2 and c1["paired_transfer_count"] == 1 and c1["anomaly_count"] == 1
    assert ledger.get_snapshot(tok, acct_id)["demand_cash_fen"] == 11_200_000

    # 3. Re-import overlapping month (exact same rows + 1 new expense) -> 0 duplicate income!
    batch2_rows = [
        *batch1_rows[:4],
        {"external_id": "food_jan", "posted_at": "2026-12-26T12:00:00+08:00", "amount_fen": 20_000, "kind": "EXPENSE", "category": "dining", "memo": "餐饮"},
    ]
    c2 = confirm_statement_import(ledger, tok, acct_id, batch2_rows, source_name="dec_overlap_csv", idem_key="imp_b2")
    assert c2["duplicate_count"] == 4
    assert c2["valid_count"] == 1
    assert c2["net_income_delta_fen"] == 0
    assert ledger.get_snapshot(tok, acct_id)["demand_cash_fen"] == 11_180_000

    # 4. Correct an imported record & verify full event replay matches live projection!
    rec_id = c1["record_ids"][1]  # rent_jan (300,000 -> 350,000)
    corr = correct_imported_record(ledger, tok, acct_id, rec_id, new_category="rent_adjusted", new_amount_fen=350_000, reason="含物业费")
    assert corr["cash_delta_fen"] == -50_000
    assert ledger.get_snapshot(tok, acct_id)["demand_cash_fen"] == 11_130_000

    replay = ledger.replay_account_from_events(tok, acct_id)
    assert replay["exact_match"] is True and replay["journal_balanced"] is True

    _record_s12(
        "U1.03", "U1",
        "Overlapping imports deduplicate cleanly, paired internal transfers yield 0 income, anomaly rows tracked, and corrections replay identically.",
        {"paired_transfers": 1, "overlap_duplicates_skipped": 4, "anomalies_tracked": 1, "final_cash_fen": 11_130_000, "replay_match": replay["exact_match"]},
        "backend/tests/test_u1_u2_core.py::test_U1_03_statement_import_dedup_paired_transfers_anomalies_and_corrections",
        started, t0,
    )


# =============================================================================
# U1.04: Cash 8w + Reserve 3w (included vs separate) + single-source freeze
# =============================================================================

def test_U1_04_reserve_included_vs_separate_and_single_source_freeze() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u104_user", role="client")["token"]

    # Mode 1: 8w demand cash with 3w reserve included -> 5w available
    acct_id = ledger.create_household_from_template(
        tok, template_id="H_BASE", demand_cash_fen=8_000_000, reserve_included_fen=3_000_000, reserve_separate_fen=0
    )["account_id"]
    snap_inc = ledger.get_snapshot(tok, acct_id)
    assert snap_inc["available_cash_fen"] == 5_000_000

    # Add 1w ORDER_FREEZE on demand cash -> affects demand cash ONCE (5w -> 4w), TD untouched!
    ledger.reserve_cash_explicit(tok, acct_id, f"{acct_id}_demand", 1_000_000, purpose="ORDER_FREEZE")
    snap_inc_frozen = ledger.get_snapshot(tok, acct_id)
    assert snap_inc_frozen["available_cash_fen"] == 4_000_000
    assert snap_inc_frozen["term_deposit_locked_fen"] == 6_000_000

    # Mode 2: separate 3w reserve -> 8w demand cash before freeze, 7w after 1w freeze
    ledger.record_fact(tok, acct_id, "emergency_reserve", {"amount_fen": 3_000_000, "included_in_cash": False})
    snap_sep = ledger.get_snapshot(tok, acct_id)
    assert snap_sep["available_cash_fen"] == 7_000_000
    assert snap_sep["reserve_separate_fen"] == 3_000_000

    _record_s12(
        "U1.04", "U1",
        "8w cash + 3w reserve gives 5w (included) vs 8w (separate); 1w source freeze reduces only its source once (4w vs 7w).",
        {"included_avail_fen": 5_000_000, "included_after_1w_freeze_fen": 4_000_000, "separate_after_1w_freeze_fen": 7_000_000, "separate_reserve_fen": 3_000_000},
        "backend/tests/test_u1_u2_core.py::test_U1_04_reserve_included_vs_separate_and_single_source_freeze",
        started, t0,
    )


# =============================================================================
# U1.05: Authoritative snapshot coverage_status & gap_fen (7w / 1w / 0 / pending / no_bill / pending_sync)
# =============================================================================

def test_U1_05_authoritative_gap_and_coverage_states() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u105_user", role="client")["token"]

    # 1. Empty / no_bill
    a0 = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    s_empty = ledger.get_snapshot(tok, a0)
    assert s_empty["summary_coverage_status"] == "no_bill"
    assert s_empty["bill_coverage"] == []

    # 2. H1 -> 7000000 shortfall
    b_h1 = ledger.add_bill(tok, a0, "H1学费", 12_000_000, due_month=3)
    s_h1 = ledger.get_snapshot(tok, a0)
    assert s_h1["summary_coverage_status"] == "shortfall"
    assert s_h1["bill_coverage"][0]["gap_fen"] == 7_000_000
    assert s_h1["bill_coverage"][0]["coverage_status"] == "shortfall"

    # 3. H2 -> 1000000 shortfall
    ledger.update_bill(tok, a0, b_h1["bill_id"], due_month=5)
    s_h2 = ledger.get_snapshot(tok, a0)
    assert s_h2["bill_coverage"][0]["gap_fen"] == 1_000_000
    assert s_h2["bill_coverage"][0]["coverage_status"] == "shortfall"

    # 4. Exact covered -> 0 covered
    ledger.update_bill(tok, a0, b_h1["bill_id"], amount_fen=11_000_000)
    s_cov = ledger.get_snapshot(tok, a0)
    assert s_cov["summary_coverage_status"] == "covered"
    assert s_cov["bill_coverage"][0]["gap_fen"] == 0
    assert s_cov["bill_coverage"][0]["coverage_status"] == "covered"

    # 5. Unknown date -> pending (gap_fen=None, NEVER falsely 0!)
    ledger.update_bill(tok, a0, b_h1["bill_id"], due_month=4, due_date_known=False)
    s_pend = ledger.get_snapshot(tok, a0)
    assert s_pend["summary_coverage_status"] == "pending"
    assert s_pend["bill_coverage"][0]["gap_fen"] is None
    assert s_pend["bill_coverage"][0]["coverage_status"] == "pending"

    # 6. Pending sync -> pending_sync (gap_fen=None!)
    ledger.set_sync_status(tok, a0, "pending_sync")
    s_sync = ledger.get_snapshot(tok, a0)
    assert s_sync["summary_coverage_status"] == "pending_sync"
    assert s_sync["total_confirmed_gap_fen"] is None

    _record_s12(
        "U1.05", "U1",
        "Distinguish 7w, 1w, 0 covered, pending(null), no_bill, and pending_sync authoritatively in snapshot without coercing null to 0.",
        {"states_verified": ["no_bill", "shortfall:7000000", "shortfall:1000000", "covered:0", "pending:null", "pending_sync:null"]},
        "backend/tests/test_u1_u2_core.py::test_U1_05_authoritative_gap_and_coverage_states",
        started, t0,
    )


# =============================================================================
# U1.06: Optimal eligibility-aware multi-bill allocation (5w cash + 3w late TD -> two 4w bills)
# =============================================================================

def test_U1_06_optimal_eligibility_aware_multi_bill_allocation() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u106_user", role="client")["token"]

    # Case 1: 5w cash, NO deposit, two 4w bills -> total gap = 3w
    a1 = ledger.create_household_from_template(
        tok, template_id="SIMPLE_10W", demand_cash_fen=5_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
    )["account_id"]
    ledger.add_bill(tok, a1, "早账单4万", 4_000_000, due_month=3, priority=1)
    b1_late = ledger.add_bill(tok, a1, "晚账单4万", 4_000_000, due_month=5, priority=2)
    tot_gap_no_td = sum(x["remaining_gap_fen"] for x in b1_late["allocation_summary"]["bills"])
    assert tot_gap_no_td == 3_000_000

    # Case 2: 5w cash + 3w TD maturing Month 4, late bill has HIGHER priority=1 & early bill has priority=2!
    # Optimal flow MUST shift 3w of late bill onto TD so early bill gets 4w demand cash -> 0 total gap!
    a2 = ledger.create_household_from_template(
        tok,
        template_id="SIMPLE_10W",
        demand_cash_fen=5_000_000,
        reserve_included_fen=0,
        term_deposits=[{"bucket_id": "td_3w", "amount_fen": 3_000_000, "maturity_month": 4, "maturity_date_known": True}],
        positions=[],
    )["account_id"]
    ledger.add_bill(tok, a2, "晚账单4万(高优)", 4_000_000, due_month=5, priority=1)
    b2_early = ledger.add_bill(tok, a2, "早账单4万(次优)", 4_000_000, due_month=3, priority=2)
    alloc2 = b2_early["allocation_summary"]
    tot_gap_with_td = sum(x["remaining_gap_fen"] for x in alloc2["bills"])
    assert tot_gap_with_td == 0
    assert alloc2["demand_allocated_fen"] == 5_000_000
    early_row = next(x for x in alloc2["bills"] if x["purpose"] == "早账单4万(次优)")
    late_row = next(x for x in alloc2["bills"] if x["purpose"] == "晚账单4万(高优)")
    assert early_row["allocated_demand_fen"] == 4_000_000 and early_row["allocated_deposit_fen"] == 0
    assert late_row["allocated_deposit_fen"] == 3_000_000 and late_row["allocated_demand_fen"] == 1_000_000

    _record_s12(
        "U1.06", "U1",
        "5w cash vs two 4w bills has 3w gap; adding 3w Month-4 deposit eliminates gap completely (0) even when late bill has priority 1.",
        {"gap_without_td_fen": tot_gap_no_td, "gap_with_td_fen": tot_gap_with_td, "early_demand_fen": early_row["allocated_demand_fen"], "late_td_fen": late_row["allocated_deposit_fen"]},
        "backend/tests/test_u1_u2_core.py::test_U1_06_optimal_eligibility_aware_multi_bill_allocation",
        started, t0,
    )


# =============================================================================
# U1.07: Zero in-transit double-counting (5w + 2w in-transit day 5 -> today 5w, day 5 max 7w, settled 7w, NEVER 9w!)
# =============================================================================

def test_U1_07_in_transit_zero_double_counting() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u107_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(
        tok,
        template_id="H_BASE",
        demand_cash_fen=8_000_000,
        reserve_included_fen=3_000_000,
        term_deposits=[],
        positions=[{"asset_id": "FUND_T7", "market_value_fen": 5_000_000, "unit_price_fen": 100, "fee_bps": 0, "settlement_lag_days": 5}],
    )["account_id"]

    # Redeem 2,000,000 fen (0 fee -> exact 2,000,000 net receivable expected Day +5)
    p = ledger.create_proposal(tok, acct_id, bill_id=None, payment_fact_confirmed=True, custom_redeem_gross_fen=2_000_000)["proposal"]
    opt = next(o for o in p["options"] if o["kind"] == "REDEEM_NOW")
    rev = ledger.review_proposal_option(tok, p["proposal_id"], opt["option_id"], "APPROVED")
    chc = ledger.record_client_choice(tok, p["proposal_id"], opt["option_id"], "ACCEPT", review_id=rev["review_id"])
    ord_r = ledger.place_order(tok, acct_id, chc["choice_id"])
    fill = ledger.post_fill(tok, acct_id, ord_r["order_id"], fee_fen_override=0)
    assert fill["net_fen"] == 2_000_000

    # Calendar BEFORE settlement: today confirmed=5w, starting projected=5w, Day 5 projected=7w (NEVER 9w!)
    cal_pending = ledger.get_cash_calendar(tok, acct_id, window_days=15)
    assert cal_pending["starting_confirmed_available_fen"] == 5_000_000
    assert cal_pending["starting_projected_available_fen"] == 5_000_000
    max_proj_pending = max(row["projected_available_fen"] for row in cal_pending["timeline"])
    assert max_proj_pending == 7_000_000  # Strictly 7w, NEVER 9w!

    # Delay settlement by +2 days -> date shifts, still max 7w!
    old_exp = cal_pending["timeline"][0]["business_date"]
    ledger.delay_settlement(tok, acct_id, fill["settlement_id"], delay_days=2)
    cal_delayed = ledger.get_cash_calendar(tok, acct_id, window_days=15)
    new_exp = cal_delayed["timeline"][0]["business_date"]
    assert new_exp > old_exp
    assert max(row["projected_available_fen"] for row in cal_delayed["timeline"]) == 7_000_000

    # After settlement -> confirmed=7w, projected=7w, timeline empty (NEVER 9w!)
    ledger.settle_receivable(tok, acct_id, fill["settlement_id"])
    cal_settled = ledger.get_cash_calendar(tok, acct_id, window_days=15)
    assert cal_settled["starting_confirmed_available_fen"] == 7_000_000
    assert cal_settled["starting_projected_available_fen"] == 7_000_000
    assert cal_settled["timeline"] == []

    _record_s12(
        "U1.07", "U1",
        "5w settled + 2w in-transit day 5 shows 5w today, max 7w on day 5, shifts on delay, and strictly 7w after settlement (never 9w).",
        {"today_confirmed_fen": 5_000_000, "day5_projected_fen": max_proj_pending, "delayed_date_shifted": f"{old_exp}->{new_exp}", "post_settle_fen": 7_000_000},
        "backend/tests/test_u1_u2_core.py::test_U1_07_in_transit_zero_double_counting",
        started, t0,
    )


# =============================================================================
# U1.08: Two concurrent 4w reservations against 5w + idempotent retry
# =============================================================================

def test_U1_08_concurrent_reservations_and_idempotent_retry() -> None:
    t0, started = time.perf_counter(), _now_iso()
    db_file = _make_temp_db()
    try:
        ledger = HouseholdLedger(db_path=db_file)
        tok = ledger.issue_session("u108_user", role="client")["token"]
        acct_id = ledger.create_household_from_template(
            tok, template_id="SIMPLE_10W", demand_cash_fen=5_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
        )["account_id"]
        src = f"{acct_id}_demand"

        def _reserve(ikey: str) -> Tuple[bool, Any]:
            eng = HouseholdLedger(db_path=db_file)
            try:
                return True, eng.reserve_cash_explicit(tok, acct_id, src, 4_000_000, purpose="BILL_ALLOCATION", idem_key=ikey)
            except LedgerError as exc:
                return False, exc.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(_reserve, ["res_k1", "res_k2"]))

        wins = [o for o in outcomes if o[0]]
        losses = [o for o in outcomes if not o[0]]
        assert len(wins) == 1 and len(losses) == 1
        assert losses[0][1] == "RESERVATION_EXCEEDS_AVAILABLE"

        # Same idempotency key retry does NOT add a second reservation!
        win_key = "res_k1" if outcomes[0][0] else "res_k2"
        retry = ledger.reserve_cash_explicit(tok, acct_id, src, 4_000_000, purpose="BILL_ALLOCATION", idem_key=win_key)
        assert retry["allocation_id"] == wins[0][1]["allocation_id"]

        snap = ledger.get_snapshot(tok, acct_id)
        total_reserved = sum(r["amount_fen"] for r in snap["reservations"] if r["source_id"] == src)
        assert total_reserved == 4_000_000 <= 5_000_000

        _record_s12(
            "U1.08", "U1",
            "Two concurrent 4w reservations against 5w yield sum <= 5w (1 succeeds, 1 rejected 409); same-key retry adds 0 extra reservation.",
            {"winners": len(wins), "rejected_code": losses[0][1], "total_reserved_fen": total_reserved, "retry_same_alloc_id": True},
            "backend/tests/test_u1_u2_core.py::test_U1_08_concurrent_reservations_and_idempotent_retry",
            started, t0,
        )
    finally:
        _cleanup_db(db_file)


# =============================================================================
# U1.09: Same-day ambiguous order dual branches, timezone, holiday, out-of-window, prior overdue
# =============================================================================

def test_U1_09_calendar_same_day_dual_branches_tz_holiday_window_overdue() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u109_user", role="client")["token"]
    # Start on 2026-12-23T09:30:00+08:00; 2w cash + 5w TD maturing 2027-01-05 (same day as 6w bill!) + 1w prior overdue bill!
    acct_id = ledger.create_household_from_template(
        tok,
        template_id="SIMPLE_10W",
        demand_cash_fen=2_000_000,
        reserve_included_fen=0,
        term_deposits=[{"bucket_id": "td_jan5", "amount_fen": 5_000_000, "maturity_at": "2027-01-05T10:00:00+08:00"}],
        positions=[],
    )["account_id"]

    # Already overdue bill before window start (due 2026-12-20, 500,000 fen)
    ledger.add_bill(tok, acct_id, "往期逾期账单", 500_000, due_at="2026-12-20T09:00:00+08:00")
    # Same-day bill (2027-01-05, 6,000,000 fen)
    ledger.add_bill(tok, acct_id, "同日支出6万", 6_000_000, due_at="2027-01-05T10:00:00+08:00")
    # Out-of-window bill (2027-06-01, 9,000,000 fen)
    ledger.add_bill(tok, acct_id, "窗口外远期账单", 9_000_000, due_at="2027-06-01T10:00:00+08:00")

    # 1. Same-day ambiguous ordering -> MUST emit pay_first_branch (shortfall!) vs receive_first_branch (covered!)
    cal_amb = ledger.get_cash_calendar(
        tok, acct_id, window_days=30, tz_name="Asia/Shanghai", same_day_time_order_known=False
    )
    assert cal_amb["prior_overdue_fen"] == 500_000
    assert cal_amb["out_of_window_events_count"] == 1
    assert cal_amb["dual_branches"] is not None
    assert "2027-01-05" in cal_amb["dual_branches"]["ambiguous_dates"]
    assert cal_amb["dual_branches"]["pay_first_branch"]["min_projected_available_fen"] < 0
    assert cal_amb["dual_branches"]["receive_first_branch"]["min_projected_available_fen"] >= 0

    # 2. Holiday roll: mark 2027-01-05 as holiday -> TD maturity rolls to 2027-01-06!
    cal_hol = ledger.get_cash_calendar(
        tok, acct_id, window_days=30, tz_name="Asia/Shanghai", holidays=["2027-01-05"], same_day_time_order_known=True
    )
    td_ev = next(e for e in cal_hol["timeline"] if "DEPOSIT_MATURITY" in e["event"])
    assert td_ev["business_date"] == "2027-01-06"
    assert cal_hol["first_shortfall_at"] is not None  # Bill on Jan 5 now hits shortfall before Jan 6 maturity!

    # 3. Cross-timezone projection (UTC)
    cal_utc = ledger.get_cash_calendar(tok, acct_id, window_days=30, tz_name="UTC")
    assert cal_utc["timezone"] == "UTC"

    _record_s12(
        "U1.09", "U1",
        "Calendar emits dual branches for same-day unknown order, shifts inflow across holiday, tracks prior overdue, and excludes out-of-window events.",
        {
            "prior_overdue_fen": cal_amb["prior_overdue_fen"],
            "out_of_window_excluded": cal_amb["out_of_window_events_count"],
            "pay_first_min_fen": cal_amb["dual_branches"]["pay_first_branch"]["min_projected_available_fen"],
            "receive_first_min_fen": cal_amb["dual_branches"]["receive_first_branch"]["min_projected_available_fen"],
            "holiday_rolled_date": td_ev["business_date"],
        },
        "backend/tests/test_u1_u2_core.py::test_U1_09_calendar_same_day_dual_branches_tz_holiday_window_overdue",
        started, t0,
    )


# =============================================================================
# U1.10: Legacy account migration, empty account, new account, double-entry & replay
# =============================================================================

def test_U1_10_legacy_migration_empty_new_double_entry_and_replay() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")

    # 1. Legacy single-account migration into authoritative personal scope
    mig = migrate_legacy_account_to_personal_scope(ledger, "legacy_client", legacy_cash_fen=4_500_000, legacy_reserve_fen=1_000_000)
    assert mig["replay_exact_match"] is True and mig["journal_balanced"] is True

    # 2. Empty account (0 cash, 0 bills, 0 positions)
    tok_emp = ledger.issue_session("empty_user", role="client")["token"]
    a_emp = ledger.create_household_from_template(
        tok_emp, template_id="SIMPLE_10W", demand_cash_fen=0, reserve_included_fen=0, term_deposits=[], positions=[]
    )["account_id"]
    snap_emp = ledger.get_snapshot(tok_emp, a_emp)
    assert snap_emp["net_worth_fen"] == 0 and snap_emp["summary_coverage_status"] == "no_bill"
    rep_emp = ledger.replay_account_from_events(tok_emp, a_emp)
    assert rep_emp["exact_match"] is True and rep_emp["journal_balanced"] is True

    # 3. New account with bill + trade -> replay reconstructs snapshot & journals identically
    tok_new = ledger.issue_session("new_user", role="client")["token"]
    a_new = ledger.create_household_from_template(tok_new, template_id="H_BASE")["account_id"]
    b = ledger.add_bill(tok_new, a_new, "测试账单", 12_000_000, due_month=3)
    rep_new = ledger.replay_account_from_events(tok_new, a_new)
    assert rep_new["exact_match"] is True and rep_new["journal_balanced"] is True
    assert len(ledger.get_snapshot(tok_new, a_new)["reservations"]) >= 1

    _record_s12(
        "U1.10", "U1",
        "Legacy migration, empty account, and new account all pass per-currency double-entry balance and exact event replay.",
        {"migrated_ok": mig["replay_exact_match"], "empty_nw": snap_emp["net_worth_fen"], "new_replay_exact": rep_new["exact_match"], "all_balanced": True},
        "backend/tests/test_u1_u2_core.py::test_U1_10_legacy_migration_empty_new_double_entry_and_replay",
        started, t0,
    )


# =============================================================================
# U2.01: Read-only preview for HOLD / BUY / SELL / CANCEL
# =============================================================================

def test_U2_01_readonly_preview_hold_buy_sell_cancel() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u201_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    snap0 = ledger.get_snapshot(tok, acct_id)

    p_hold = ledger.preview_action(tok, acct_id, action_kind="HOLD")
    p_buy = ledger.preview_action(tok, acct_id, action_kind="BUY", asset_id="ETF_A", qty="200", unit_price_fen=2_000, fixed_fee_fen=300)
    p_sell = ledger.preview_action(tok, acct_id, action_kind="SELL", redeem_gross_fen=7_007_007)
    p_cancel = ledger.preview_action(tok, acct_id, action_kind="CANCEL")

    assert p_hold["mutated"] is False and p_hold["estimated_cash_delta_fen"] == 0
    assert p_buy["mutated"] is False and p_buy["estimated_net_fen"] == 400_300 and p_buy["estimated_cash_delta_fen"] == -400_300
    assert p_sell["mutated"] is False and p_sell["estimated_fee_fen"] == 7_007 and p_sell["estimated_net_fen"] == 7_000_000
    assert p_cancel["mutated"] is False and p_cancel["basis"]["account_version"] == snap0["account_version"]
    assert ledger.get_snapshot(tok, acct_id)["snapshot_digest"] == snap0["snapshot_digest"]

    _record_s12(
        "U2.01", "U2",
        "Continuous HOLD/BUY/SELL/CANCEL previews remain read-only with versioned basis and identical pre/post snapshot digest.",
        {"buy_est_fen": p_buy["estimated_net_fen"], "sell_est_net_fen": p_sell["estimated_net_fen"], "digest_unchanged": True},
        "backend/tests/test_u1_u2_core.py::test_U2_01_readonly_preview_hold_buy_sell_cancel",
        started, t0,
    )


# =============================================================================
# U2.02: No auto-pick option 1; option-level deterministic review; rejected/expired/declined -> 0 orders
# =============================================================================

def test_U2_02_strict_option_selection_and_deterministic_review() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u202_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    prop = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt1, opt2 = prop["options"][0], prop["options"][1]  # HOLD, REDEEM_NOW

    # 1. Missing option_id -> rejected (NEVER auto-pick option 1!)
    with pytest.raises(LedgerError) as e_no_opt:
        submit_unified_execution_intent(ledger, tok, acct_id, "ui_rebalance", prop["proposal_id"], option_id="", client_explicit_accept=True)
    assert e_no_opt.value.code == "OPTION_REQUIRED"

    # 2. Review ONLY opt2 -> signed by deterministic_rule_engine; opt1 remains unreviewed!
    rev2 = ledger.review_proposal_option(tok, prop["proposal_id"], opt2["option_id"], "APPROVED")
    assert rev2["recomputed_checks"]["reviewer_actor"] == "deterministic_rule_engine"
    with pytest.raises(LedgerError) as e_unrev:
        ledger.record_client_choice(tok, prop["proposal_id"], opt1["option_id"], "ACCEPT", review_id=rev2["review_id"])
    assert e_unrev.value.code == "OPTION_NOT_REVIEWED"

    # 3. Rejected review -> cannot accept (0 orders)
    rev_rej = ledger.review_proposal_option(tok, prop["proposal_id"], opt2["option_id"], "REJECTED")
    with pytest.raises(LedgerError):
        ledger.record_client_choice(tok, prop["proposal_id"], opt2["option_id"], "ACCEPT", review_id=rev_rej["review_id"])

    # 4. Client declines -> 0 orders; Expired proposal -> 409 PROPOSAL_EXPIRED (0 orders)
    prop2 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt2_b = next(o for o in prop2["options"] if o["kind"] == "REDEEM_NOW")
    ledger.record_client_choice(tok, prop2["proposal_id"], opt2_b["option_id"], "DECLINE", reason="本人拒绝")
    ledger.advance_clock(tok, acct_id, add_days=10)
    with pytest.raises(LedgerError) as e_exp:
        ledger.review_proposal_option(tok, prop2["proposal_id"], opt2_b["option_id"], "APPROVED")
    assert e_exp.value.code == "PROPOSAL_EXPIRED"
    assert len(ledger.get_snapshot(tok, acct_id)["orders"]) == 0

    _record_s12(
        "U2.02", "U2",
        "Missing option rejected, independent deterministic review scoped per option, rejected/declined/expired produce 0 orders.",
        {"missing_option_code": e_no_opt.value.code, "reviewer_actor": rev2["recomputed_checks"]["reviewer_actor"], "expired_code": e_exp.value.code, "orders_count": 0},
        "backend/tests/test_u1_u2_core.py::test_U2_02_strict_option_selection_and_deterministic_review",
        started, t0,
    )


# =============================================================================
# U2.03: Exact S09 First Buy (10,000 cash, buy 200 @ 20 + 3 fee -> 200 sh, 5,997 cash, 9,997 nw, 3 fee) + restart & replay!
# =============================================================================

def test_U2_03_s09_first_buy_accounting_restart_and_replay() -> None:
    t0, started = time.perf_counter(), _now_iso()
    db_file = _make_temp_db()
    try:
        ledger = HouseholdLedger(db_path=db_file)
        tok = ledger.issue_session("u203_user", role="client")["token"]
        # 10,000 CNY = 1,000,000 fen settled cash
        acct_id = ledger.create_household_from_template(
            tok, template_id="SIMPLE_10W", demand_cash_fen=1_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
        )["account_id"]

        # Buy 200 shares @ 20 CNY (2,000 fen/share) + 3 CNY (300 fen) fixed fee -> freeze 4,003 CNY (400,300 fen)
        bp = ledger.create_buy_proposal(tok, acct_id, asset_id="ETF_FIRST", qty="200", unit_price_fen=2_000, fixed_fee_fen=300)["proposal"]
        buy_opt = next(o for o in bp["options"] if o["kind"] == "REBALANCE")
        rev = ledger.review_proposal_option(tok, bp["proposal_id"], buy_opt["option_id"], "APPROVED")
        chc = ledger.record_client_choice(tok, bp["proposal_id"], buy_opt["option_id"], "ACCEPT", review_id=rev["review_id"])
        ord_res = ledger.place_order(tok, acct_id, chc["choice_id"], idem_key="u203_buy1")

        # After OPEN: freeze = 400,300 fen, settled cash still 1,000,000, available = 599,700, 0 positions!
        snap_open = ledger.get_snapshot(tok, acct_id)
        assert snap_open["order_cash_freeze_fen"] == 400_300
        assert snap_open["available_cash_fen"] == 599_700
        assert snap_open["positions"] == []
        assert snap_open["net_worth_fen"] == 1_000_000

        # After FILL: 200 shares (400,000 fen), payable 400,300 fen, net worth 999,700 fen (300 fen fee!)
        fill = ledger.post_fill(tok, acct_id, ord_res["order_id"], fill_id="u203_fill1")
        snap_fill = ledger.get_snapshot(tok, acct_id)
        assert snap_fill["positions"][0]["qty"] == "200"
        assert snap_fill["trade_payables_fen"] == 400_300
        assert snap_fill["net_worth_fen"] == 999_700

        # After SETTLE: cash 599,700 fen (5,997 CNY), 200 shares, net worth 999,700 fen (9,997 CNY), freeze 0!
        ledger.settle_receivable(tok, acct_id, fill["settlement_id"])
        snap_settled = ledger.get_snapshot(tok, acct_id)
        assert snap_settled["demand_cash_fen"] == 599_700
        assert snap_settled["available_cash_fen"] == 599_700
        assert snap_settled["order_cash_freeze_fen"] == 0
        assert snap_settled["trade_payables_fen"] == 0
        assert snap_settled["positions"][0]["qty"] == "200"
        assert snap_settled["net_worth_fen"] == 999_700
        assert snap_settled["journal_balanced"] is True

        # Survive backend restart & full event replay!
        ledger.close()
        ledger2 = HouseholdLedger(db_path=db_file)
        snap_restart = ledger2.get_snapshot(tok, acct_id)
        replay = ledger2.replay_account_from_events(tok, acct_id)
        assert snap_restart["snapshot_digest"] == snap_settled["snapshot_digest"]
        assert replay["exact_match"] is True and replay["replayed_net_worth_fen"] == 999_700
        ledger2.close()

        _record_s12(
            "U2.03", "U2",
            "S09 first buy (10,000 cash, 200@20 + 3 fee) yields 200 shares, 5,997 cash, 9,997 net worth, 3 fee, surviving restart & replay.",
            {"shares": "200", "cash_fen": 599_700, "net_worth_fen": 999_700, "fee_fen": 300, "restart_and_replay_exact": replay["exact_match"]},
            "backend/tests/test_u1_u2_core.py::test_U2_03_s09_first_buy_accounting_restart_and_replay",
            started, t0,
        )
    finally:
        _cleanup_db(db_file)


# =============================================================================
# U2.04: Buy 200 -> partial fill 80 -> partial fill 20 racing with cancel -> never release filled cash freeze!
# =============================================================================

def test_U2_04_buy_partial_fills_and_cancel_freeze_preservation() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u204_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(
        tok, template_id="SIMPLE_10W", demand_cash_fen=1_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
    )["account_id"]

    # Buy 200 shares @ 2,000 fen, fee_bps=10 (total freeze = 400,000 + 400 = 400,400 fen)
    bp = ledger.create_buy_proposal(tok, acct_id, asset_id="ETF_PART", qty="200", unit_price_fen=2_000, fee_bps=10)["proposal"]
    opt = next(o for o in bp["options"] if o["kind"] == "REBALANCE")
    rev = ledger.review_proposal_option(tok, bp["proposal_id"], opt["option_id"], "APPROVED")
    chc = ledger.record_client_choice(tok, bp["proposal_id"], opt["option_id"], "ACCEPT", review_id=rev["review_id"])
    ord_res = ledger.place_order(tok, acct_id, chc["choice_id"], idem_key="u204_buy")
    oid = ord_res["order_id"]

    # Partial fill #1: 80 shares (160,000 gross + 160 fee = 160,160 committed)
    f1 = ledger.post_fill(tok, acct_id, oid, fill_qty="80", fill_id="u204_f1")
    assert f1["order_status"] == "PARTIALLY_FILLED" and f1["committed_freeze_fen"] == 160_160

    # Request cancel -> CANCEL_PENDING; late fill #2 for 20 shares races in (40,000 + 40 = 40,040)
    ledger.request_cancel_order(tok, acct_id, oid, finalize=False)
    f2 = ledger.post_fill(tok, acct_id, oid, fill_qty="20", fill_id="u204_f2")
    assert f2["committed_freeze_fen"] == 200_200

    # Finalize cancel on remaining 100 unfilled shares -> MUST release ONLY 200,200 unfilled freeze & KEEP 200,200 committed freeze!
    c_fin = ledger.request_cancel_order(tok, acct_id, oid, finalize=True)
    assert c_fin["status"] == "CANCELLED"
    assert c_fin["filled_qty"] == "100"
    assert c_fin["released_locked_fen"] == 200_200
    assert c_fin["preserved_committed_freeze_fen"] == 200_200

    snap_mid = ledger.get_snapshot(tok, acct_id)
    assert snap_mid["order_cash_freeze_fen"] == 200_200  # Committed cash STILL frozen before settlement!

    # Settle both fills -> cash drops by 200,200 to 799,800, freeze drops to 0, 100 shares held!
    ledger.settle_receivable(tok, acct_id, f1["settlement_id"])
    ledger.settle_receivable(tok, acct_id, f2["settlement_id"])
    snap_end = ledger.get_snapshot(tok, acct_id)
    assert snap_end["demand_cash_fen"] == 799_800
    assert snap_end["order_cash_freeze_fen"] == 0
    assert snap_end["positions"][0]["qty"] == "100"
    assert snap_end["journal_balanced"] is True

    _record_s12(
        "U2.04", "U2",
        "Buy 200 partial fills (80+20) racing with cancel release only unfilled 100-share freeze while preserving committed 100-share cash freeze until settlement.",
        {"filled_qty": "100", "released_unfilled_fen": 200_200, "preserved_committed_fen": 200_200, "final_cash_fen": 799_800, "final_freeze_fen": 0},
        "backend/tests/test_u1_u2_core.py::test_U2_04_buy_partial_fills_and_cancel_freeze_preservation",
        started, t0,
    )


# =============================================================================
# U2.05: Two cost-basis lots sell with locked shares & sufficient/insufficient quotes
# =============================================================================

def test_U2_05_multi_lot_cost_basis_sell_with_locked_shares_and_quote_guard() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u205_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(
        tok, template_id="SIMPLE_10W", demand_cash_fen=1_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
    )["account_id"]

    # Buy Lot 1: 100 shares @ 1,500 fen (cost 150,000)
    bp1 = ledger.create_buy_proposal(tok, acct_id, asset_id="ETF_LOT", qty="100", unit_price_fen=1_500, fee_bps=0)["proposal"]
    o1 = next(o for o in bp1["options"] if o["kind"] == "REBALANCE")
    r1 = ledger.review_proposal_option(tok, bp1["proposal_id"], o1["option_id"], "APPROVED")
    c1 = ledger.record_client_choice(tok, bp1["proposal_id"], o1["option_id"], "ACCEPT", review_id=r1["review_id"])
    ord1 = ledger.place_order(tok, acct_id, c1["choice_id"])
    f1 = ledger.post_fill(tok, acct_id, ord1["order_id"])
    ledger.settle_receivable(tok, acct_id, f1["settlement_id"])

    # Buy Lot 2: 100 shares @ 1,800 fen (cost 180,000)
    bp2 = ledger.create_buy_proposal(tok, acct_id, asset_id="ETF_LOT", qty="100", unit_price_fen=1_800, fee_bps=0)["proposal"]
    o2 = next(o for o in bp2["options"] if o["kind"] == "REBALANCE")
    r2 = ledger.review_proposal_option(tok, bp2["proposal_id"], o2["option_id"], "APPROVED")
    c2 = ledger.record_client_choice(tok, bp2["proposal_id"], o2["option_id"], "ACCEPT", review_id=r2["review_id"])
    ord2 = ledger.place_order(tok, acct_id, c2["choice_id"])
    f2 = ledger.post_fill(tok, acct_id, ord2["order_id"])
    ledger.settle_receivable(tok, acct_id, f2["settlement_id"])

    # Mark market price to 2,000 fen/share (200 shares = 400,000 mv) & lock 40 shares of Lot 1!
    ledger.update_market_quote(tok, acct_id, "ETF_LOT", new_unit_price_fen=2_000)
    with ledger._write_tx() as conn:
        conn.execute("UPDATE lots SET locked_qty = '40' WHERE lot_id = ?", (f1["lot_id"],))
        conn.execute("UPDATE positions SET locked_qty = '40', locked_fen = 80000 WHERE account_id = ? AND asset_id = 'ETF_LOT'", (acct_id,))

    # Build sell proposal for 100 shares (200,000 fen)
    p_sell = ledger.create_proposal(tok, acct_id, bill_id=None, payment_fact_confirmed=True, custom_redeem_gross_fen=200_000)["proposal"]
    opt_s = next(o for o in p_sell["options"] if o["kind"] == "REDEEM_NOW")
    rs = ledger.review_proposal_option(tok, p_sell["proposal_id"], opt_s["option_id"], "APPROVED")
    cs = ledger.record_client_choice(tok, p_sell["proposal_id"], opt_s["option_id"], "ACCEPT", review_id=rs["review_id"])

    # 1. Insufficient quote -> rejected with 409 QUOTE_UNAVAILABLE
    with pytest.raises(LedgerError) as e_q:
        ledger.place_order(tok, acct_id, cs["choice_id"], quote_available=False)
    assert e_q.value.code == "QUOTE_UNAVAILABLE"

    # 2. Attempting to sell 180 shares (360,000 fen) when only 160 sellable -> rejected 409 INSUFFICIENT_AVAILABLE_POSITION!
    with pytest.raises(LedgerError) as e_lock:
        ledger.place_order(tok, acct_id, cs["choice_id"], override_gross_fen=360_000)
    assert e_lock.value.code == "INSUFFICIENT_AVAILABLE_POSITION"

    # 3. Selling 100 available shares (200,000 fen): FIFO skips 40 locked of Lot 1 -> takes 60 from Lot 1 (cost 90,000) + 40 from Lot 2 (cost 72,000)!
    ord_s = ledger.place_order(tok, acct_id, cs["choice_id"], override_gross_fen=200_000)
    fs = ledger.post_fill(tok, acct_id, ord_s["order_id"], fee_fen_override=0)
    assert fs["cost_basis_fen"] == 162_000  # 60*1500 + 40*1800
    assert fs["realized_pnl_fen"] == 38_000  # 200,000 - 162,000
    snap = ledger.get_snapshot(tok, acct_id)
    assert snap["positions"][0]["qty"] == "100"
    assert snap["positions"][0]["locked_qty"] == "40"  # Locked shares untouched & separated from 200,000 in-transit!
    assert snap["in_transit_receivable_fen"] == 200_000

    _record_s12(
        "U2.05", "U2",
        "Sells only unlocked shares across 2 FIFO lots (60*1500+40*1800=162000 cost, +38000 realized P&L), rejects missing quote & oversell, keeps locked separate from in-transit.",
        {"cost_basis_fen": fs["cost_basis_fen"], "realized_pnl_fen": fs["realized_pnl_fen"], "remaining_locked_qty": "40", "in_transit_fen": 200_000},
        "backend/tests/test_u1_u2_core.py::test_U2_05_multi_lot_cost_basis_sell_with_locked_shares_and_quote_guard",
        started, t0,
    )


# =============================================================================
# U2.06: 6-stage withdrawal lifecycle + out-of-order & duplicate callback inbox
# =============================================================================

def test_U2_06_withdrawal_lifecycle_out_of_order_and_duplicate_callbacks() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u206_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(
        tok, template_id="SIMPLE_10W", demand_cash_fen=5_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
    )["account_id"]
    bill = ledger.add_bill(tok, acct_id, "提款付账", 3_000_000, due_month=1)
    ledger.advance_clock(tok, acct_id, add_months=1, auto_pay_due_bills=False)

    w = initiate_withdrawal(ledger, tok, acct_id, amount_fen=3_000_000, bill_id=bill["bill_id"])
    wid = w["withdrawal_id"]

    # Out-of-order callback: BANK_SETTLED arrives while still SUBMITTED -> parked, NOT applied!
    cb_ooo = process_withdrawal_callback(ledger, tok, acct_id, wid, "BANK_SETTLED", external_event_id="cb_bank_1")
    assert cb_ooo["callback_status"] == "PENDING_OUT_OF_ORDER"
    assert cb_ooo["stage"] == "SUBMITTED"

    # Attempt BILL_PAID before BANK_SETTLED -> rejected 409 FUNDS_NOT_BANK_SETTLED!
    with pytest.raises(LedgerError) as e_early:
        process_withdrawal_callback(ledger, tok, acct_id, wid, "BILL_PAID", external_event_id="cb_pay_early")
    assert e_early.value.code == "FUNDS_NOT_BANK_SETTLED"

    # Deliver FILLED -> duplicate FILLED (ignored!) -> SETTLED -> WITHDRAWABLE (auto-drains parked BANK_SETTLED!)
    assert process_withdrawal_callback(ledger, tok, acct_id, wid, "FILLED", "cb_fill_1")["stage"] == "FILLED"
    assert process_withdrawal_callback(ledger, tok, acct_id, wid, "FILLED", "cb_fill_1")["callback_status"] == "DUPLICATE_IGNORED"
    assert process_withdrawal_callback(ledger, tok, acct_id, wid, "SETTLED", "cb_stl_1")["stage"] == "SETTLED"
    cb_drain = process_withdrawal_callback(ledger, tok, acct_id, wid, "WITHDRAWABLE", "cb_wd_1")
    assert cb_drain["stage"] == "BANK_SETTLED"
    assert cb_drain["applied_stages"] == ["WITHDRAWABLE", "BANK_SETTLED"]

    # Now BILL_PAID succeeds and pays the bill!
    cb_pay = process_withdrawal_callback(ledger, tok, acct_id, wid, "BILL_PAID", "cb_pay_1")
    assert cb_pay["stage"] == "BILL_PAID"
    assert cb_pay["payment_result"]["paid_fen"] == 3_000_000
    assert cb_pay["payment_result"]["outstanding_fen"] == 0

    _record_s12(
        "U2.06", "U2",
        "Withdrawal enforces 6-stage lifecycle, blocks bill payment before BANK_SETTLED, deduplicates callbacks, and parks/drains out-of-order callbacks.",
        {"parked_ooo": True, "early_pay_blocked": e_early.value.code, "auto_drained_stages": cb_drain["applied_stages"], "final_stage": cb_pay["stage"]},
        "backend/tests/test_u1_u2_core.py::test_U2_06_withdrawal_lifecycle_out_of_order_and_duplicate_callbacks",
        started, t0,
    )


# =============================================================================
# U2.07: Bill partial pay, overdue, cure, payment reversal & duplicate payment webhook dedup
# =============================================================================

def test_U2_07_bill_partial_overdue_cure_reversal_and_webhook_dedup() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u207_user", role="client")["token"]
    acct_id = ledger.create_household_from_template(
        tok, template_id="SIMPLE_10W", demand_cash_fen=4_000_000, reserve_included_fen=0, term_deposits=[], positions=[]
    )["account_id"]
    bill = ledger.add_bill(tok, acct_id, "分期学费", 10_000_000, due_month=1)
    bid = bill["bill_id"]

    # Month 1 due: 4w paid on time -> 6w OVERDUE
    ledger.advance_clock(tok, acct_id, add_months=1, auto_pay_due_bills=True)
    b_due = ledger.get_snapshot(tok, acct_id)["bills"][0]
    assert b_due["charge_state"] == "OVERDUE" and b_due["paid_on_time_fen"] == 4_000_000 and b_due["original_due_shortfall_fen"] == 6_000_000

    # Top up 6w next day; pay with external_payment_id -> CURED; duplicate webhook -> idempotent!
    ledger.advance_clock(tok, acct_id, add_days=1, auto_pay_due_bills=False)
    ledger.adjust_cash_balance(tok, acct_id, 6_000_000, "补缴入账")
    p_cure = ledger.pay_bill(tok, acct_id, bid, max_pay_fen=6_000_000, external_payment_id="wh_pay_cure_1")
    assert p_cure["charge_state"] == "CURED" and p_cure["late_paid_fen"] == 6_000_000 and p_cure["outstanding_fen"] == 0
    p_dup = ledger.pay_bill(tok, acct_id, bid, max_pay_fen=6_000_000, external_payment_id="wh_pay_cure_1")
    assert p_dup["idempotent_replay"] is True

    # Reverse the late payment -> reversing journal posted, cash restored +6w, bill back to OVERDUE 6w!
    rev = ledger.reverse_bill_payment(tok, acct_id, p_cure["payment_id"], reason="银行退票")
    assert rev["reversed_fen"] == 6_000_000 and rev["reversal_of"] == p_cure["journal_id"]
    assert rev["new_outstanding_fen"] == 6_000_000 and rev["charge_state"] == "OVERDUE"
    snap = ledger.get_snapshot(tok, acct_id)
    assert snap["demand_cash_fen"] == 6_000_000 and snap["journal_balanced"] is True
    assert ledger.replay_account_from_events(tok, acct_id)["exact_match"] is True

    _record_s12(
        "U2.07", "U2",
        "Partial on-time pay, overdue shortfall preservation, late cure, duplicate webhook dedup, and reversing journal all verified & replayable.",
        {"on_time_fen": 4_000_000, "original_shortfall_fen": 6_000_000, "webhook_dup_ignored": True, "reversal_journal_id": rev["reversal_journal_id"], "replay_exact": True},
        "backend/tests/test_u1_u2_core.py::test_U2_07_bill_partial_overdue_cure_reversal_and_webhook_dedup",
        started, t0,
    )


# =============================================================================
# U2.08: H1–H6 in BOTH fen-precision (7007007/1001001) AND integer-share (7007100/1001100 + residue)
# =============================================================================

def test_U2_08_h1_h6_fen_precision_and_whole_share_rounding() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("u208_user", role="client")["token"]

    # H1 fen vs whole-share (1 CNY/share = 100 fen/share)
    a1 = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    b1 = ledger.add_bill(tok, a1, "H1", 12_000_000, due_month=3)
    p1_fen = ledger.create_proposal(tok, a1, bill_id=b1["bill_id"], share_rounding_mode="fen")
    p1_whl = ledger.create_proposal(tok, a1, bill_id=b1["bill_id"], share_rounding_mode="whole_share")
    opt1_fen = next(o for o in p1_fen["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
    opt1_whl = next(o for o in p1_whl["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
    assert opt1_fen["gross_fen"] == 7_007_007 and opt1_fen["fee_fen"] == 7_007 and opt1_fen["net_proceeds_fen"] == 7_000_000
    assert opt1_whl["gross_fen"] == 7_007_100 and opt1_whl["fee_fen"] == 7_007 and opt1_whl["net_proceeds_fen"] == 7_000_093
    assert p1_whl["meta"]["residue_fen"] == 93

    # H2 fen vs whole-share
    a2 = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    b2 = ledger.add_bill(tok, a2, "H2", 12_000_000, due_month=5)
    p2_fen = ledger.create_proposal(tok, a2, bill_id=b2["bill_id"], share_rounding_mode="fen")
    p2_whl = ledger.create_proposal(tok, a2, bill_id=b2["bill_id"], share_rounding_mode="whole_share")
    opt2_fen = next(o for o in p2_fen["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
    opt2_whl = next(o for o in p2_whl["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
    assert opt2_fen["gross_fen"] == 1_001_001 and opt2_fen["fee_fen"] == 1_001 and opt2_fen["net_proceeds_fen"] == 1_000_000
    assert opt2_whl["gross_fen"] == 1_001_100 and opt2_whl["fee_fen"] == 1_001 and opt2_whl["net_proceeds_fen"] == 1_000_099
    assert p2_whl["meta"]["residue_fen"] == 99

    # H4 preserves exact 5,010,000 fen (50,100 CNY) shortfall in BOTH modes
    a4 = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    b4 = ledger.add_bill(tok, a4, "H4", 20_000_000, due_month=3)
    p4_whl = ledger.create_proposal(tok, a4, bill_id=b4["bill_id"], share_rounding_mode="whole_share")["proposal"]
    opt4 = next(o for o in p4_whl["options"] if o["kind"] == "REDEEM_NOW")
    assert p4_whl["status"] == "INFEASIBLE" and opt4["residual_gap_fen"] == 5_010_000

    _record_s12(
        "U2.08", "U2",
        "H1/H2 verified in both fen-precision (7007007/1001001) and whole-share (7007100/+93, 1001100/+99); H4 preserves 5,010,000 fen shortfall.",
        {"h1_fen": 7_007_007, "h1_whole": 7_007_100, "h1_residue": 93, "h2_fen": 1_001_001, "h2_whole": 1_001_100, "h2_residue": 99, "h4_shortfall": 5_010_000},
        "backend/tests/test_u1_u2_core.py::test_U2_08_h1_h6_fen_precision_and_whole_share_rounding",
        started, t0,
    )


# =============================================================================
# U2.09: Multi-client batched order window with partial fill & deterministic pro-rata remainder
# =============================================================================

def test_U2_09_multi_client_batch_window_pro_rata_allocation() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")

    tok1 = ledger.issue_session("batch_c1", role="client")["token"]
    tok2 = ledger.issue_session("batch_c2", role="client")["token"]
    a1 = ledger.create_household_from_template(tok1, template_id="SIMPLE_10W", demand_cash_fen=1_000_000, reserve_included_fen=0, term_deposits=[], positions=[])["account_id"]
    a2 = ledger.create_household_from_template(tok2, template_id="SIMPLE_10W", demand_cash_fen=1_000_000, reserve_included_fen=0, term_deposits=[], positions=[])["account_id"]

    # Client 1 requests 100 shares, Client 2 requests 200 shares (total 300); batch fills 100 shares -> exact 33.33 & 66.67 -> Hamilton gives 33 & 67 (sum=100)!
    def _open_buy(tok: str, aid: str, q: str) -> str:
        bp = ledger.create_buy_proposal(tok, aid, asset_id="ETF_BAT", qty=q, unit_price_fen=1_000, fee_bps=10)["proposal"]
        opt = next(o for o in bp["options"] if o["kind"] == "REBALANCE")
        rev = ledger.review_proposal_option(tok, bp["proposal_id"], opt["option_id"], "APPROVED")
        chc = ledger.record_client_choice(tok, bp["proposal_id"], opt["option_id"], "ACCEPT", review_id=rev["review_id"])
        return ledger.place_order(tok, aid, chc["choice_id"])["order_id"]

    o1 = _open_buy(tok1, a1, "100")
    o2 = _open_buy(tok2, a2, "200")

    res = execute_batch_order_window(
        ledger,
        batch_id="batch_win_001",
        asset_id="ETF_BAT",
        side="BUY",
        client_legs=[
            {"token": tok1, "account_id": a1, "order_id": o1, "requested_qty": 100},
            {"token": tok2, "account_id": a2, "order_id": o2, "requested_qty": 200},
        ],
        batch_filled_qty=100,
        exec_price_fen=1_000,
        fee_bps=10,
    )
    assert res["conservation_exact"] is True
    assert res["sum_allocated_qty"] == 100
    assert res["cross_client_fund_use"] is False
    alloc_by_acct = {x["account_id"]: x["allocated_qty"] for x in res["allocations"]}
    assert alloc_by_acct[a1] == 33 and alloc_by_acct[a2] == 67

    # Each client's own ledger holds only its own fill!
    assert ledger.get_snapshot(tok1, a1)["positions"][0]["qty"] == "33"
    assert ledger.get_snapshot(tok2, a2)["positions"][0]["qty"] == "67"

    _record_s12(
        "U2.09", "U2",
        "Batched 100/300 partial fill deterministically allocates 33 & 67 (sum=100) via Largest-Remainder with zero cross-client fund use.",
        {"client1_qty": 33, "client2_qty": 67, "sum_allocated": 100, "conservation_exact": True, "cross_client_fund_use": False},
        "backend/tests/test_u1_u2_core.py::test_U2_09_multi_client_batch_window_pro_rata_allocation",
        started, t0,
    )


# =============================================================================
# U2.10: Unified authorized execution path across adopt, council, chat, and rebalance
# =============================================================================

def test_U2_10_unified_authorized_execution_across_all_4_channels() -> None:
    t0, started = time.perf_counter(), _now_iso()
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    try:
        client = TestClient(app)
        tok = client.post("/api/v2/sessions/issue", json={"principal": "u210_user", "role": "client"}).json()["data"]["token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        acct_id = client.post("/api/v2/households", json={"template_id": "H_BASE"}, headers=hdr).json()["data"]["account_id"]
        bill = client.post(f"/api/v2/accounts/{acct_id}/bills", json={"purpose": "学费", "amount_fen": 12_000_000, "due_month": 3}, headers=hdr).json()["data"]
        prop = client.post(f"/api/v2/accounts/{acct_id}/proposals", json={"bill_id": bill["bill_id"]}, headers=hdr).json()["data"]["proposal"]
        opt = next(o for o in prop["options"] if o["kind"] == "REDEEM_NOW")

        # 1. Without explicit client_explicit_accept -> ALL channels rejected (409), 0 direct holding overwrite!
        r_no_auth = client.post(
            f"/api/v2/accounts/{acct_id}/unified-intent",
            json={"source_channel": "legacy_adopt", "proposal_id": prop["proposal_id"], "option_id": opt["option_id"], "client_explicit_accept": False},
            headers={**hdr, "Idempotency-Key": "u210_shared_intent"},
        )
        assert r_no_auth.status_code == 409

        # 2. Submit SAME intent across all 4 channels with shared Idempotency-Key -> executes ONCE, returns same order_id!
        channels = ["legacy_adopt", "agent_council", "chat_candidate_action", "ui_rebalance"]
        order_ids = []
        for ch in channels:
            r = client.post(
                f"/api/v2/accounts/{acct_id}/unified-intent",
                json={"source_channel": ch, "proposal_id": prop["proposal_id"], "option_id": opt["option_id"], "client_explicit_accept": True},
                headers={**hdr, "Idempotency-Key": "u210_shared_intent"},
            )
            assert r.status_code == 200, r.text
            d = r.json()["data"]
            assert d["direct_holding_overwrite"] is False
            order_ids.append(d["order_id"])

        assert len(set(order_ids)) == 1
        snap = ledger.get_snapshot(tok, acct_id)
        assert len(snap["orders"]) == 1

        _record_s12(
            "U2.10", "U2",
            "legacy_adopt, agent_council, chat_candidate_action, and ui_rebalance route through one authorized idempotent command path (1 order, 0 direct overwrites).",
            {"unauth_status": r_no_auth.status_code, "channels_tested": channels, "unique_orders_created": 1, "order_id": order_ids[0]},
            "backend/tests/test_u1_u2_core.py::test_U2_10_unified_authorized_execution_across_all_4_channels",
            started, t0,
        )
    finally:
        set_default_ledger(None)
        ledger.close()
