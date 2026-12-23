"""
Phase P1 Verification Suite (`T006`–`T026`) for Aurelia Wealth Double-Entry Household Ledger.

Verifies:
  - All 21 P1 test IDs (`T006` through `T026`) against real SQLite WAL / `:memory:` engine
    and FastAPI `/api/v2/*` routes
  - Strict JSON Schema (Draft 2020-12) validation of `proposal.v1`, `event.v1`, `tool_receipt.v1`
    fetched directly from `evaluation/neon.py`
  - Full 120-scenario reference grid execution through `HouseholdLedger` validated by
    `python -B evaluation/neon.py check -`
  - Emits `evaluation/p1_results.json` from real pytest execution outcomes
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jsonschema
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
    solve_gross_for_net_fen,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NEON_SCRIPT = REPO_ROOT / "evaluation" / "neon.py"
RESULTS_JSON_PATH = REPO_ROOT / "evaluation" / "p1_results.json"

_P1_RESULTS: Dict[str, Dict[str, Any]] = {}


def _record_result(test_id: str, observed: str, evidence: str, status: str = "PASS") -> None:
    _P1_RESULTS[test_id] = {
        "id": test_id,
        "status": status,
        "observed": observed,
        "evidence": evidence,
    }


def _load_neon_topic(topic: str) -> Any:
    proc = subprocess.run(
        [sys.executable, "-B", str(NEON_SCRIPT), topic],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


_SCHEMA_CACHE: Dict[str, Dict[str, Any]] = {}


def _validate_neon_schema(schema_name: str, instance: Dict[str, Any]) -> None:
    if schema_name not in _SCHEMA_CACHE:
        _SCHEMA_CACHE[schema_name] = _load_neon_topic(schema_name)
    jsonschema.validate(instance=instance, schema=_SCHEMA_CACHE[schema_name])


def _make_temp_db_file() -> Path:
    """Create a temporary SQLite file inside OS temp dir without creating any new folder."""
    fd, path_str = tempfile.mkstemp(prefix="p1_ledger_", suffix=".db")
    os.close(fd)
    return Path(path_str)


def _cleanup_db_file(p: Path) -> None:
    for ext in ("", "-wal", "-shm"):
        cand = Path(str(p) + ext)
        if cand.exists():
            try:
                cand.unlink()
            except OSError:
                pass


def _approve_and_accept_option(
    ledger: HouseholdLedger,
    token: str,
    proposal_id: str,
    option_id: str,
    idem_key: str | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rev = ledger.review_proposal_option(token, proposal_id, option_id, decision="APPROVED")
    chc = ledger.record_client_choice(
        token,
        proposal_id,
        option_id,
        decision="ACCEPT",
        review_id=rev["review_id"],
        idem_key=idem_key,
    )
    return rev, chc


@pytest.fixture(scope="session", autouse=True)
def _flush_p1_results_after_session() -> Any:
    yield
    if _P1_RESULTS:
        ordered = [_P1_RESULTS[k] for k in sorted(_P1_RESULTS.keys())]
        RESULTS_JSON_PATH.write_text(
            json.dumps(ordered, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


# =============================================================================
# T006: 新建与切换 (Template copy isolation + refresh + backend restart)
# =============================================================================

def test_T006_template_copy_switch_and_restart_persistence() -> None:
    db_file = _make_temp_db_file()
    try:
        ledger1 = HouseholdLedger(db_path=db_file)
        sess = ledger1.issue_session("client_switch", role="client")
        tok = sess["token"]

        hh_a = ledger1.create_household_from_template(tok, template_id="H_BASE", name="家庭甲")
        hh_b = ledger1.create_household_from_template(tok, template_id="H_BASE", name="家庭乙")
        acct_a = hh_a["account_id"]
        acct_b = hh_b["account_id"]
        assert hh_a["household_id"] != hh_b["household_id"]
        assert acct_a != acct_b

        # Add goal + bill + execute trade on Household A
        goal_a = ledger1.add_goal(tok, acct_a, "子女学费目标", 12_000_000, priority=1, hard=True)
        bill_a = ledger1.add_bill(tok, acct_a, "第3月学费", 12_000_000, due_month=3, goal_id=goal_a["goal_id"])
        prop_a = ledger1.create_proposal(tok, acct_a, bill_id=bill_a["bill_id"])
        redeem_opt = next(o for o in prop_a["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
        _, chc_a = _approve_and_accept_option(ledger1, tok, prop_a["proposal"]["proposal_id"], redeem_opt["option_id"])
        ord_a = ledger1.place_order(tok, acct_a, chc_a["choice_id"], idem_key="t006_ord_a")
        fill_a = ledger1.post_fill(tok, acct_a, ord_a["order_id"], fill_id="t006_fill_a")

        snap_a_before = ledger1.get_snapshot(tok, acct_a)
        snap_b_before = ledger1.get_snapshot(tok, acct_b)

        # Verify Household B is completely independent
        assert snap_b_before["in_transit_receivable_fen"] == 0
        assert snap_b_before["fund_market_value_fen"] == 10_000_000
        assert len(snap_b_before["orders"]) == 0
        assert len(snap_b_before["goals"]) == 0

        # Verify Household A has trade, fee, in-transit receivable, goal
        assert fill_a["fee_fen"] == 7_007
        assert snap_a_before["in_transit_receivable_fen"] == 7_000_000
        assert snap_a_before["net_worth_fen"] == 24_000_000 - 7_007
        assert len(snap_a_before["goals"]) == 1
        assert len(snap_a_before["orders"]) == 1

        # Simulate full backend restart with brand-new HouseholdLedger instance on same SQLite DB
        ledger1.close()
        ledger2 = HouseholdLedger(db_path=db_file)
        snap_a_after = ledger2.get_snapshot(tok, acct_a)
        snap_b_after = ledger2.get_snapshot(tok, acct_b)

        assert snap_a_after["snapshot_digest"] == snap_a_before["snapshot_digest"]
        assert snap_a_after["in_transit_receivable_fen"] == 7_000_000
        assert snap_a_after["net_worth_fen"] == 23_992_993
        assert len(snap_a_after["goals"]) == 1
        assert len(snap_a_after["orders"]) == 1
        assert snap_b_after["snapshot_digest"] == snap_b_before["snapshot_digest"]
        assert len(snap_b_after["orders"]) == 0
        ledger2.close()

        _record_result(
            "T006",
            f"Household A persisted across restart (in_transit={snap_a_after['in_transit_receivable_fen']} fen, fee=7007 fen, orders=1, goals=1); Household B isolated (orders=0, fund=10000000 fen).",
            "backend/tests/test_p1_ledger.py::test_T006_template_copy_switch_and_restart_persistence",
        )
    finally:
        _cleanup_db_file(db_file)


# =============================================================================
# T007: 权限范围 (RBAC, unauthorized household/branch/session/command, forged owner_id)
# =============================================================================

def test_T007_rbac_scope_isolation_and_forged_owner() -> None:
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    try:
        client = TestClient(app)

        # Issue sessions for client A, client B, and advisor 1
        tok_a = client.post("/api/v2/sessions/issue", json={"principal": "client_a", "role": "client"}).json()["data"]["token"]
        tok_b = client.post("/api/v2/sessions/issue", json={"principal": "client_b", "role": "client"}).json()["data"]["token"]
        tok_adv = client.post("/api/v2/sessions/issue", json={"principal": "advisor_1", "role": "advisor"}).json()["data"]["token"]

        # Create Household A under client A with idempotency key
        r_a = client.post(
            "/api/v2/households",
            json={"template_id": "H_BASE", "name": "甲户"},
            headers={"Authorization": f"Bearer {tok_a}", "Idempotency-Key": "t007_create_a"},
        )
        assert r_a.status_code == 200
        acct_a = r_a.json()["data"]["account_id"]

        # Unauthenticated request -> 401
        assert client.get(f"/api/v2/accounts/{acct_a}/snapshot").status_code == 401

        # Client B cannot read Household A snapshot, ledger, events, or command receipt -> 403 / 404
        assert client.get(f"/api/v2/accounts/{acct_a}/snapshot", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403
        assert client.get(f"/api/v2/accounts/{acct_a}/ledger", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403
        assert client.get(f"/api/v2/accounts/{acct_a}/events", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403
        assert client.get("/api/v2/commands/t007_create_a", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404

        # Advisor 1 without household scope -> 403
        assert client.get(f"/api/v2/accounts/{acct_a}/snapshot", headers={"Authorization": f"Bearer {tok_adv}"}).status_code == 403

        # Wrong branch_id -> 403
        assert (
            client.get(
                f"/api/v2/accounts/{acct_a}/snapshot?branch_id=br_unauthorized",
                headers={"Authorization": f"Bearer {tok_a}"},
            ).status_code
            == 403
        )

        # Forged owner_id mismatch -> 403 (NEVER trusted!)
        assert (
            client.get(
                f"/api/v2/accounts/{acct_a}/snapshot?owner_id=client_b",
                headers={"Authorization": f"Bearer {tok_a}"},
            ).status_code
            == 403
        )

        # Client B's /households list leaks zero cross-household data
        hhs_b = client.get("/api/v2/households", headers={"Authorization": f"Bearer {tok_b}"}).json()["data"]["households"]
        assert hhs_b == []

        # Client A can access its own snapshot and command receipt
        assert client.get(f"/api/v2/accounts/{acct_a}/snapshot", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
        assert client.get("/api/v2/commands/t007_create_a", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200

        _record_result(
            "T007",
            "Verified 401 unauthenticated, 403 cross-household/advisor/branch/forged-owner_id, 404 cross-principal command lookup, 0 cross-household leakage.",
            "backend/tests/test_p1_ledger.py::test_T007_rbac_scope_isolation_and_forged_owner",
        )
    finally:
        set_default_ledger(None)
        ledger.close()


# =============================================================================
# T008: 并发与重试 (Idempotency sequential + concurrent + post-timeout + 409 diff payload)
# =============================================================================

def test_T008_idempotency_sequential_concurrent_timeout_and_409() -> None:
    db_file = _make_temp_db_file()
    try:
        ledger = HouseholdLedger(db_path=db_file)
        tok = ledger.issue_session("client_idem", role="client")["token"]
        acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
        bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
        prop = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
        opt = next(o for o in prop["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
        _, chc = _approve_and_accept_option(ledger, tok, prop["proposal"]["proposal_id"], opt["option_id"])

        # 1. Concurrent identical order submissions (8 threads simultaneously with same Idempotency-Key & expected_version!)
        init_ver = ledger.get_snapshot(tok, acct_id)["account_version"]

        def _submit(_i: int) -> Dict[str, Any]:
            eng = HouseholdLedger(db_path=db_file)
            return eng.place_order(
                tok, acct_id, chc["choice_id"], line_no=1, expected_version=init_ver, idem_key="idem_order_001"
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_submit, range(8)))

        order_ids = {r["order_id"] for r in results}
        assert len(order_ids) == 1, f"Expected single order_id across 8 concurrent retries, got {order_ids}"
        the_order_id = next(iter(order_ids))

        # 2. Sequential retry with EXACT same payload (even though account_version has now bumped past init_ver!)
        #    MUST return original receipt BEFORE stale-version check!
        assert ledger.get_snapshot(tok, acct_id)["account_version"] > init_ver
        retry_exact = ledger.place_order(
            tok, acct_id, chc["choice_id"], line_no=1, expected_version=init_ver, idem_key="idem_order_001"
        )
        assert retry_exact["order_id"] == the_order_id

        # 3. Simulated post-commit timeout -> lookup original receipt via command_log
        cmd = ledger.lookup_command(tok, "idem_order_001", scope=acct_id, operation="place_order")
        assert cmd["result_ref"] == the_order_id
        assert cmd["response"]["order_id"] == the_order_id

        # 4. Same Idempotency-Key with DIFFERENT amount/payload -> HTTP 409 IDEMPOTENCY_CONFLICT!
        with pytest.raises(LedgerError) as exc_info:
            ledger.place_order(
                tok,
                acct_id,
                chc["choice_id"],
                line_no=1,
                expected_version=init_ver,
                override_gross_fen=5_000_000,
                idem_key="idem_order_001",
            )
        assert exc_info.value.http_status == 409
        assert exc_info.value.code == "IDEMPOTENCY_CONFLICT"

        # Verify only ONE order exists and locked_fen == 7_007_007 (frozen ONCE!)
        snap = ledger.get_snapshot(tok, acct_id)
        assert len(snap["orders"]) == 1
        assert snap["fund_locked_fen"] == 7_007_007

        _record_result(
            "T008",
            f"8 concurrent identical retries produced 1 order ({the_order_id}) & single lock (7007007 fen); command lookup returned original receipt; modified payload under same key returned 409 IDEMPOTENCY_CONFLICT.",
            "backend/tests/test_p1_ledger.py::test_T008_idempotency_sequential_concurrent_timeout_and_409",
        )
    finally:
        _cleanup_db_file(db_file)


# =============================================================================
# T009: 竞态 (Two competing orders each feasible alone, together > available -> at most 1 succeeds)
# =============================================================================

def test_T009_concurrent_competing_orders_race_guard() -> None:
    db_file = _make_temp_db_file()
    try:
        ledger = HouseholdLedger(db_path=db_file)
        tok = ledger.issue_session("client_race", role="client")["token"]
        acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
        bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
        prop = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"], custom_redeem_gross_fen=6_000_000)
        opt = next(o for o in prop["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
        rev = ledger.review_proposal_option(tok, prop["proposal"]["proposal_id"], opt["option_id"], "APPROVED")

        # Two separate accepted choices, each requesting 6,000,000 fen from a 10,000,000 fen fund!
        chc1 = ledger.record_client_choice(tok, prop["proposal"]["proposal_id"], opt["option_id"], "ACCEPT", review_id=rev["review_id"])
        chc2 = ledger.record_client_choice(tok, prop["proposal"]["proposal_id"], opt["option_id"], "ACCEPT", review_id=rev["review_id"])

        def _race(args: Tuple[str, str]) -> Tuple[bool, str]:
            cid, ikey = args
            eng = HouseholdLedger(db_path=db_file)
            try:
                res = eng.place_order(tok, acct_id, cid, line_no=1, override_gross_fen=6_000_000, idem_key=ikey)
                return True, res["order_id"]
            except LedgerError as exc:
                return False, f"{exc.http_status}:{exc.code}"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(_race, [(chc1["choice_id"], "race_k1"), (chc2["choice_id"], "race_k2")]))

        successes = [o for o in outcomes if o[0]]
        failures = [o for o in outcomes if not o[0]]
        assert len(successes) == 1, f"Expected exactly 1 winner, got {outcomes}"
        assert len(failures) == 1
        assert failures[0][1] in ("409:VERSION_CONFLICT", "409:INSUFFICIENT_AVAILABLE_POSITION")

        # Also verify direct available-position guard on a fresh proposal while 6,000,000 is locked (only 4,000,000 free)
        p_fresh = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
        o_fresh = next(o for o in p_fresh["options"] if o["kind"] == "REDEEM_NOW")
        _, chc_fresh = _approve_and_accept_option(ledger, tok, p_fresh["proposal_id"], o_fresh["option_id"])
        with pytest.raises(LedgerError) as exc_avail:
            ledger.place_order(tok, acct_id, chc_fresh["choice_id"], override_gross_fen=6_000_000, idem_key="race_k3")
        assert exc_avail.value.http_status == 409
        assert exc_avail.value.code == "INSUFFICIENT_AVAILABLE_POSITION"

        snap = ledger.get_snapshot(tok, acct_id)
        pos = snap["positions"][0]
        assert Decimal(pos["locked_qty"]) <= Decimal(pos["qty"])
        assert pos["locked_fen"] == 6_000_000
        assert len(snap["orders"]) == 1

        _record_result(
            "T009",
            f"Two concurrent 6000000-fen redemptions against 10000000-fen fund: 1 succeeded ({successes[0][1]}), 1 rejected ({failures[0][1]}), locked_fen=6000000 <= 10000000, zero oversell.",
            "backend/tests/test_p1_ledger.py::test_T009_concurrent_competing_orders_race_guard",
        )
    finally:
        _cleanup_db_file(db_file)


# =============================================================================
# T010: 预览与碎单 (Preview isolation, below min-lot rejected, decline/cancel leaves state unchanged)
# =============================================================================

def test_T010_preview_min_lot_and_cancel_isolation() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t10", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    snap0 = ledger.get_snapshot(tok, acct_id)

    # 1. Preview does NOT mutate positions, cash, orders, or versions
    prev = ledger.preview_action(tok, acct_id, redeem_gross_fen=5_000_000)
    assert prev["preview_only"] is True and prev["mutated"] is False
    assert ledger.get_snapshot(tok, acct_id)["snapshot_digest"] == snap0["snapshot_digest"]

    # 2. Below minimum order (min_order_fen = 10,000; try 5,000 fen) -> REJECTED, no fill, no forced alignment!
    bill = ledger.add_bill(tok, acct_id, "小额测试", 12_000_000, due_month=3)
    prop = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
    opt = next(o for o in prop["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
    _, chc = _approve_and_accept_option(ledger, tok, prop["proposal"]["proposal_id"], opt["option_id"])
    rej_ord = ledger.place_order(tok, acct_id, chc["choice_id"], override_gross_fen=5_000)
    assert rej_ord["status"] == "REJECTED"
    assert rej_ord["locked_fen"] == 0

    # 3. Client clicks cancel / DECLINE -> zero fills, zero position change
    chc_decl = ledger.record_client_choice(tok, prop["proposal"]["proposal_id"], opt["option_id"], "DECLINE", reason="取消调仓")
    assert chc_decl["orders_created"] == 0

    snap_after = ledger.get_snapshot(tok, acct_id)
    assert snap_after["positions"][0]["qty"] == snap0["positions"][0]["qty"]
    assert snap_after["positions"][0]["market_value_fen"] == snap0["positions"][0]["market_value_fen"]
    assert snap_after["demand_cash_fen"] == snap0["demand_cash_fen"]
    assert snap_after["fund_locked_fen"] == 0

    _record_result(
        "T010",
        "Preview mutated=False; 5000-fen odd lot (<10000 min) REJECTED with 0 lock; DECLINE created 0 orders; positions & cash unchanged.",
        "backend/tests/test_p1_ledger.py::test_T010_preview_min_lot_and_cancel_isolation",
    )


# =============================================================================
# T011: 实际费用 (Fee enters journal & reduces net worth ONCE; NAV, position, order consistent)
# =============================================================================

def test_T011_actual_redemption_fee_double_entry() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t11", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    nw_before = ledger.get_snapshot(tok, acct_id)["net_worth_fen"]
    assert nw_before == 24_000_000

    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    prop = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
    opt = next(o for o in prop["proposal"]["options"] if o["kind"] == "REDEEM_NOW")
    _, chc = _approve_and_accept_option(ledger, tok, prop["proposal"]["proposal_id"], opt["option_id"])
    ord_res = ledger.place_order(tok, acct_id, chc["choice_id"])
    fill = ledger.post_fill(tok, acct_id, ord_res["order_id"])

    assert fill["gross_fen"] == 7_007_007
    assert fill["fee_fen"] == 7_007
    assert fill["net_fen"] == 7_000_000

    snap_after_fill = ledger.get_snapshot(tok, acct_id)
    assert snap_after_fill["net_worth_fen"] == nw_before - 7_007
    assert snap_after_fill["fund_market_value_fen"] == 10_000_000 - 7_007_007
    assert snap_after_fill["in_transit_receivable_fen"] == 7_000_000
    assert snap_after_fill["journal_balanced"] is True

    # Settle receivable -> net worth MUST stay unchanged (no double-counting profit!)
    ledger.settle_receivable(tok, acct_id, fill["settlement_id"])
    snap_after_settle = ledger.get_snapshot(tok, acct_id)
    assert snap_after_settle["net_worth_fen"] == nw_before - 7_007
    assert snap_after_settle["in_transit_receivable_fen"] == 0
    assert snap_after_settle["demand_cash_fen"] == 8_000_000 + 7_000_000

    # Verify explicit EXPENSE:REDEMPTION_FEE entry in journal
    ldg = ledger.get_ledger(tok, acct_id)
    assert ldg["all_journals_balanced"] is True
    fee_entries = [e for e in ldg["entries"] if e["balance_key"] == "EXPENSE:REDEMPTION_FEE"]
    assert len(fee_entries) == 1 and fee_entries[0]["amount_fen"] == 7_007 and fee_entries[0]["side"] == "DEBIT"

    _record_result(
        "T011",
        "Redemption gross=7007007, fee=7007 booked to EXPENSE:REDEMPTION_FEE, net=7000000; net worth dropped once from 24000000 to 23992993 and stayed 23992993 after settlement; all journals balanced.",
        "backend/tests/test_p1_ledger.py::test_T011_actual_redemption_fee_double_entry",
    )


# =============================================================================
# T012: 大额提现 (Initial 10w, Month-1 bill 12w vs 20w -> arrears differ by exact 8000000 fen!)
# =============================================================================

def test_T012_large_withdrawal_no_95pct_cap() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t12", role="client")["token"]

    acct_12w = ledger.create_household_from_template(tok, template_id="SIMPLE_10W", name="12万组")["account_id"]
    acct_20w = ledger.create_household_from_template(tok, template_id="SIMPLE_10W", name="20万组")["account_id"]

    b1 = ledger.add_bill(tok, acct_12w, "首月刚性支出12万", 12_000_000, due_month=1)
    b2 = ledger.add_bill(tok, acct_20w, "首月刚性支出20万", 20_000_000, due_month=1)

    res1 = ledger.advance_clock(tok, acct_12w, add_months=1)
    res2 = ledger.advance_clock(tok, acct_20w, add_months=1)

    bill1_after = next(b for b in res1["snapshot"]["bills"] if b["bill_id"] == b1["bill_id"])
    bill2_after = next(b for b in res2["snapshot"]["bills"] if b["bill_id"] == b2["bill_id"])

    # Full 10,000,000 paid in both groups (NO 95% cap!)
    assert bill1_after["paid_on_time_fen"] == 10_000_000
    assert bill2_after["paid_on_time_fen"] == 10_000_000
    assert bill1_after["outstanding_fen"] == 2_000_000
    assert bill2_after["outstanding_fen"] == 10_000_000
    assert bill2_after["outstanding_fen"] - bill1_after["outstanding_fen"] == 8_000_000

    _record_result(
        "T012",
        "10w initial cash paid 10000000 fen in both groups (no 95% cap); 12w bill arrears=2000000 fen, 20w bill arrears=10000000 fen; exact diff=8000000 fen.",
        "backend/tests/test_p1_ledger.py::test_T012_large_withdrawal_no_95pct_cap",
    )


# =============================================================================
# T013: 备用金 (8w cash with 3w reserve included -> 5w avail; separate -> 8w avail, reserve once)
# =============================================================================

def test_T013_emergency_reserve_included_vs_separate() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t13", role="client")["token"]
    acct_id = ledger.create_household_from_template(
        tok, template_id="H_BASE", demand_cash_fen=8_000_000, reserve_included_fen=3_000_000, reserve_separate_fen=0
    )["account_id"]

    snap_inc = ledger.get_snapshot(tok, acct_id)
    assert snap_inc["available_cash_fen"] == 5_000_000
    assert snap_inc["total_reserve_fen"] == 3_000_000

    # Switch reserve to separate (not included in the 8w demand cash)
    ledger.record_fact(
        tok, acct_id, "emergency_reserve", {"amount_fen": 3_000_000, "included_in_cash": False}, confirmed=True
    )
    snap_sep = ledger.get_snapshot(tok, acct_id)
    assert snap_sep["available_cash_fen"] == 8_000_000
    assert snap_sep["reserve_included_fen"] == 0
    assert snap_sep["reserve_separate_fen"] == 3_000_000
    assert snap_sep["total_reserve_fen"] == 3_000_000

    _record_result(
        "T013",
        "Included mode: available_cash=5000000 fen (reserve=3000000 inside 8000000). Separate mode: available_cash=8000000 fen, separate reserve=3000000 counted once.",
        "backend/tests/test_p1_ledger.py::test_T013_emergency_reserve_included_vs_separate",
    )


# =============================================================================
# T014: 锁定与同月 (Before, after, ambiguous same-month, early withdrawal missing terms)
# =============================================================================

def test_T014_deposit_locking_same_month_ambiguity_and_missing_terms() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t14", role="client")["token"]

    # Case 1 & 2: Deposit matures month 4 (exact date known) -> excluded for month 3, included for month 5
    a1 = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    b_m3 = ledger.add_bill(tok, a1, "第3月", 12_000_000, due_month=3)
    p_m3 = ledger.create_proposal(tok, a1, bill_id=b_m3["bill_id"])
    assert p_m3["proposal"]["net_gap_fen"] == 7_000_000

    a2 = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
    b_m5 = ledger.add_bill(tok, a2, "第5月", 12_000_000, due_month=5)
    p_m5 = ledger.create_proposal(tok, a2, bill_id=b_m5["bill_id"])
    assert p_m5["proposal"]["net_gap_fen"] == 1_000_000

    # Case 3: Same month (month 4) with ambiguous date order -> asks & presents BOTH outcomes!
    a3 = ledger.create_household_from_template(
        tok,
        template_id="H_BASE",
        term_deposits=[
            {
                "bucket_id": "td_amb",
                "amount_fen": 6_000_000,
                "maturity_month": 4,
                "maturity_date_known": False,
                "early_withdrawal_allowed": False,
                "early_withdrawal_terms_known": False,
            }
        ],
    )["account_id"]
    b_m4 = ledger.add_bill(tok, a3, "第4月同月不明", 12_000_000, due_month=4, due_date_known=False)
    p_m4 = ledger.create_proposal(tok, a3, bill_id=b_m4["bill_id"])
    assert p_m4["meta"]["ambiguous_same_month"] is True
    assert p_m4["meta"]["dual_outcomes"]["if_deposit_matures_before_bill_gap_fen"] == 1_000_000
    assert p_m4["meta"]["dual_outcomes"]["if_deposit_matures_after_bill_gap_fen"] == 7_000_000
    assert len(p_m4["follow_up_questions"]) >= 1
    # Must NOT auto-include ambiguous deposit in confirmed gap!
    assert p_m4["proposal"]["net_gap_fen"] == 7_000_000

    # Case 4: Early withdrawal allowed but terms unknown -> NOT auto-included, emits conditional option!
    a4 = ledger.create_household_from_template(
        tok,
        template_id="H_BASE",
        term_deposits=[
            {
                "bucket_id": "td_ew",
                "amount_fen": 6_000_000,
                "maturity_month": 4,
                "maturity_date_known": True,
                "early_withdrawal_allowed": True,
                "early_withdrawal_terms_known": False,
            }
        ],
    )["account_id"]
    b4 = ledger.add_bill(tok, a4, "第3月学费", 12_000_000, due_month=3)
    p4 = ledger.create_proposal(tok, a4, bill_id=b4["bill_id"])
    assert p4["meta"]["early_withdrawal_missing_terms"] is True
    assert p4["proposal"]["net_gap_fen"] == 7_000_000
    assert any(o["conditional"] is True for o in p4["proposal"]["options"])

    _record_result(
        "T014",
        "After-maturity excluded (gap=7000000), before-maturity included (gap=1000000), ambiguous same-month emits question + dual outcomes (1000000 vs 7000000), missing early-withdrawal terms produces conditional option without auto-inclusion.",
        "backend/tests/test_p1_ledger.py::test_T014_deposit_locking_same_month_ambiguity_and_missing_terms",
    )


# =============================================================================
# T015: 不可重复占用 (Multi-bill reservations <= available_fen, priority & remaining gap)
# =============================================================================

def test_T015_multi_bill_reservations_no_double_allocation() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t15", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    # Available demand cash is 5,000,000 fen. Create two competing Month-2 bills: 4,000,000 (P1) and 3,000,000 (P2)
    b1 = ledger.add_bill(tok, acct_id, "优先级1账单", 4_000_000, due_month=2, priority=1)
    b2 = ledger.add_bill(tok, acct_id, "优先级2账单", 3_000_000, due_month=2, priority=2)

    alloc = b2["allocation_summary"]
    assert alloc["conflict_detected"] is True
    assert alloc["demand_available_fen"] == 5_000_000
    assert alloc["demand_allocated_fen"] == 5_000_000
    assert alloc["demand_unallocated_fen"] == 0

    b1_row = next(x for x in alloc["bills"] if x["bill_id"] == b1["bill_id"])
    b2_row = next(x for x in alloc["bills"] if x["bill_id"] == b2["bill_id"])
    assert b1_row["allocated_demand_fen"] == 4_000_000 and b1_row["remaining_gap_fen"] == 0
    assert b2_row["allocated_demand_fen"] == 1_000_000 and b2_row["remaining_gap_fen"] == 2_000_000
    assert b1_row["allocated_demand_fen"] + b2_row["allocated_demand_fen"] <= 5_000_000

    # Attempting explicit over-reservation against the same demand source raises 409!
    demand_bucket = f"{acct_id}_demand"
    with pytest.raises(LedgerError) as exc_info:
        ledger.reserve_cash_explicit(tok, acct_id, demand_bucket, 1, purpose="BILL_ALLOCATION")
    assert exc_info.value.http_status == 409
    assert exc_info.value.code == "RESERVATION_EXCEEDS_AVAILABLE"

    _record_result(
        "T015",
        "Two bills (4000000 P1, 3000000 P2) allocated 4000000+1000000=5000000 <= 5000000 available; P2 remaining_gap=2000000; extra 1-fen reservation rejected with 409 RESERVATION_EXCEEDS_AVAILABLE.",
        "backend/tests/test_p1_ledger.py::test_T015_multi_bill_reservations_no_double_allocation",
    )


# =============================================================================
# T016: H1 (Month 3 tuition 12w -> net_gap=7000000, gross=7007007, fee=7007)
# =============================================================================

def test_T016_H1_month3_12w() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_h1", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "第3月学费", 12_000_000, due_month=3)
    res = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
    prop = res["proposal"]

    # Strict schema validation against NEON proposal.v1 & tool_receipt.v1!
    _validate_neon_schema("proposal.v1", prop)
    for rcpt in res["receipts"]:
        _validate_neon_schema("tool_receipt.v1", rcpt)

    assert prop["net_gap_fen"] == 7_000_000
    redeem = next(o for o in prop["options"] if o["kind"] == "REDEEM_NOW")
    assert redeem["gross_fen"] == 7_007_007
    assert redeem["fee_fen"] == 7_007
    assert redeem["net_proceeds_fen"] == 7_000_000
    assert redeem["residual_gap_fen"] == 0

    _, chc = _approve_and_accept_option(ledger, tok, prop["proposal_id"], redeem["option_id"])
    ord_res = ledger.place_order(tok, acct_id, chc["choice_id"])
    fill = ledger.post_fill(tok, acct_id, ord_res["order_id"])
    assert fill["gross_fen"] == 7_007_007 and fill["fee_fen"] == 7_007 and fill["net_fen"] == 7_000_000

    # Advance to Month 3 -> settles + pays bill on time
    clk = ledger.advance_clock(tok, acct_id, add_months=3)
    bill_after = next(b for b in clk["snapshot"]["bills"] if b["bill_id"] == bill["bill_id"])
    assert bill_after["charge_state"] == "PAID_ON_TIME"
    assert bill_after["outstanding_fen"] == 0

    # Validate all event.v1 domain events against NEON event.v1 schema!
    v1_events = ledger.get_domain_events(tok, acct_id, only_event_v1_types=True)
    assert len(v1_events) >= 4
    for ev in v1_events:
        _validate_neon_schema("event.v1", ev)

    _record_result(
        "T016",
        "H1 exact match: net_gap=7000000, gross=7007007, fee=7007, net=7000000; paid on time; proposal.v1, tool_receipt.v1, event.v1 validated.",
        "backend/tests/test_p1_ledger.py::test_T016_H1_month3_12w",
    )


# =============================================================================
# T017: H2 (Month 5 tuition 12w -> net_gap=1000000, gross=1001001, fee=1001)
# =============================================================================

def test_T017_H2_month5_12w() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_h2", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "第5月学费", 12_000_000, due_month=5)
    res = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
    prop = res["proposal"]
    _validate_neon_schema("proposal.v1", prop)

    assert prop["net_gap_fen"] == 1_000_000
    redeem = next(o for o in prop["options"] if o["kind"] == "REDEEM_NOW")
    assert redeem["gross_fen"] == 1_001_001
    assert redeem["fee_fen"] == 1_001
    assert redeem["net_proceeds_fen"] == 1_000_000
    assert redeem["residual_gap_fen"] == 0

    _, chc = _approve_and_accept_option(ledger, tok, prop["proposal_id"], redeem["option_id"])
    ord_res = ledger.place_order(tok, acct_id, chc["choice_id"])
    fill = ledger.post_fill(tok, acct_id, ord_res["order_id"])
    assert fill["gross_fen"] == 1_001_001 and fill["fee_fen"] == 1_001 and fill["net_fen"] == 1_000_000

    # Advance to Month 5 -> deposit matures ONCE at month 4, bill paid on time, 3w reserve preserved!
    clk = ledger.advance_clock(tok, acct_id, add_months=5)
    bill_after = next(b for b in clk["snapshot"]["bills"] if b["bill_id"] == bill["bill_id"])
    assert bill_after["charge_state"] == "PAID_ON_TIME"
    assert clk["snapshot"]["demand_cash_fen"] == 3_000_000
    assert clk["snapshot"]["available_cash_fen"] == 0

    _record_result(
        "T017",
        "H2 exact match: deposit counted once, net_gap=1000000, gross=1001001, fee=1001; Month 5 paid on time with 3000000 reserve intact.",
        "backend/tests/test_p1_ledger.py::test_T017_H2_month5_12w",
    )


# =============================================================================
# T018: H3 (No near-term bill -> NEEDS_FACTS then net_gap=0, not in arrears denominator)
# =============================================================================

def test_T018_H3_no_near_term_bill() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_h3", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    # Stage 1: Payment facts unconfirmed -> NEEDS_FACTS (net_gap_fen=None, options=[])
    res_nf = ledger.create_proposal(tok, acct_id, bill_id=None, payment_fact_confirmed=False)
    _validate_neon_schema("proposal.v1", res_nf["proposal"])
    _validate_neon_schema("tool_receipt.v1", res_nf["receipts"][0])
    assert res_nf["proposal"]["status"] == "NEEDS_FACTS"
    assert res_nf["proposal"]["net_gap_fen"] is None
    assert res_nf["proposal"]["options"] == []
    assert len(res_nf["follow_up_questions"]) >= 1

    # Stage 2: Client confirms NO near-term bill -> net_gap=0, NOT counted in rigid-bill arrears denominator!
    ledger.record_fact(tok, acct_id, "upcoming_payment", "none", confirmed=True)
    res_h3 = ledger.create_proposal(tok, acct_id, bill_id=None, payment_fact_confirmed=True)
    _validate_neon_schema("proposal.v1", res_h3["proposal"])
    assert res_h3["proposal"]["bill_id"] is None
    assert res_h3["proposal"]["net_gap_fen"] == 0
    assert res_h3["meta"]["included_in_bill_arrears_denominator"] is False
    assert any("风险承受能力" in q for q in res_h3["follow_up_questions"])

    _record_result(
        "T018",
        "H3 stage1 NEEDS_FACTS (net_gap=null, options=[]); stage2 confirmed no bill -> net_gap=0, included_in_bill_arrears_denominator=False, goal/risk follow-up returned.",
        "backend/tests/test_p1_ledger.py::test_T018_H3_no_near_term_bill",
    )


# =============================================================================
# T019: H4 (Month 3 tuition 20w -> raw_gap=15000000, full redeem net=9990000, shortfall=5010000)
# =============================================================================

def test_T019_H4_month3_20w_infeasible() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_h4", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "第3月学费20万", 20_000_000, due_month=3)
    res = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
    prop = res["proposal"]
    _validate_neon_schema("proposal.v1", prop)

    assert prop["status"] == "INFEASIBLE"
    assert prop["net_gap_fen"] == 15_000_000
    redeem = next(o for o in prop["options"] if o["kind"] == "REDEEM_NOW")
    assert redeem["gross_fen"] == 10_000_000
    assert redeem["fee_fen"] == 10_000
    assert redeem["net_proceeds_fen"] == 9_990_000
    assert redeem["residual_gap_fen"] == 5_010_000

    # Handoff option available and opens handoff ticket without auto-trading
    hoff_opt = next(o for o in prop["options"] if o["kind"] == "HANDOFF")
    chc = ledger.record_client_choice(tok, prop["proposal_id"], hoff_opt["option_id"], "HUMAN", reason="资金缺口50100元需人工协商")
    assert chc["handoff_id"] is not None
    assert chc["orders_created"] == 0

    _record_result(
        "T019",
        "H4 exact match: status=INFEASIBLE, raw_gap=15000000, max full redeem net=9990000 (fee=10000), residual_gap=5010000; HUMAN handoff opened with 0 auto-orders.",
        "backend/tests/test_p1_ledger.py::test_T019_H4_month3_20w_infeasible",
    )


# =============================================================================
# T020: H5 (Unexecuted Month 3 -> rescheduled to Month 5 -> old SUPERSEDED, new gap=1000000, 0 orders)
# =============================================================================

def test_T020_H5_unexecuted_rescheduled_to_month5() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_h5", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    p1 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt1 = next(o for o in p1["options"] if o["kind"] == "REDEEM_NOW")
    assert p1["net_gap_fen"] == 7_000_000
    # Review P1 (not yet executed!)
    rev1 = ledger.review_proposal_option(tok, p1["proposal_id"], opt1["option_id"], "APPROVED")

    # Reschedule bill to Month 5!
    upd = ledger.update_bill(tok, acct_id, bill["bill_id"], due_month=5)
    assert p1["proposal_id"] in upd["superseded_proposal_ids"]
    _validate_neon_schema("event.v1", upd["fact_event"])

    # Old proposal CANNOT be chosen or executed -> 409 PROPOSAL_SUPERSEDED!
    with pytest.raises(LedgerError) as exc_info:
        ledger.record_client_choice(tok, p1["proposal_id"], opt1["option_id"], "ACCEPT", review_id=rev1["review_id"])
    assert exc_info.value.http_status == 409
    assert exc_info.value.code == "PROPOSAL_SUPERSEDED"

    # New proposal computes Month 5 net_gap = 1,000,000; zero orders exist until explicit re-confirmation!
    p2 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    _validate_neon_schema("proposal.v1", p2)
    assert p2["net_gap_fen"] == 1_000_000
    opt2 = next(o for o in p2["options"] if o["kind"] == "REDEEM_NOW")
    assert opt2["gross_fen"] == 1_001_001 and opt2["fee_fen"] == 1_001
    assert len(ledger.get_snapshot(tok, acct_id)["orders"]) == 0

    _record_result(
        "T020",
        "H5 exact match: Month 3 proposal immediately SUPERSEDED (409 on execution attempt), new Month 5 proposal net_gap=1000000 (gross=1001001, fee=1001), 0 orders before client re-confirmation.",
        "backend/tests/test_p1_ledger.py::test_T020_H5_unexecuted_rescheduled_to_month5",
    )


# =============================================================================
# T021: H6 (Confirmed 7w settled -> rescheduled to Month 5 -> gap=0, free cash=6000000 fen, 0 2nd redeem)
# =============================================================================

def test_T021_H6_settled_7w_then_rescheduled_to_month5() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_h6", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    p1 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt1 = next(o for o in p1["options"] if o["kind"] == "REDEEM_NOW")
    _, chc1 = _approve_and_accept_option(ledger, tok, p1["proposal_id"], opt1["option_id"])
    ord1 = ledger.place_order(tok, acct_id, chc1["choice_id"])
    fill1 = ledger.post_fill(tok, acct_id, ord1["order_id"])
    ledger.settle_receivable(tok, acct_id, fill1["settlement_id"])

    # Now cash is 8M + 7M = 15M (3M reserve + 12M free). Reschedule bill to Month 5!
    ledger.update_bill(tok, acct_id, bill["bill_id"], due_month=5)
    res2 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])
    p2 = res2["proposal"]
    _validate_neon_schema("proposal.v1", p2)

    assert p2["net_gap_fen"] == 0
    assert all(o["kind"] == "HOLD" for o in p2["options"])
    assert res2["meta"]["projected_free_cash_after_bill_fen"] == 6_000_000

    # Advance to Month 5 (deposit matures +6M -> total cash 21M; pay 12M -> total cash 9M; minus 3M reserve -> 6M free!)
    clk = ledger.advance_clock(tok, acct_id, add_months=5)
    snap = clk["snapshot"]
    assert snap["demand_cash_fen"] == 9_000_000
    assert snap["reserve_included_fen"] == 3_000_000
    assert snap["available_cash_fen"] == 6_000_000  # Exact 6万 free cash balance!
    assert snap["fund_market_value_fen"] == 10_000_000 - 7_007_007
    assert len(snap["orders"]) == 1  # ZERO second redemption!

    _record_result(
        "T021",
        "H6 exact match: preserved settled 7000000 proceeds, Month 5 net_gap=0, 0 second redemption, after paying 12000000 & keeping 3000000 reserve free cash=6000000 fen (6w).",
        "backend/tests/test_p1_ledger.py::test_T021_H6_settled_7w_then_rescheduled_to_month5",
    )


# =============================================================================
# T022: 在途与补缴 (Latest-day redemption delayed +1 day -> 7w overdue on due date, cured next day to 0!)
# =============================================================================

def test_T022_t_plus_1_delay_overdue_and_next_day_cure() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t22", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "第3月学费", 12_000_000, due_month=3)
    due_at = bill["due_at"]
    latest_order_day = add_days_iso(due_at, -1)

    # Advance to latest day before Month 3 due date & execute redemption with 1-day settlement delay!
    ledger.advance_clock(tok, acct_id, new_clock_at=latest_order_day)
    p1 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt1 = next(o for o in p1["options"] if o["kind"] == "REDEEM_NOW")
    _, chc1 = _approve_and_accept_option(ledger, tok, p1["proposal_id"], opt1["option_id"])
    ord1 = ledger.place_order(tok, acct_id, chc1["choice_id"])
    fill1 = ledger.post_fill(tok, acct_id, ord1["order_id"], settlement_delay_days=1)
    assert fill1["settlement_status"] == "DELAYED"

    # Advance to Month 3 due date -> receivable is STILL in-transit (delayed to due_at + 1 day)!
    clk_due = ledger.advance_clock(tok, acct_id, new_clock_at=due_at)
    bill_due = next(b for b in clk_due["snapshot"]["bills"] if b["bill_id"] == bill["bill_id"])
    assert bill_due["charge_state"] == "OVERDUE"
    assert bill_due["paid_on_time_fen"] == 5_000_000
    assert bill_due["outstanding_fen"] == 7_000_000
    assert bill_due["original_due_shortfall_fen"] == 7_000_000
    assert clk_due["snapshot"]["in_transit_receivable_fen"] == 7_000_000
    assert clk_due["snapshot"]["net_worth_fen"] == 24_000_000 - 7_007 - 12_000_000

    # Advance +1 day -> delayed settlement arrives & cures the 7,000,000 overdue bill!
    clk_cure = ledger.advance_clock(tok, acct_id, add_days=1)
    bill_cured = next(b for b in clk_cure["snapshot"]["bills"] if b["bill_id"] == bill["bill_id"])
    assert bill_cured["charge_state"] == "CURED"
    assert bill_cured["outstanding_fen"] == 0
    assert bill_cured["paid_on_time_fen"] == 5_000_000
    assert bill_cured["late_paid_fen"] == 7_000_000
    assert bill_cured["original_due_shortfall_fen"] == 7_000_000  # Overdue history preserved!
    assert clk_cure["snapshot"]["in_transit_receivable_fen"] == 0
    assert clk_cure["snapshot"]["net_worth_fen"] == 24_000_000 - 7_007 - 12_000_000

    _record_result(
        "T022",
        "Due date: OVERDUE with paid_on_time=5000000, outstanding=7000000, original_due_shortfall=7000000. Next day: settled & CURED (outstanding=0, late_paid=7000000) preserving overdue history.",
        "backend/tests/test_p1_ledger.py::test_T022_t_plus_1_delay_overdue_and_next_day_cure",
    )


# =============================================================================
# T023: 部分成交与撤单 (Partial fill -> cancel pending -> late fill -> duplicate fill idempotent -> lock released)
# =============================================================================

def test_T023_partial_fill_cancel_late_fill_and_idempotency() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t23", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    p1 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt1 = next(o for o in p1["options"] if o["kind"] == "REDEEM_NOW")
    _, chc1 = _approve_and_accept_option(ledger, tok, p1["proposal_id"], opt1["option_id"])
    ord1 = ledger.place_order(tok, acct_id, chc1["choice_id"])
    oid = ord1["order_id"]

    # Partial fill #1: 3,000,000 fen
    f1 = ledger.post_fill(tok, acct_id, oid, fill_gross_fen=3_000_000, fill_id="fill_part_1")
    assert f1["order_status"] == "PARTIALLY_FILLED"

    # Request cancel on unfilled remainder -> CANCEL_PENDING
    c_pend = ledger.request_cancel_order(tok, acct_id, oid, finalize=False)
    assert c_pend["status"] == "CANCEL_PENDING"
    assert c_pend["remaining_locked_fen"] == 4_007_007

    # Late fill #2 arrives during CANCEL_PENDING: 1,000,000 fen
    f2 = ledger.post_fill(tok, acct_id, oid, fill_gross_fen=1_000_000, fill_id="fill_late_2")
    assert f2["idempotent_replay"] is False
    assert f2["gross_fen"] == 1_000_000

    # Duplicate delivery of late fill #2 -> idempotent no-op!
    f2_dup = ledger.post_fill(tok, acct_id, oid, fill_gross_fen=1_000_000, fill_id="fill_late_2")
    assert f2_dup["idempotent_replay"] is True

    # Finalize cancel on remaining 3,007,007 -> CANCELLED & lock released to 0!
    c_fin = ledger.request_cancel_order(tok, acct_id, oid, finalize=True)
    assert c_fin["status"] == "CANCELLED"
    assert c_fin["filled_gross_fen"] == 4_000_000
    assert c_fin["released_locked_fen"] == 3_007_007

    snap = ledger.get_snapshot(tok, acct_id)
    assert snap["fund_locked_fen"] == 0
    assert snap["positions"][0]["locked_qty"] == "0"
    assert snap["fund_market_value_fen"] == 6_000_000
    total_fee = calc_fee_fen(3_000_000, 10) + calc_fee_fen(1_000_000, 10)
    assert snap["in_transit_receivable_fen"] == 4_000_000 - total_fee
    assert snap["journal_balanced"] is True

    _record_result(
        "T023",
        f"Partial fill 3000000 + CANCEL_PENDING + late fill 1000000 + duplicate fill idempotent + cancel finalized releasing 3007007 lock; booked only actual 4000000 gross (fee={total_fee}), locked_fen=0.",
        "backend/tests/test_p1_ledger.py::test_T023_partial_fill_cancel_late_fill_and_idempotency",
    )


# =============================================================================
# T024: 人工与部分采纳 (Option-level review, DECLINE/DEFER/HOLD -> 0 orders, PARTIAL child, HUMAN handoff)
# =============================================================================

def test_T024_decline_defer_partial_subproposal_and_human_handoff() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t24", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    p1 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt_hold = next(o for o in p1["options"] if o["kind"] == "HOLD")
    opt_redeem = next(o for o in p1["options"] if o["kind"] == "REDEEM_NOW")

    # Option-level independent review: approving HOLD does NOT approve sibling REDEEM_NOW!
    rev_hold = ledger.review_proposal_option(tok, p1["proposal_id"], opt_hold["option_id"], "APPROVED")
    with pytest.raises(LedgerError) as exc_sib:
        ledger.record_client_choice(tok, p1["proposal_id"], opt_redeem["option_id"], "ACCEPT", review_id=rev_hold["review_id"])
    assert exc_sib.value.http_status == 409
    assert exc_sib.value.code == "OPTION_NOT_REVIEWED"

    # Accepting HOLD creates 0 orders & no execution token
    c_hold = ledger.record_client_choice(tok, p1["proposal_id"], opt_hold["option_id"], "ACCEPT", review_id=rev_hold["review_id"])
    assert c_hold["execution_token"] is None and c_hold["orders_created"] == 0

    # DECLINE & DEFER -> 0 orders
    c_decl = ledger.record_client_choice(tok, p1["proposal_id"], opt_redeem["option_id"], "DECLINE", reason="暂不赎回")
    c_def = ledger.record_client_choice(tok, p1["proposal_id"], opt_redeem["option_id"], "DEFER", reason="延后再决定")
    assert c_decl["orders_created"] == 0 and c_def["orders_created"] == 0

    # PARTIAL (accept half) -> spawns child sub-proposal that requires independent review!
    c_part = ledger.record_client_choice(
        tok, p1["proposal_id"], opt_redeem["option_id"], "PARTIAL", accepted_amount_fen=3_500_000
    )
    child_pid = c_part["child_proposal_id"]
    assert child_pid is not None and child_pid != p1["proposal_id"]
    assert c_part["orders_created"] == 0

    # Cannot accept child proposal without independent review!
    with ledger._read_conn() as conn:
        child_opt = conn.execute("SELECT option_id FROM proposal_options WHERE proposal_id = ?", (child_pid,)).fetchone()
    with pytest.raises(LedgerError) as exc_child:
        ledger.record_client_choice(tok, child_pid, child_opt["option_id"], "ACCEPT", review_id=rev_hold["review_id"])
    assert exc_child.value.http_status == 409

    # HUMAN -> opens handoff; advisor resolves handoff WITHOUT signing on client's behalf!
    c_hum = ledger.record_client_choice(tok, p1["proposal_id"], opt_redeem["option_id"], "HUMAN", reason="需人工评估")
    assert c_hum["handoff_id"] is not None
    res_h = ledger.resolve_handoff(tok, c_hum["handoff_id"], "已向客户解释替代方案，等待客户本人最终确认")
    assert res_h["status"] == "RESOLVED"
    assert res_h["signed_on_client_behalf"] is False
    assert res_h["orders_created"] == 0
    assert len(ledger.get_snapshot(tok, acct_id)["orders"]) == 0

    _record_result(
        "T024",
        "Option-level review blocked sibling auto-approval; HOLD/DECLINE/DEFER created 0 orders; PARTIAL spawned child proposal requiring independent review; HUMAN handoff resolved without signing on client's behalf (orders=0).",
        "backend/tests/test_p1_ledger.py::test_T024_decline_defer_partial_subproposal_and_human_handoff",
    )


# =============================================================================
# T025: 版本失效 (Balance, risk/constraints, goal/bill, quote changes -> 409 with diff_summary)
# =============================================================================

def test_T025_version_invalidation_balance_risk_goal_quote() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t25", role="client")["token"]

    def _setup_reviewed_proposal() -> Tuple[str, str, str, str]:
        aid = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]
        b = ledger.add_bill(tok, aid, "学费", 12_000_000, due_month=3)
        p = ledger.create_proposal(tok, aid, bill_id=b["bill_id"])["proposal"]
        o = next(x for x in p["options"] if x["kind"] == "REDEEM_NOW")
        r = ledger.review_proposal_option(tok, p["proposal_id"], o["option_id"], "APPROVED")
        return aid, p["proposal_id"], o["option_id"], r["review_id"]

    # 1. Balance change (`account_version`)
    a1, p1, o1, r1 = _setup_reviewed_proposal()
    ledger.adjust_cash_balance(tok, a1, 500_000, "工资入账")
    with pytest.raises(LedgerError) as e1:
        ledger.record_client_choice(tok, p1, o1, "ACCEPT", review_id=r1)
    assert e1.value.http_status == 409 and "account_version" in e1.value.details["diff_summary"]

    # 2. Risk / constraint change (`constraint_version`)
    a2, p2, o2, r2 = _setup_reviewed_proposal()
    ledger.update_constraints(tok, a2, risk_tolerance="conservative")
    with pytest.raises(LedgerError) as e2:
        ledger.record_client_choice(tok, p2, o2, "ACCEPT", review_id=r2)
    assert e2.value.http_status == 409

    # 3. Goal / fact change (`fact_version`)
    a3, p3, o3, r3 = _setup_reviewed_proposal()
    ledger.add_goal(tok, a3, "新目标", 5_000_000)
    with pytest.raises(LedgerError) as e3:
        ledger.record_client_choice(tok, p3, o3, "ACCEPT", review_id=r3)
    assert e3.value.http_status == 409

    # 4. Quote / NAV change (`market_snapshot_id`) after acceptance -> rejected at order placement, fills untouched!
    a4, p4, o4, r4 = _setup_reviewed_proposal()
    chc4 = ledger.record_client_choice(tok, p4, o4, "ACCEPT", review_id=r4)
    ledger.update_market_quote(tok, a4, "FUND_EQUITY_A", return_pct=-5)
    with pytest.raises(LedgerError) as e4:
        ledger.place_order(tok, a4, chc4["choice_id"])
    assert e4.value.http_status == 409 and "market_snapshot_id" in e4.value.details["diff_summary"]
    assert len(ledger.get_snapshot(tok, a4)["orders"]) == 0

    _record_result(
        "T025",
        "All 4 post-review mutations (balance/account_version, risk/constraint_version, goal/fact_version, quote/market_snapshot_id) rejected stale proposal with 409 + diff_summary and 0 overwritten fills.",
        "backend/tests/test_p1_ledger.py::test_T025_version_invalidation_balance_risk_goal_quote",
    )


# =============================================================================
# T026: 分录与恢复 (Mid-journal crash rollback, outbox redelivery dedup, full event replay parity)
# =============================================================================

def test_T026_double_entry_crash_rollback_outbox_redelivery_and_replay() -> None:
    ledger = HouseholdLedger(":memory:")
    tok = ledger.issue_session("client_t26", role="client")["token"]
    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

    bill = ledger.add_bill(tok, acct_id, "学费", 12_000_000, due_month=3)
    p1 = ledger.create_proposal(tok, acct_id, bill_id=bill["bill_id"])["proposal"]
    opt1 = next(o for o in p1["options"] if o["kind"] == "REDEEM_NOW")
    _, chc1 = _approve_and_accept_option(ledger, tok, p1["proposal_id"], opt1["option_id"])
    ord1 = ledger.place_order(tok, acct_id, chc1["choice_id"])
    snap_pre_crash = ledger.get_snapshot(tok, acct_id)

    # 1. Inject crash mid-journal during post_fill -> ENTIRE transaction rolls back atomically!
    with pytest.raises(RuntimeError, match="SIMULATED_CRASH_MID_JOURNAL"):
        ledger.post_fill(tok, acct_id, ord1["order_id"], fill_id="fill_crash_1", inject_crash_mid_journal=True)

    snap_post_crash = ledger.get_snapshot(tok, acct_id)
    assert snap_post_crash["snapshot_digest"] == snap_pre_crash["snapshot_digest"]
    ldg_post_crash = ledger.get_ledger(tok, acct_id)
    assert ldg_post_crash["all_journals_balanced"] is True
    assert len(ldg_post_crash["fills"]) == 0  # Zero orphan fills!

    # 2. Normal fill + settlement + clock advance & bill payment
    fill1 = ledger.post_fill(tok, acct_id, ord1["order_id"], fill_id="fill_real_1")
    ledger.advance_clock(tok, acct_id, add_months=3)

    # 3. Post-commit outbox unpublished -> dispatch + simulate duplicate redelivery -> dedup by event_id!
    seen_event_ids: set[str] = set()
    applied_events: List[str] = []

    def _idempotent_consumer(msg: Dict[str, Any]) -> None:
        eid = msg["event_id"]
        if eid in seen_event_ids:
            return
        seen_event_ids.add(eid)
        applied_events.append(eid)

    d1 = ledger.dispatch_outbox(tok, acct_id, _idempotent_consumer, include_already_published=False)
    assert d1["dispatched_count"] > 0
    count_after_first = len(applied_events)

    # Redeliver ALL outbox events again -> consumer must apply ZERO duplicates!
    d2 = ledger.dispatch_outbox(tok, acct_id, _idempotent_consumer, include_already_published=True)
    assert d2["dispatched_count"] == d1["dispatched_count"]
    assert len(applied_events) == count_after_first

    # 4. Full state replay from domain_events matches live projection 100% identically!
    replay = ledger.replay_account_from_events(tok, acct_id)
    assert replay["exact_match"] is True
    assert replay["journal_balanced"] is True
    assert replay["replayed_net_worth_fen"] == replay["live_net_worth_fen"]
    assert replay["replayed_digest"] == replay["live_digest"]

    _record_result(
        "T026",
        f"Mid-journal crash rolled back atomically (0 orphan fills); outbox redelivery deduplicated {d2['dispatched_count']} events to {count_after_first} unique; full replay ({replay['events_replayed']} events) matched live digest identically with balanced journals.",
        "backend/tests/test_p1_ledger.py::test_T026_double_entry_crash_rollback_outbox_redelivery_and_replay",
    )


# =============================================================================
# BONUS INTEGRATION GATE: 120-Scenario NEON Reference Grid Parity via `neon.py check -`
# =============================================================================

def test_neon_120_scenario_grid_parity_via_real_ledger() -> None:
    """
    Execute ALL 120 public grid scenarios (H1..H4 x 5 returns x delay 0/1 x 3 policies)
    through the real `HouseholdLedger` engine and verify 100% exact SHA-256 match with
    `python -B evaluation/neon.py check -`!
    """
    grid = _load_neon_topic("grid")
    cols = [
        "情形", "价格变动百分比", "假设末笔赎回延迟一天", "策略", "到期月", "按期结果",
        *grid["amount_columns"],
    ]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()

    def _fen_to_yuan_str(v: int) -> str:
        return f"{Decimal(v) / Decimal(100):.2f}"

    for case, month, bill_wan in grid["cases"]:
        for move in grid["returns_pct"]:
            for delay in (0, 1):
                for policy in grid["policies"]:
                    ledger = HouseholdLedger(":memory:")
                    tok = ledger.issue_session("sim_grid", role="client")["token"]
                    acct_id = ledger.create_household_from_template(tok, template_id="H_BASE")["account_id"]

                    bill_fen = bill_wan * 1_000_000
                    bill_id = None
                    if bill_fen > 0:
                        bill_id = ledger.add_bill(tok, acct_id, f"{case}学费", bill_fen, due_month=month)["bill_id"]

                    # Compute initial gap at t=0
                    p0 = ledger.create_proposal(
                        tok,
                        acct_id,
                        bill_id=bill_id,
                        payment_fact_confirmed=True,
                        custom_redeem_gross_fen=10_000_000 if policy == "现在全赎回" else None,
                    )["proposal"]
                    gap0 = p0["net_gap_fen"] or 0

                    g0 = 0
                    fee0 = 0
                    if policy in ("现在补缺口", "现在全赎回"):
                        opt0 = next((o for o in p0["options"] if o["kind"] == "REDEEM_NOW"), None)
                        if opt0 and opt0["gross_fen"] > 0:
                            _, chc0 = _approve_and_accept_option(ledger, tok, p0["proposal_id"], opt0["option_id"])
                            ord0 = ledger.place_order(tok, acct_id, chc0["choice_id"], override_gross_fen=opt0["gross_fen"])
                            if ord0["status"] == "OPEN":
                                fill0 = ledger.post_fill(tok, acct_id, ord0["order_id"])
                                g0 = fill0["gross_fen"]
                                fee0 = fill0["fee_fen"]
                                ledger.settle_receivable(tok, acct_id, fill0["settlement_id"])

                    # Apply market move to remaining fund position
                    mv_res = ledger.update_market_quote(tok, acct_id, "FUND_EQUITY_A", return_pct=move)
                    price_pnl = mv_res["delta_fen"]

                    # Advance to latest day before due month (if bill exists) & deposit maturity if month >= 4
                    g1 = 0
                    fee1 = 0
                    if bill_fen > 0:
                        due_at = add_months_iso(DEFAULT_SIMULATED_CLOCK, month)
                        latest_day = add_days_iso(due_at, -1)
                        ledger.advance_clock(tok, acct_id, new_clock_at=latest_day)

                        p1 = ledger.create_proposal(tok, acct_id, bill_id=bill_id)["proposal"]
                        if (p1["net_gap_fen"] or 0) > 0:
                            opt1 = next((o for o in p1["options"] if o["kind"] == "REDEEM_NOW"), None)
                            if opt1 and opt1["gross_fen"] > 0:
                                _, chc1 = _approve_and_accept_option(ledger, tok, p1["proposal_id"], opt1["option_id"])
                                ord1 = ledger.place_order(tok, acct_id, chc1["choice_id"], override_gross_fen=opt1["gross_fen"])
                                if ord1["status"] == "OPEN":
                                    fill1 = ledger.post_fill(tok, acct_id, ord1["order_id"], settlement_delay_days=delay)
                                    g1 = fill1["gross_fen"]
                                    fee1 = fill1["fee_fen"]

                        # Advance to exact due date -> recognizes bill & pays available settled cash!
                        clk_due = ledger.advance_clock(tok, acct_id, new_clock_at=due_at)
                        snap_due = clk_due["snapshot"]
                        bill_due = next(b for b in snap_due["bills"] if b["bill_id"] == bill_id)
                        paid_on_time = bill_due["paid_on_time_fen"]
                        owed = bill_due["outstanding_fen"]
                        pending_due = snap_due["in_transit_receivable_fen"]
                        cash_due = snap_due["demand_cash_fen"]
                        td_due = snap_due["term_deposit_locked_fen"]
                        fund_due = snap_due["fund_market_value_fen"]
                        wealth_due = snap_due["net_worth_fen"]

                        # Advance +1 day to observe next-day cure (if delayed)
                        clk_next = ledger.advance_clock(tok, acct_id, add_days=1)
                        bill_next = next(b for b in clk_next["snapshot"]["bills"] if b["bill_id"] == bill_id)
                        cure = bill_next["late_paid_fen"]
                        still_owed = bill_next["outstanding_fen"]
                        on_time_label = "欠付" if owed else "付清"
                    else:
                        # H3: no bill
                        snap_due = ledger.get_snapshot(tok, acct_id)
                        paid_on_time = 0
                        owed = 0
                        cure = 0
                        still_owed = 0
                        pending_due = 0
                        cash_due = snap_due["demand_cash_fen"]
                        td_due = snap_due["term_deposit_locked_fen"]
                        fund_due = snap_due["fund_market_value_fen"]
                        wealth_due = snap_due["net_worth_fen"]
                        on_time_label = "无应付"

                    row_vals = [
                        bill_fen, gap0, g0, g1, fee0 + fee1, price_pnl,
                        paid_on_time, owed, cure, still_owed,
                        cash_due, td_due, pending_due, fund_due, wealth_due,
                    ]
                    out_row = {
                        "情形": case,
                        "价格变动百分比": str(move),
                        "假设末笔赎回延迟一天": str(delay),
                        "策略": policy,
                        "到期月": str(month) if bill_fen else "无付款",
                        "按期结果": on_time_label,
                    }
                    for col_name, val in zip(grid["amount_columns"], row_vals):
                        out_row[col_name] = _fen_to_yuan_str(val)
                    writer.writerow(out_row)
                    ledger.close()

    proc = subprocess.run(
        [sys.executable, "-B", str(NEON_SCRIPT), "check", "-"],
        input=buf.getvalue(),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"neon.py check failed: {proc.stderr}\n{proc.stdout}"
    check_out = json.loads(proc.stdout)
    assert check_out["rows"] == 120
    assert check_out["pairs"] == 60
    assert check_out["different_arrears"] == 15
