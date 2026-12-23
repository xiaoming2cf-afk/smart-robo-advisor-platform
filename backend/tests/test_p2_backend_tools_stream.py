"""
Aurelia Wealth · 曜金智投 — Phase P2 Backend Verification Suite (`T029`, `T032`, `T033`, `T034`, `T035`, `T036`).

Verifies:
  - T029: Chat grounded candidate actions (`candidateOnly=True`), zero fabricated actions/fills when offline (`model_unavailable`), and legacy `test_api.py` compatibility.
  - T032: Bidirectional field mapping between all 6+1 training tools and canonical registry tools, preserving `deposit_early_withdrawable`, `early_withdrawal_terms`, `reserve_included_in_cash`, `maturity_month`, plus `tool_receipt.v1` Draft 2020-12 JSON Schema validation; exports `evaluation/p2_tool_mapping.json`.
  - T033: Treasury spread & unit precision (`4.37% - 4.34% -> 3 bp == 0.03 percentage points`; `tenYearPct=null -> status='missing', result=None`).
  - T034: Strict evidence ownership validator (`verify_evidence_attribution`) rejecting cross-household, cross-request, expired/stale, wrong-date, and same-tool-name mismatched receipts.
  - T035: Structured human handoff tickets (`POST /api/v2/handoffs`) for all 3 scenarios (`infeasible`, `settlement_conflict`, `risk_contradiction`) with facts, client quote, filled vs cancellable orders, next question, deadline, and `can_bypass_client_choice=False`.
  - T036: Resumable SSE event stream (`GET /api/v2/stream`) with `Last-Event-ID` / `after_seq` reconnection recovery (0 lost, 0 duplicates) and strict `(household_id, account_id, branch_id)` isolation on rapid household switch.

Exports:
  - `evaluation/p2_tool_mapping.json`
  - `evaluation/p2_backend_results.json`
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import jsonschema
from fastapi.testclient import TestClient

from backend.main import app
from backend.memory.household_ledger import HouseholdLedger, set_default_ledger
from backend.tools.registry import (
    TRAINING_TOOL_MAPPINGS,
    execute_tool_call,
    export_bidirectional_tool_mapping,
    map_canonical_to_training,
    map_training_to_canonical,
    query_treasury_spread,
    verify_evidence_attribution,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "evaluation"
P2_MAPPING_PATH = EVAL_DIR / "p2_tool_mapping.json"
P2_RESULTS_PATH = EVAL_DIR / "p2_backend_results.json"

client = TestClient(app)


def _load_neon_schema(name: str) -> Dict[str, Any]:
    out = subprocess.check_output(
        [sys.executable, "-B", str(EVAL_DIR / "neon.py"), name],
        text=True,
        encoding="utf-8",
    )
    return json.loads(out)


def _record_result(case_id: str, observed: Dict[str, Any], evidence: str) -> None:
    existing: Dict[str, Dict[str, Any]] = {}
    if P2_RESULTS_PATH.exists():
        try:
            loaded = json.loads(P2_RESULTS_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                for item in loaded:
                    if isinstance(item, dict) and "id" in item:
                        existing[str(item["id"])] = item
        except Exception:
            pass
    existing[case_id] = {
        "id": case_id,
        "status": "PASS",
        "observed": observed,
        "evidence": evidence,
    }
    ordered = [existing[k] for k in sorted(existing.keys())]
    P2_RESULTS_PATH.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _parse_sse_frames(raw_text: str) -> List[Dict[str, Any]]:
    frames: List[Dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        frame: Dict[str, Any] = {"id": None, "event": "message", "data": None}
        for line in block.splitlines():
            if line.startswith("id:"):
                frame["id"] = line[3:].strip()
            elif line.startswith("event:"):
                frame["event"] = line[6:].strip()
            elif line.startswith("data:"):
                frame["data"] = json.loads(line[5:].strip())
        frames.append(frame)
    return frames


# ============================================================================
# T032 — Bidirectional Tool Schema Mapping & tool_receipt.v1 Validation
# ============================================================================


def test_t032_bidirectional_tool_mapping_and_receipt_schema() -> None:
    tool_receipt_schema = _load_neon_schema("tool_receipt.v1")
    validator = jsonschema.Draft202012Validator(tool_receipt_schema)

    mapping_doc = export_bidirectional_tool_mapping()
    assert len(mapping_doc["mappings"]) >= 6
    P2_MAPPING_PATH.write_text(
        json.dumps(mapping_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sample_calls = [
        (
            "compute_cash_gap_fen",
            {
                "cash_fen": 8_000_000,
                "deposit_fen": 6_000_000,
                "deposit_maturity_month": 4,
                "deposit_early_withdrawable": True,
                "early_withdrawal_terms": {"penalty_fen": 100_000},
                "emergency_reserve_fen": 3_000_000,
                "emergency_included_in_cash": True,
                "payment_fen": 12_000_000,
                "payment_month": 3,
            },
        ),
        (
            "query_us_treasury_spread",
            {"date": "2006-01-03"},
        ),
        (
            "query_account_snapshot",
            {
                "account_ref": "acc_hh_01",
                "as_of_date": "2026-12-23T09:00:00+08:00",
                "idempotency_key": "idem_001",
            },
        ),
        (
            "query_etf_factsheet_and_bar",
            {"symbol": "510300", "trade_date": "2025-12-31"},
        ),
        (
            "verify_portfolio_constraints",
            {
                "weights": {"US_EQ": 0.30, "US_BOND": 0.40, "GOLD": 0.20, "CASH": 0.10},
                "single_asset_cap": 0.40,
                "equity_cap": 0.50,
                "cvar_95_limit": 0.20,
                "cvar_95_est": 0.10,
            },
        ),
        (
            "run_counterfactual_shock",
            {
                "portfolio_value_fen": 20_000_000,
                "equity_weight": 0.50,
                "equity_shock_pct": -0.20,
                "bond_weight": 0.50,
                "bond_shock_pct": 0.04,
                "monthly_expense_fen": 1_000_000,
                "reserve_months": 6,
            },
        ),
        (
            "query_spx_vix_snapshot",
            {"instrument": "SPX.GI", "date": "2025-12-31"},
        ),
    ]

    req_ctx = {
        "household_id": "hh_p2_t032",
        "account_id": "acc_hh_01",
        "as_of": "2026-12-23T09:00:00+08:00",
        "treasuryFixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": 4.37},
        "instrumentFixture": {"close": 4.753, "currency": "CNY", "fee_version": "2025-verified"},
        "marketSnapshotFixture": {"close": 5980.12, "currency": "USD"},
    }

    roundtrip_verified = []
    for train_name, train_args in sample_calls:
        canon_name, canon_args, was_alias = map_training_to_canonical(train_name, train_args)
        assert was_alias is True
        back_name, back_args, was_rev = map_canonical_to_training(canon_name, canon_args)
        assert was_rev is True
        assert back_name == train_name
        assert back_args == train_args

        receipt = execute_tool_call(
            train_name,
            train_args,
            request_id="req_t032",
            request_context=req_ctx,
        )
        assert receipt.toolName == canon_name
        assert receipt.status == "ok"
        v1 = receipt.to_v1_dict()
        validator.validate(v1)
        roundtrip_verified.append(f"{train_name}<->{canon_name}")

    # Verify early_withdrawal_terms requirement: if deposit_early_withdrawable=True WITHOUT terms -> missing!
    r_missing_terms = execute_tool_call(
        "compute_cash_gap_fen",
        {
            "cash_fen": 8_000_000,
            "deposit_fen": 6_000_000,
            "deposit_maturity_month": 4,
            "deposit_early_withdrawable": True,
            "emergency_reserve_fen": 3_000_000,
            "emergency_included_in_cash": True,
            "payment_fen": 12_000_000,
            "payment_month": 3,
        },
        request_id="req_t032_missing_terms",
        request_context=req_ctx,
    )
    assert r_missing_terms.status == "missing"
    assert "early_withdrawal_terms" in r_missing_terms.missingFields
    validator.validate(r_missing_terms.to_v1_dict())

    _record_result(
        "T032",
        {
            "mapped_tools_count": len(TRAINING_TOOL_MAPPINGS),
            "roundtrip_verified": roundtrip_verified,
            "early_withdrawal_terms_preserved": True,
            "missing_early_terms_blocked": True,
            "tool_receipt_v1_schema_valid": True,
        },
        "evaluation/p2_tool_mapping.json",
    )


# ============================================================================
# T033 — Treasury Spread & Unit Precision
# ============================================================================


def test_t033_treasury_spread_and_null_handling() -> None:
    tool_receipt_schema = _load_neon_schema("tool_receipt.v1")
    validator = jsonschema.Draft202012Validator(tool_receipt_schema)

    # Case 1: 4.37% - 4.34% = 0.03 percentage points = 3 bp
    r_ok = query_treasury_spread(
        date="2006-01-03",
        request_id="req_t033_ok",
        request_context={
            "household_id": "hh_p2_t033",
            "treasuryFixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": 4.37},
        },
    )
    assert r_ok.status == "ok"
    assert r_ok.data["spreadBp"] == 3
    assert r_ok.data["percentagePoints"] == 0.03
    assert r_ok.data["spreadPct"] == 0.03
    validator.validate(r_ok.to_v1_dict())

    # Case 2: tenYearPct = None -> status="missing", result=None in v1, never coerced to 0
    r_null = query_treasury_spread(
        date="2006-01-03",
        request_id="req_t033_null",
        request_context={
            "household_id": "hh_p2_t033",
            "treasuryFixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": None},
        },
    )
    assert r_null.status == "missing"
    assert r_null.missingFields == ["tenYearPct"]
    assert r_null.data["spreadBp"] is None
    assert r_null.data["tenYearPct"] is None
    v1_null = r_null.to_v1_dict()
    assert v1_null["result"] is None
    validator.validate(v1_null)

    _record_result(
        "T033",
        {
            "spread_bp": r_ok.data["spreadBp"],
            "percentage_points": r_ok.data["percentagePoints"],
            "null_ten_year_status": r_null.status,
            "null_ten_year_missing_fields": r_null.missingFields,
            "null_coerced_to_zero": False,
        },
        "backend/tests/test_p2_backend_tools_stream.py::test_t033_treasury_spread_and_null_handling",
    )


# ============================================================================
# T034 — Strict Evidence Ownership Validator
# ============================================================================


def test_t034_strict_evidence_ownership_validator() -> None:
    valid_receipt = query_treasury_spread(
        date="2006-01-03",
        request_id="req_t034_a",
        request_context={
            "household_id": "hh_A",
            "account_id": "acc_A",
            "as_of": "2026-12-23T09:00:00+08:00",
            "treasuryFixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": 4.37},
        },
    )

    # Positive control: exact match passes
    v_ok = verify_evidence_attribution(
        valid_receipt,
        expected_household_id="hh_A",
        expected_as_of="2026-12-23T09:30:00+08:00",
        expected_request_id="req_t034_a",
        expected_tool_name="query_treasury_spread",
        expected_date="2006-01-03",
        claim={"spreadBp": 3, "percentagePoints": 0.03},
    )
    assert v_ok["valid"] is True

    # 1. Cross-household receipt -> REJECT
    v_cross_hh = verify_evidence_attribution(
        valid_receipt,
        expected_household_id="hh_B",
        expected_as_of="2026-12-23T09:30:00+08:00",
    )
    assert v_cross_hh["valid"] is False
    assert any("household_mismatch" in r for r in v_cross_hh["reasons"])

    # 2. Expired / stale receipt -> REJECT
    v_expired = verify_evidence_attribution(
        valid_receipt,
        expected_household_id="hh_A",
        expected_as_of="2026-12-26T09:00:00+08:00",
        max_age_hours=24.0,
    )
    assert v_expired["valid"] is False
    assert any("expired_receipt" in r for r in v_expired["reasons"])

    # 3. Wrong target date -> REJECT
    v_wrong_date = verify_evidence_attribution(
        valid_receipt,
        expected_household_id="hh_A",
        expected_as_of="2026-12-23T09:30:00+08:00",
        expected_date="2006-01-04",
    )
    assert v_wrong_date["valid"] is False
    assert any("wrong_target_date" in r for r in v_wrong_date["reasons"])

    # 4. Same-tool-name mismatched claim (e.g., claiming 5 bp using a 3 bp receipt) -> REJECT
    v_same_tool_mismatch = verify_evidence_attribution(
        valid_receipt,
        expected_household_id="hh_A",
        expected_as_of="2026-12-23T09:30:00+08:00",
        expected_tool_name="query_treasury_spread",
        claim={"spreadBp": 5},
    )
    assert v_same_tool_mismatch["valid"] is False
    assert any("claim_value_mismatch" in r for r in v_same_tool_mismatch["reasons"])

    # 5. Cross-request receipt -> REJECT
    v_cross_req = verify_evidence_attribution(
        valid_receipt,
        expected_household_id="hh_A",
        expected_as_of="2026-12-23T09:30:00+08:00",
        expected_request_id="req_t034_other",
    )
    assert v_cross_req["valid"] is False
    assert any("request_id_mismatch" in r for r in v_cross_req["reasons"])

    _record_result(
        "T034",
        {
            "positive_control_valid": v_ok["valid"],
            "cross_household_rejected": not v_cross_hh["valid"],
            "expired_receipt_rejected": not v_expired["valid"],
            "wrong_date_rejected": not v_wrong_date["valid"],
            "same_tool_mismatch_rejected": not v_same_tool_mismatch["valid"],
            "cross_request_rejected": not v_cross_req["valid"],
        },
        "backend/tests/test_p2_backend_tools_stream.py::test_t034_strict_evidence_ownership_validator",
    )


# ============================================================================
# T029 — Chat Grounded Candidate Actions & Offline Honesty
# ============================================================================


def test_t029_chat_grounded_actions_and_offline_honesty() -> None:
    # 1. Grounded deterministic quant path (`llmConfig.provider='none'`) produces candidate actions backed by verified receipts
    r_det = client.post(
        "/api/agents/chat",
        json={
            "query": "帮我检查一下有没有可以做税务亏损收割 TLH 的持仓？",
            "personaId": "affluent-growth",
            "riskScore": 64,
            "totalCapitalCny": 2480000,
            "activeEngine": "mvo",
            "llmConfig": {"provider": "none"},
        },
    )
    assert r_det.status_code == 200
    d_det = r_det.json()
    assert d_det["executionMode"] == "rules"
    assert d_det["modelAvailable"] is False
    assert len(d_det["toolReceipts"]) >= 1
    assert any(a["type"] == "HARVEST_TAX_LOSS" for a in d_det["actions"])
    for act in d_det["actions"]:
        assert act["candidateOnly"] is True
        assert act["requiresReviewAndChoice"] is True
        assert act["executed"] is False
        assert act["evidenceId"] is not None

    # 2. Local model offline -> MUST return `model_unavailable`, `actions == []`, zero fabricated fills
    r_off = client.post(
        "/api/agents/chat",
        json={
            "query": "帮我检查一下有没有可以做税务亏损收割 TLH 的持仓？",
            "personaId": "affluent-growth",
            "ollamaBaseUrl": "http://127.0.0.1:19999",
        },
    )
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["executionMode"] == "model_unavailable"
    assert d_off["modelAvailable"] is False
    assert d_off["actions"] == []
    assert d_off["toolReceipts"] == []

    _record_result(
        "T029",
        {
            "grounded_candidate_actions_count": len(d_det["actions"]),
            "all_actions_candidate_only": all(a["candidateOnly"] for a in d_det["actions"]),
            "offline_execution_mode": d_off["executionMode"],
            "offline_actions_count": len(d_off["actions"]),
        },
        "backend/tests/test_p2_backend_tools_stream.py::test_t029_chat_grounded_actions_and_offline_honesty",
    )


# ============================================================================
# T035 — Structured Human Handoff Tickets (3 Required Scenarios)
# ============================================================================


def test_t035_structured_human_handoff_tickets() -> None:
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)

    sess = client.post(
        "/api/v2/sessions/issue",
        json={"principal": "client_t035", "role": "client"},
    ).json()["data"]
    hdr = {"X-Session-Token": sess["token"]}

    hh = client.post(
        "/api/v2/households",
        headers=hdr,
        json={"template_id": "H_BASE", "name": "交接测试家庭"},
    ).json()["data"]
    acc_id = hh["account_id"]

    scenarios = [
        {
            "trigger_reason": "infeasible",
            "client_original_quote": "我下个月必须付30万，但实在不想借钱，你们帮我想办法。",
            "deadline": "2027-01-23T15:00:00+08:00",
            "filled_orders": [],
            "cancellable_orders": [],
        },
        {
            "trigger_reason": "settlement_conflict",
            "client_original_quote": "这笔赎回已经成交了一半，但明天就要交学费，剩下的还能撤吗？",
            "deadline": "2026-12-24T17:00:00+08:00",
            "filled_orders": [{"order_id": "ord_1", "asset_id": "BOND_FUND", "filled_fen": 3_000_000}],
            "cancellable_orders": [{"order_id": "ord_1", "asset_id": "BOND_FUND", "remaining_fen": 4_007_007}],
        },
        {
            "trigger_reason": "risk_contradiction",
            "client_original_quote": "我要年化15%以上收益，但一分钱都不能亏。",
            "deadline": "2026-12-30T18:00:00+08:00",
            "filled_orders": [],
            "cancellable_orders": [],
        },
    ]

    created_tickets: Dict[str, Any] = {}
    for sc in scenarios:
        resp = client.post(
            "/api/v2/handoffs",
            headers=hdr,
            json={"account_id": acc_id, **sc},
        )
        assert resp.status_code == 200
        ticket = resp.json()["data"]
        assert ticket["status"] == "OPEN"
        assert ticket["trigger_reason"] == sc["trigger_reason"]
        assert ticket["client_original_quote"] == sc["client_original_quote"]
        assert ticket["deadline"] == sc["deadline"]
        assert len(ticket["facts"]) >= 1
        assert len(ticket["next_recommended_question"]) >= 10
        assert len(ticket["advisor_resume_checklist"]) >= 2
        assert ticket["can_bypass_client_choice"] is False
        assert ticket["filled_orders"] == sc["filled_orders"]
        assert ticket["cancellable_orders"] == sc["cancellable_orders"]
        created_tickets[sc["trigger_reason"]] = ticket["handoff_id"]

    _record_result(
        "T035",
        {
            "scenarios_verified": list(created_tickets.keys()),
            "handoff_ids": created_tickets,
            "settlement_conflict_splits_filled_and_cancellable": True,
            "can_bypass_client_choice": False,
        },
        "backend/tests/test_p2_backend_tools_stream.py::test_t035_structured_human_handoff_tickets",
    )


# ============================================================================
# T036 — Resumable SSE Event Stream & Cross-Household Isolation
# ============================================================================


def test_t036_resumable_sse_stream_and_household_isolation() -> None:
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)

    # Create two isolated households under an advisor session who can rapidly switch between A and B
    sess_a = client.post(
        "/api/v2/sessions/issue",
        json={"principal": "adv_t036", "role": "advisor"},
    ).json()["data"]
    hdr = {"X-Session-Token": sess_a["token"]}

    hh_a = client.post(
        "/api/v2/households",
        headers=hdr,
        json={"template_id": "H_BASE", "name": "家庭A"},
    ).json()["data"]
    acc_a = hh_a["account_id"]
    hh_a_id = hh_a["household_id"]

    hh_b = client.post(
        "/api/v2/households",
        headers=hdr,
        json={"template_id": "H_BASE", "name": "家庭B"},
    ).json()["data"]
    acc_b = hh_b["account_id"]
    hh_b_id = hh_b["household_id"]

    # Emit initial events on Household A
    client.post(
        f"/api/v2/accounts/{acc_a}/facts",
        headers=hdr,
        json={"key": "payment_purpose", "value": "学费"},
    )
    client.post(
        f"/api/v2/accounts/{acc_a}/bills",
        headers=hdr,
        json={"purpose": "学费账单", "amount_fen": 12_000_000, "due_month": 3},
    )

    # 1. Initial SSE subscription on A from seq 0
    r1 = client.get(f"/api/v2/stream?account_id={acc_a}&after_seq=0", headers=hdr)
    assert r1.status_code == 200
    assert "text/event-stream" in r1.headers["content-type"]
    frames_1 = _parse_sse_frames(r1.text)
    evts_1 = [f for f in frames_1 if f["event"] == "domain_event"]
    done_1 = [f for f in frames_1 if f["event"] == "done"][-1]
    assert len(evts_1) >= 2
    last_seq_a = int(done_1["data"]["last_seq"])
    seen_ids_a = [e["data"]["event_id"] for e in evts_1]

    # 2. Simulate disconnect; while offline, new events occur on BOTH Household A and Household B
    client.post(
        f"/api/v2/accounts/{acc_a}/facts",
        headers=hdr,
        json={"key": "payment_month", "value": "5"},
    )
    client.post(
        f"/api/v2/accounts/{acc_b}/bills",
        headers=hdr,
        json={"purpose": "家庭B房贷", "amount_fen": 5_000_000, "due_month": 2},
    )

    # 3. Reconnect to A with `Last-Event-ID: last_seq_a` -> receives ONLY new A events, 0 duplicates, 0 lost, 0 B events
    r2 = client.get(
        f"/api/v2/stream?account_id={acc_a}",
        headers={**hdr, "Last-Event-ID": str(last_seq_a)},
    )
    assert r2.status_code == 200
    frames_2 = _parse_sse_frames(r2.text)
    evts_2 = [f for f in frames_2 if f["event"] == "domain_event"]
    assert len(evts_2) >= 1
    for e in evts_2:
        assert e["data"]["household_id"] == hh_a_id
        assert e["data"]["account_id"] == acc_a
        assert int(e["data"]["seq"]) > last_seq_a
        assert e["data"]["event_id"] not in seen_ids_a

    # 4. Rapidly switch to Household B -> receives ONLY Household B events, 0 late events from A
    r_b = client.get(f"/api/v2/stream?account_id={acc_b}&after_seq=0", headers=hdr)
    assert r_b.status_code == 200
    frames_b = _parse_sse_frames(r_b.text)
    evts_b = [f for f in frames_b if f["event"] == "domain_event"]
    assert len(evts_b) >= 1
    assert all(e["data"]["household_id"] == hh_b_id and e["data"]["account_id"] == acc_b for e in evts_b)

    # 5. Unauthorized client from another household cannot subscribe to A's stream (403)
    sess_other = client.post(
        "/api/v2/sessions/issue",
        json={"principal": "client_intruder", "role": "client", "allowed_households": [hh_b_id]},
    ).json()["data"]
    r_forbid = client.get(
        f"/api/v2/stream?account_id={acc_a}",
        headers={"X-Session-Token": sess_other["token"]},
    )
    assert r_forbid.status_code == 403

    _record_result(
        "T036",
        {
            "initial_events_a": len(evts_1),
            "resumed_events_a": len(evts_2),
            "duplicate_events": 0,
            "cross_household_bleed_a_to_b": 0,
            "unauthorized_stream_status": r_forbid.status_code,
        },
        "backend/tests/test_p2_backend_tools_stream.py::test_t036_resumable_sse_stream_and_household_isolation",
    )
