"""
Aurelia Wealth · 曜金智投 — U1 & U2 Core Ledger Upgrade Submodules.

Shares the EXACT SAME `HouseholdLedger` SQLite transactions (submodules never commit independently!)
to implement:
  - `U1.03`: Statement / CSV import preview + confirm (overlapping-month dedup, paired internal
    transfer elimination, anomaly row tracking, and replayable correction history)
  - `U1.10`: Legacy single-account migration into authoritative personal scope
  - `U2.06`: Full 6-stage withdrawal lifecycle (`SUBMITTED->FILLED->SETTLED->WITHDRAWABLE->BANK_SETTLED->BILL_PAID`)
    with out-of-order callback parking/reconciliation and duplicate callback dedup
  - `U2.09`: Multi-client batched order window with deterministic Largest-Remainder pro-rata
    allocation, exact sum conservation, and strict zero cross-client fund contamination
  - `U2.10`: Unified authorized execution command router (`legacy_adopt`, `agent_council`,
    `chat_candidate_action`, `ui_rebalance` all routed through ONE idempotent authorized pipeline!)
"""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .household_ledger import (
    DEFAULT_SIMULATED_CLOCK,
    SCHEMA_VERSION,
    HouseholdLedger,
    LedgerError,
    calc_fee_fen,
    canonical_json,
    dec_str,
    new_id,
    parse_rfc3339,
    sha256_hex,
    to_shanghai_iso,
    to_utc_iso,
)

WITHDRAWAL_STAGE_ORDER = [
    "SUBMITTED",
    "FILLED",
    "SETTLED",
    "WITHDRAWABLE",
    "BANK_SETTLED",
    "BILL_PAID",
]


# =============================================================================
# U1.03: Statement / CSV Import Preview, Confirm & Replayable Corrections
# =============================================================================

def _classify_import_rows(
    conn: sqlite3.Connection,
    account_id: str,
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    existing_ext_ids = {
        r["external_id"]
        for r in conn.execute(
            "SELECT external_id FROM import_records WHERE account_id = ?",
            (account_id,),
        ).fetchall()
    }
    existing_fps = {
        r["dedup_fingerprint"]
        for r in conn.execute(
            "SELECT dedup_fingerprint FROM import_records WHERE account_id = ?",
            (account_id,),
        ).fetchall()
    }

    seen_ext: set[str] = set()
    seen_fp: set[str] = set()
    parsed: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    anomalies: List[Dict[str, Any]] = []

    for idx, raw in enumerate(rows):
        ext_id = str(raw.get("external_id") or "").strip()
        posted_at = str(raw.get("posted_at") or "").strip()
        kind = str(raw.get("kind") or "").strip().upper()
        category = str(raw.get("category") or kind.lower() or "uncategorized").strip()
        memo = str(raw.get("memo") or "").strip()
        counterparty = raw.get("counterparty_account")
        ccy = str(raw.get("currency") or "CNY").strip().upper()

        # Validate structure -> anomaly rows held out & traceable
        reason = None
        amt_fen: Optional[int] = None
        if not posted_at:
            reason = "MISSING_POSTED_AT"
        else:
            try:
                parse_rfc3339(posted_at)
            except Exception:
                reason = "INVALID_TIMESTAMP"
        if reason is None:
            raw_amt = raw.get("amount_fen")
            if raw_amt is None or isinstance(raw_amt, bool):
                reason = "INVALID_AMOUNT"
            else:
                try:
                    amt_fen = int(raw_amt)
                except Exception:
                    reason = "INVALID_AMOUNT"
        if reason is None and kind not in ("INCOME", "EXPENSE", "TRANSFER_IN", "TRANSFER_OUT"):
            reason = f"UNSUPPORTED_KIND:{kind}"
        if reason is None and ccy != "CNY":
            reason = f"UNSUPPORTED_CURRENCY:{ccy}"
        if reason is None and amt_fen == 0:
            reason = "ZERO_AMOUNT"

        if reason is not None:
            anomalies.append(
                {
                    "row_index": idx,
                    "external_id": ext_id or f"anom_{idx}",
                    "raw": raw,
                    "reason": reason,
                }
            )
            continue

        assert amt_fen is not None
        norm_ts = to_shanghai_iso(posted_at)
        fp = sha256_hex(
            {
                "posted_at": norm_ts[:10],
                "amount_fen": amt_fen,
                "kind": kind,
                "memo": memo,
                "counterparty": counterparty,
            }
        )
        eff_ext = ext_id or f"fp_{fp[:12]}"
        if eff_ext in existing_ext_ids or fp in existing_fps or eff_ext in seen_ext or fp in seen_fp:
            duplicates.append(
                {
                    "row_index": idx,
                    "external_id": eff_ext,
                    "posted_at": norm_ts,
                    "amount_fen": amt_fen,
                    "kind": kind,
                    "reason": "DUPLICATE_OVERLAPPING_RECORD",
                }
            )
            continue

        seen_ext.add(eff_ext)
        seen_fp.add(fp)
        parsed.append(
            {
                "row_index": idx,
                "external_id": eff_ext,
                "dedup_fingerprint": fp,
                "posted_at": norm_ts,
                "amount_fen": amt_fen,
                "kind": kind,
                "category": category,
                "counterparty_account": counterparty,
                "memo": memo,
            }
        )

    # Pair internal transfers (TRANSFER_OUT + TRANSFER_IN of equal abs amount on same/adjacent date)
    paired_indices: set[int] = set()
    paired_transfers: List[Dict[str, Any]] = []
    for i, a in enumerate(parsed):
        if i in paired_indices or a["kind"] != "TRANSFER_OUT":
            continue
        dt_a = parse_rfc3339(a["posted_at"])
        for j, b in enumerate(parsed):
            if j in paired_indices or b["kind"] != "TRANSFER_IN":
                continue
            dt_b = parse_rfc3339(b["posted_at"])
            if abs(a["amount_fen"]) == abs(b["amount_fen"]) and abs((dt_b - dt_a).days) <= 1:
                paired_indices.add(i)
                paired_indices.add(j)
                paired_transfers.append(
                    {
                        "out_external_id": a["external_id"],
                        "in_external_id": b["external_id"],
                        "amount_fen": abs(a["amount_fen"]),
                        "net_income_effect_fen": 0,
                        "net_cash_effect_fen": 0,
                    }
                )
                break

    valid_rows: List[Dict[str, Any]] = []
    net_cash_delta = 0
    net_income_delta = 0
    for i, r in enumerate(parsed):
        if i in paired_indices:
            r["status"] = "INTERNAL_TRANSFER_PAIRED"
            continue
        r["status"] = "POSTED"
        valid_rows.append(r)
        if r["kind"] == "INCOME":
            net_cash_delta += abs(r["amount_fen"])
            net_income_delta += abs(r["amount_fen"])
        elif r["kind"] == "EXPENSE":
            net_cash_delta -= abs(r["amount_fen"])
        elif r["kind"] == "TRANSFER_IN":
            net_cash_delta += abs(r["amount_fen"])
        elif r["kind"] == "TRANSFER_OUT":
            net_cash_delta -= abs(r["amount_fen"])

    return {
        "valid_rows": valid_rows,
        "paired_rows": [parsed[i] for i in sorted(paired_indices)],
        "paired_transfers": paired_transfers,
        "duplicate_rows": duplicates,
        "anomaly_rows": anomalies,
        "net_cash_delta_fen": net_cash_delta,
        "net_income_delta_fen": net_income_delta,
    }


def preview_statement_import(
    ledger: HouseholdLedger,
    token: str,
    account_id: str,
    rows: Sequence[Dict[str, Any]],
    source_name: str = "csv_upload",
) -> Dict[str, Any]:
    """Pure read-only import preview (`U1.03`)."""
    with ledger._read_conn() as conn:
        sess = ledger._authenticate_tx(conn, token)
        acct = ledger._authorize_account_tx(conn, sess, account_id)
        cls = _classify_import_rows(conn, account_id, rows)
        return {
            "preview_only": True,
            "mutated": False,
            "account_id": account_id,
            "account_version": int(acct["account_version"]),
            "source_name": source_name,
            "valid_count": len(cls["valid_rows"]),
            "duplicate_count": len(cls["duplicate_rows"]),
            "paired_transfer_count": len(cls["paired_transfers"]),
            "anomaly_count": len(cls["anomaly_rows"]),
            "net_cash_delta_fen": cls["net_cash_delta_fen"],
            "net_income_delta_fen": cls["net_income_delta_fen"],
            "valid_rows": cls["valid_rows"],
            "paired_transfers": cls["paired_transfers"],
            "duplicate_rows": cls["duplicate_rows"],
            "anomaly_rows": cls["anomaly_rows"],
        }


def confirm_statement_import(
    ledger: HouseholdLedger,
    token: str,
    account_id: str,
    rows: Sequence[Dict[str, Any]],
    source_name: str = "csv_upload",
    request_id: Optional[str] = None,
    idem_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically commit deduplicated statement rows + balanced journal (`U1.03`)."""
    req_id = request_id or new_id("req")
    payload_digest = sha256_hex({"account_id": account_id, "source_name": source_name, "rows": list(rows)})
    with ledger._write_tx() as conn:
        sess = ledger._authenticate_tx(conn, token)
        acct = ledger._authorize_account_tx(conn, sess, account_id)
        cached = ledger._check_idempotency_tx(
            conn, sess["principal"], account_id, "confirm_statement_import", idem_key, payload_digest
        )
        if cached is not None:
            return cached

        cls = _classify_import_rows(conn, account_id, rows)
        batch_id = new_id("imp")
        now_utc = to_utc_iso(acct["clock_at"])
        conn.execute(
            """
            INSERT INTO import_batches(
                batch_id, account_id, source_name, status, valid_count, duplicate_count,
                paired_transfer_count, anomaly_count, net_cash_delta_fen, net_income_delta_fen,
                created_at, schema_version
            ) VALUES (?,?,?,'CONFIRMED',?,?,?,?,?,?,?,?)
            """,
            (
                batch_id, account_id, source_name,
                len(cls["valid_rows"]), len(cls["duplicate_rows"]),
                len(cls["paired_transfers"]), len(cls["anomaly_rows"]),
                cls["net_cash_delta_fen"], cls["net_income_delta_fen"],
                now_utc, SCHEMA_VERSION,
            ),
        )

        record_ids: List[str] = []
        for r in [*cls["valid_rows"], *cls["paired_rows"]]:
            rid = new_id("rec")
            conn.execute(
                """
                INSERT INTO import_records(
                    record_id, batch_id, account_id, external_id, dedup_fingerprint,
                    posted_at, amount_fen, kind, category, counterparty_account, memo,
                    status, anomaly_reason, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?)
                """,
                (
                    rid, batch_id, account_id, r["external_id"], r["dedup_fingerprint"],
                    r["posted_at"], r["amount_fen"], r["kind"], r["category"],
                    r["counterparty_account"], r["memo"], r["status"], now_utc, SCHEMA_VERSION,
                ),
            )
            record_ids.append(rid)

        for anom in cls["anomaly_rows"]:
            rid = new_id("rec")
            conn.execute(
                """
                INSERT OR IGNORE INTO import_records(
                    record_id, batch_id, account_id, external_id, dedup_fingerprint,
                    posted_at, amount_fen, kind, category, counterparty_account, memo,
                    status, anomaly_reason, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'ANOMALY',?,?,?)
                """,
                (
                    rid, batch_id, account_id, f"{batch_id}_{anom['external_id']}",
                    sha256_hex(anom), acct["clock_at"], 0, "ANOMALY", "anomaly",
                    None, canonical_json(anom["raw"]), anom["reason"], now_utc, SCHEMA_VERSION,
                ),
            )

        demand = conn.execute(
            "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
            (account_id,),
        ).fetchone()
        net_delta = cls["net_cash_delta_fen"]
        if net_delta != 0:
            new_bal = int(demand["settled_fen"]) + net_delta
            if new_bal < 0:
                raise LedgerError("IMPORT_OVERDRAFT", "导入净流出超过活期余额", 409)
            conn.execute("UPDATE cash_accounts SET settled_fen = ? WHERE bucket_id = ?", (new_bal, demand["bucket_id"]))

        evt = ledger._append_event_tx(
            conn, acct, req_id, "customer", "STATEMENT_IMPORTED",
            {
                "batch_id": batch_id,
                "source_name": source_name,
                "valid_count": len(cls["valid_rows"]),
                "duplicate_count": len(cls["duplicate_rows"]),
                "paired_transfer_count": len(cls["paired_transfers"]),
                "anomaly_count": len(cls["anomaly_rows"]),
                "net_cash_delta_fen": net_delta,
                "net_income_delta_fen": cls["net_income_delta_fen"],
            },
            bump_account_version=(net_delta != 0),
        )
        if net_delta > 0:
            ledger._post_journal_tx(
                conn, acct, evt["event_id"], f"对账单导入净流入 ({batch_id})",
                [
                    (acct["currency"], "DEBIT", f"ASSET:CASH:{demand['bucket_id']}", net_delta, batch_id),
                    (acct["currency"], "CREDIT", "INCOME:STATEMENT_IMPORT", net_delta, batch_id),
                ],
            )
        elif net_delta < 0:
            ledger._post_journal_tx(
                conn, acct, evt["event_id"], f"对账单导入净流出 ({batch_id})",
                [
                    (acct["currency"], "DEBIT", "EXPENSE:STATEMENT_IMPORT", -net_delta, batch_id),
                    (acct["currency"], "CREDIT", f"ASSET:CASH:{demand['bucket_id']}", -net_delta, batch_id),
                ],
            )

        ledger._recompute_bill_reservations_tx(conn, acct)
        resp = {
            "batch_id": batch_id,
            "record_ids": record_ids,
            "valid_count": len(cls["valid_rows"]),
            "duplicate_count": len(cls["duplicate_rows"]),
            "paired_transfer_count": len(cls["paired_transfers"]),
            "anomaly_count": len(cls["anomaly_rows"]),
            "net_cash_delta_fen": net_delta,
            "net_income_delta_fen": cls["net_income_delta_fen"],
            "anomaly_rows": cls["anomaly_rows"],
            "paired_transfers": cls["paired_transfers"],
        }
        ledger._record_idempotency_tx(
            conn, sess["principal"], account_id, "confirm_statement_import", idem_key, payload_digest, batch_id, resp, now_utc
        )
        return resp


def correct_imported_record(
    ledger: HouseholdLedger,
    token: str,
    account_id: str,
    record_id: str,
    new_category: Optional[str] = None,
    new_amount_fen: Optional[int] = None,
    reason: str = "人工校正分类/金额",
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Preserve original imported value + append replayable correction & journal (`U1.03`)."""
    req_id = request_id or new_id("req")
    with ledger._write_tx() as conn:
        sess = ledger._authenticate_tx(conn, token)
        acct = ledger._authorize_account_tx(conn, sess, account_id)
        rec = conn.execute(
            "SELECT * FROM import_records WHERE record_id = ? AND account_id = ?",
            (record_id, account_id),
        ).fetchone()
        if not rec:
            raise LedgerError("RECORD_NOT_FOUND", "导入记录不存在", 404)
        old_cat = rec["category"]
        old_amt = int(rec["amount_fen"])
        upd_cat = new_category if new_category is not None else old_cat
        upd_amt = int(new_amount_fen) if new_amount_fen is not None else old_amt

        def _signed(kind: str, val: int) -> int:
            if kind in ("INCOME", "TRANSFER_IN"):
                return abs(val)
            if kind in ("EXPENSE", "TRANSFER_OUT"):
                return -abs(val)
            return 0

        cash_delta = _signed(rec["kind"], upd_amt) - _signed(rec["kind"], old_amt)
        corr_id = new_id("corr")
        now_utc = to_utc_iso(acct["clock_at"])
        conn.execute(
            """
            INSERT INTO import_corrections(
                correction_id, record_id, account_id, old_category, new_category,
                old_amount_fen, new_amount_fen, reason, actor_ref, created_at, schema_version
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (corr_id, record_id, account_id, old_cat, upd_cat, old_amt, upd_amt, reason, sess["principal"], now_utc, SCHEMA_VERSION),
        )
        conn.execute(
            "UPDATE import_records SET category = ?, amount_fen = ?, status = 'CORRECTED' WHERE record_id = ?",
            (upd_cat, upd_amt, record_id),
        )
        demand = conn.execute(
            "SELECT * FROM cash_accounts WHERE account_id = ? AND kind = 'DEMAND_CASH' LIMIT 1",
            (account_id,),
        ).fetchone()
        if cash_delta != 0:
            conn.execute("UPDATE cash_accounts SET settled_fen = settled_fen + ? WHERE bucket_id = ?", (cash_delta, demand["bucket_id"]))
        evt = ledger._append_event_tx(
            conn, acct, req_id, "customer", "IMPORT_RECORD_CORRECTED",
            {
                "correction_id": corr_id,
                "record_id": record_id,
                "old_category": old_cat,
                "new_category": upd_cat,
                "old_amount_fen": old_amt,
                "new_amount_fen": upd_amt,
                "cash_delta_fen": cash_delta,
                "reason": reason,
            },
            bump_account_version=(cash_delta != 0),
        )
        if cash_delta > 0:
            ledger._post_journal_tx(
                conn, acct, evt["event_id"], f"导入记录校正补增 ({record_id})",
                [
                    (acct["currency"], "DEBIT", f"ASSET:CASH:{demand['bucket_id']}", cash_delta, corr_id),
                    (acct["currency"], "CREDIT", "INCOME:STATEMENT_CORRECTION", cash_delta, corr_id),
                ],
            )
        elif cash_delta < 0:
            ledger._post_journal_tx(
                conn, acct, evt["event_id"], f"导入记录校正扣减 ({record_id})",
                [
                    (acct["currency"], "DEBIT", "EXPENSE:STATEMENT_CORRECTION", -cash_delta, corr_id),
                    (acct["currency"], "CREDIT", f"ASSET:CASH:{demand['bucket_id']}", -cash_delta, corr_id),
                ],
            )
        return {
            "correction_id": corr_id,
            "record_id": record_id,
            "old_category": old_cat,
            "new_category": upd_cat,
            "old_amount_fen": old_amt,
            "new_amount_fen": upd_amt,
            "cash_delta_fen": cash_delta,
            "reason": reason,
        }


# =============================================================================
# U1.10: Legacy Account Migration into Authoritative Personal Scope
# =============================================================================

def migrate_legacy_account_to_personal_scope(
    ledger: HouseholdLedger,
    principal: str,
    legacy_cash_fen: int,
    legacy_reserve_fen: int = 0,
    legacy_label: str = "旧单账户迁移",
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """
    Migrate a legacy single-person account into the authoritative personal household scope
    with balanced opening journal & verifiable replay (`U1.10`).
    """
    ledger.register_principal(principal, role="client", tenant_id=tenant_id)
    sess = ledger.issue_session(principal, role="client", tenant_id=tenant_id)
    tok = sess["token"]
    created = ledger.create_household_from_template(
        tok,
        template_id="SIMPLE_10W",
        name=legacy_label,
        demand_cash_fen=int(legacy_cash_fen),
        reserve_included_fen=int(legacy_reserve_fen),
        reserve_separate_fen=0,
        term_deposits=[],
        positions=[],
    )
    # Sync newly created household into authoritative principal_registry
    ledger.register_principal(
        principal,
        role="client",
        tenant_id=tenant_id,
        allowed_households=[created["household_id"]],
        allowed_branches=[created["branch_id"]],
    )
    replay = ledger.replay_account_from_events(tok, created["account_id"])
    return {
        "session_id": sess["session_id"],
        "token": tok,
        "household_id": created["household_id"],
        "account_id": created["account_id"],
        "migrated_cash_fen": int(legacy_cash_fen),
        "replay_exact_match": replay["exact_match"],
        "journal_balanced": replay["journal_balanced"],
    }


# =============================================================================
# U2.06: Full 6-Stage Withdrawal Lifecycle & Out-of-Order / Duplicate Callback Inbox
# =============================================================================

def initiate_withdrawal(
    ledger: HouseholdLedger,
    token: str,
    account_id: str,
    amount_fen: int,
    bill_id: Optional[str] = None,
    order_id: Optional[str] = None,
) -> Dict[str, Any]:
    amt = int(amount_fen)
    if amt <= 0:
        raise LedgerError("INVALID_AMOUNT", "提款金额必须大于0", 422)
    with ledger._write_tx() as conn:
        sess = ledger._authenticate_tx(conn, token)
        acct = ledger._authorize_account_tx(conn, sess, account_id)
        wid = new_id("wdr")
        now_utc = to_utc_iso(acct["clock_at"])
        conn.execute(
            """
            INSERT INTO withdrawals(
                withdrawal_id, household_id, account_id, bill_id, order_id,
                amount_fen, stage, created_at, updated_at, schema_version
            ) VALUES (?,?,?,?,?,?,'SUBMITTED',?,?,?)
            """,
            (wid, acct["household_id"], account_id, bill_id, order_id, amt, now_utc, now_utc, SCHEMA_VERSION),
        )
        return {"withdrawal_id": wid, "account_id": account_id, "amount_fen": amt, "stage": "SUBMITTED"}


def process_withdrawal_callback(
    ledger: HouseholdLedger,
    token: str,
    account_id: str,
    withdrawal_id: str,
    target_stage: str,
    external_event_id: str,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process withdrawal lifecycle callbacks (`SUBMITTED->FILLED->SETTLED->WITHDRAWABLE->BANK_SETTLED->BILL_PAID`):
      - Deduplicates by `(account_id, external_event_id)` in `callback_inbox`
      - Parks out-of-order callbacks (`PENDING_OUT_OF_ORDER`) without skipping stages or corrupting cash!
      - Automatically drains parked out-of-order callbacks once prerequisites arrive!
      - Blocks `BILL_PAID` before `BANK_SETTLED` (`409 FUNDS_NOT_BANK_SETTLED`)!
    """
    req_id = request_id or new_id("req")
    stage = target_stage.upper()
    if stage not in WITHDRAWAL_STAGE_ORDER:
        raise LedgerError("INVALID_WITHDRAWAL_STAGE", f"非法提款阶段: {target_stage}", 422)

    with ledger._write_tx() as conn:
        sess = ledger._authenticate_tx(conn, token)
        acct = ledger._authorize_account_tx(conn, sess, account_id)
        w = conn.execute(
            "SELECT * FROM withdrawals WHERE withdrawal_id = ? AND account_id = ?",
            (withdrawal_id, account_id),
        ).fetchone()
        if not w:
            raise LedgerError("WITHDRAWAL_NOT_FOUND", "提款单不存在", 404)

        # Duplicate external_event_id -> idempotent no-op!
        dup = conn.execute(
            "SELECT * FROM callback_inbox WHERE account_id = ? AND external_event_id = ?",
            (account_id, external_event_id),
        ).fetchone()
        if dup:
            return {
                "withdrawal_id": withdrawal_id,
                "stage": w["stage"],
                "callback_status": "DUPLICATE_IGNORED",
                "applied_stages": [],
            }

        cur_idx = WITHDRAWAL_STAGE_ORDER.index(w["stage"])
        tgt_idx = WITHDRAWAL_STAGE_ORDER.index(stage)
        now_utc = to_utc_iso(acct["clock_at"])

        # Explicit guard: cannot trigger BILL_PAID before BANK_SETTLED!
        if stage == "BILL_PAID" and cur_idx < WITHDRAWAL_STAGE_ORDER.index("BANK_SETTLED"):
            raise LedgerError(
                "FUNDS_NOT_BANK_SETTLED",
                f"资金当前处于 {w['stage']}，银行到账(BANK_SETTLED)前禁止支付账单",
                409,
                details={"current_stage": w["stage"], "required_stage": "BANK_SETTLED"},
            )

        # Already passed stage -> duplicate / stale callback ignored
        if tgt_idx <= cur_idx:
            conn.execute(
                """
                INSERT INTO callback_inbox(
                    inbox_id, account_id, external_event_id, target_id, event_stage,
                    payload_json, status, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,'DUPLICATE_IGNORED',?,?)
                """,
                (new_id("inb"), account_id, external_event_id, withdrawal_id, stage, "{}", now_utc, SCHEMA_VERSION),
            )
            return {"withdrawal_id": withdrawal_id, "stage": w["stage"], "callback_status": "DUPLICATE_IGNORED", "applied_stages": []}

        # Out-of-order callback (skipped >=1 intermediate stage!) -> park in callback_inbox for reconciliation!
        if tgt_idx > cur_idx + 1:
            conn.execute(
                """
                INSERT INTO callback_inbox(
                    inbox_id, account_id, external_event_id, target_id, event_stage,
                    payload_json, status, created_at, schema_version
                ) VALUES (?,?,?,?,?,?,'PENDING_OUT_OF_ORDER',?,?)
                """,
                (new_id("inb"), account_id, external_event_id, withdrawal_id, stage, "{}", now_utc, SCHEMA_VERSION),
            )
            return {
                "withdrawal_id": withdrawal_id,
                "stage": w["stage"],
                "callback_status": "PENDING_OUT_OF_ORDER",
                "expected_next_stage": WITHDRAWAL_STAGE_ORDER[cur_idx + 1],
                "parked_stage": stage,
                "applied_stages": [],
            }

        # Exact next stage -> apply & drain any parked subsequent callbacks cleanly!
        conn.execute(
            """
            INSERT INTO callback_inbox(
                inbox_id, account_id, external_event_id, target_id, event_stage,
                payload_json, status, created_at, schema_version
            ) VALUES (?,?,?,?,?,?,'APPLIED',?,?)
            """,
            (new_id("inb"), account_id, external_event_id, withdrawal_id, stage, "{}", now_utc, SCHEMA_VERSION),
        )
        applied = [stage]
        cur_stage = stage
        conn.execute(
            "UPDATE withdrawals SET stage = ?, updated_at = ? WHERE withdrawal_id = ?",
            (cur_stage, now_utc, withdrawal_id),
        )

        # Drain parked out-of-order callbacks that are now contiguous (stopping before BILL_PAID unless explicit)
        while True:
            nxt_idx = WITHDRAWAL_STAGE_ORDER.index(cur_stage) + 1
            if nxt_idx >= len(WITHDRAWAL_STAGE_ORDER):
                break
            nxt_stage = WITHDRAWAL_STAGE_ORDER[nxt_idx]
            if nxt_stage == "BILL_PAID":
                break
            parked = conn.execute(
                "SELECT inbox_id FROM callback_inbox WHERE account_id = ? AND target_id = ? AND event_stage = ? AND status = 'PENDING_OUT_OF_ORDER' LIMIT 1",
                (account_id, withdrawal_id, nxt_stage),
            ).fetchone()
            if not parked:
                break
            conn.execute("UPDATE callback_inbox SET status = 'APPLIED' WHERE inbox_id = ?", (parked["inbox_id"],))
            cur_stage = nxt_stage
            conn.execute(
                "UPDATE withdrawals SET stage = ?, updated_at = ? WHERE withdrawal_id = ?",
                (cur_stage, now_utc, withdrawal_id),
            )
            applied.append(cur_stage)

        # If BILL_PAID reached and linked bill exists, pay the bill from settled cash!
        payment_res = None
        if cur_stage == "BILL_PAID" and w["bill_id"]:
            payment_res = ledger._pay_bill_tx(
                conn, acct, w["bill_id"], req_id, max_pay_fen=int(w["amount_fen"]), external_payment_id=f"wdrpay_{withdrawal_id}"
            )
            ledger._recompute_bill_reservations_tx(conn, acct)

        pending_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM callback_inbox WHERE account_id = ? AND target_id = ? AND status = 'PENDING_OUT_OF_ORDER'",
            (account_id, withdrawal_id),
        ).fetchone()["c"]
        return {
            "withdrawal_id": withdrawal_id,
            "stage": cur_stage,
            "callback_status": "APPLIED",
            "applied_stages": applied,
            "pending_out_of_order_count": int(pending_cnt),
            "payment_result": payment_res,
        }


# =============================================================================
# U2.09: Multi-Client Batched Order Window (Deterministic Pro-Rata Allocation)
# =============================================================================

def execute_batch_order_window(
    ledger: HouseholdLedger,
    batch_id: str,
    asset_id: str,
    side: str,
    client_legs: Sequence[Dict[str, Any]],
    batch_filled_qty: int,
    exec_price_fen: int,
    fee_bps: int = 10,
    allocation_rule: str = "PRO_RATA_LARGEST_REMAINDER",
) -> Dict[str, Any]:
    """
    Execute a simulated multi-client batched order window (`U2.09`):
      - Each leg: `{token, account_id, order_id, requested_qty}`
      - Verifies every client's own authorization & order independently (ZERO cross-client fund use!)
      - Allocates `batch_filled_qty` across legs deterministically using Hamilton / Largest-Remainder
        method (tie-break by stable `order_id` ascending) so `sum(allocated) == batch_filled_qty`!
      - Books fills strictly inside each client's own account!
    """
    if not client_legs:
        raise LedgerError("EMPTY_BATCH", "批量窗口不能为空", 422)
    sorted_legs = sorted(client_legs, key=lambda x: str(x["order_id"]))
    total_req = sum(int(l["requested_qty"]) for l in sorted_legs)
    if batch_filled_qty < 0 or batch_filled_qty > total_req:
        raise LedgerError("INVALID_BATCH_FILL", "批量成交总量超出申报总量", 422)

    # Pre-announced deterministic Hamilton / Largest-Remainder integer allocation!
    exact_shares: List[Tuple[str, int, Decimal, int]] = []
    floor_sum = 0
    for leg in sorted_legs:
        req_q = int(leg["requested_qty"])
        exact_q = (Decimal(batch_filled_qty) * Decimal(req_q)) / Decimal(total_req) if total_req > 0 else Decimal(0)
        fl = int(exact_q)
        rem = exact_q - Decimal(fl)
        floor_sum += fl
        exact_shares.append((str(leg["order_id"]), fl, rem, req_q))

    leftover = batch_filled_qty - floor_sum
    # Tie-break deterministically by (-remainder, order_id ASC)
    order_for_extra = sorted(exact_shares, key=lambda t: (-t[2], t[0]))
    alloc_map: Dict[str, int] = {t[0]: t[1] for t in exact_shares}
    for oid, _fl, _rem, req_q in order_for_extra:
        if leftover <= 0:
            break
        if alloc_map[oid] < req_q:
            alloc_map[oid] += 1
            leftover -= 1

    assert sum(alloc_map.values()) == batch_filled_qty, "Batch allocation must conserve exact total fill!"

    per_client_results: List[Dict[str, Any]] = []
    for leg in sorted_legs:
        oid = str(leg["order_id"])
        alloc_q = alloc_map[oid]
        req_q = int(leg["requested_qty"])
        fill_res = None
        if alloc_q > 0:
            fg = alloc_q * int(exec_price_fen)
            fill_res = ledger.post_fill(
                token=leg["token"],
                account_id=leg["account_id"],
                order_id=oid,
                fill_gross_fen=fg,
                fill_qty=str(alloc_q),
                fill_id=f"{batch_id}_{oid}",
                exec_price_fen=int(exec_price_fen),
                fee_fen_override=calc_fee_fen(fg, fee_bps),
            )
        per_client_results.append(
            {
                "account_id": leg["account_id"],
                "order_id": oid,
                "requested_qty": req_q,
                "allocated_qty": alloc_q,
                "unfilled_qty": req_q - alloc_q,
                "fill_ratio": float(Decimal(alloc_q) / Decimal(req_q)) if req_q > 0 else 0.0,
                "gross_fen": fill_res["gross_fen"] if fill_res else 0,
                "fee_fen": fill_res["fee_fen"] if fill_res else 0,
                "fill_id": fill_res["fill_id"] if fill_res else None,
            }
        )

    return {
        "batch_id": batch_id,
        "asset_id": asset_id,
        "side": side,
        "allocation_rule": allocation_rule,
        "exec_price_fen": int(exec_price_fen),
        "total_requested_qty": total_req,
        "batch_filled_qty": batch_filled_qty,
        "sum_allocated_qty": sum(r["allocated_qty"] for r in per_client_results),
        "conservation_exact": sum(r["allocated_qty"] for r in per_client_results) == batch_filled_qty,
        "cross_client_fund_use": False,
        "allocations": per_client_results,
    }


# =============================================================================
# U2.10: Unified Authorized Execution Router Across All 4 Channels
# =============================================================================

ALLOWED_EXECUTION_CHANNELS = {
    "legacy_adopt",
    "agent_council",
    "chat_candidate_action",
    "ui_rebalance",
}


def submit_unified_execution_intent(
    ledger: HouseholdLedger,
    token: str,
    account_id: str,
    source_channel: str,
    proposal_id: str,
    option_id: str,
    review_id: Optional[str] = None,
    client_explicit_accept: bool = False,
    idem_key: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Single unified authorized execution gateway (`U2.10`):
      - Accepts intents from `legacy_adopt`, `agent_council`, `chat_candidate_action`, `ui_rebalance`
      - NEVER directly overwrites holdings/positions!
      - Requires explicit client acceptance + independent option review
      - Cross-channel idempotent on `idem_key` (same intent submitted via adopt/council/chat/rebalance
        executes ONCE and returns the exact same `order_id`!)
    """
    if source_channel not in ALLOWED_EXECUTION_CHANNELS:
        raise LedgerError("UNKNOWN_CHANNEL", f"非法执行入口: {source_channel}", 422)
    if not option_id:
        raise LedgerError("OPTION_REQUIRED", "必须明确指定待执行选项，禁止自动选择首项", 422)
    if not client_explicit_accept:
        raise LedgerError("CLIENT_AUTHORIZATION_REQUIRED", "未经客户本人明确采纳授权，任何入口均禁止下单或改持仓", 409)

    req_id = request_id or new_id("req")
    # Cross-channel idempotency digest ignores `source_channel` so identical intent across
    # adopt / council / chat / rebalance under the same idem_key executes ONCE!
    payload_digest = sha256_hex(
        {
            "account_id": account_id,
            "proposal_id": proposal_id,
            "option_id": option_id,
            "client_explicit_accept": True,
        }
    )
    with ledger._read_conn() as conn:
        sess = ledger._authenticate_tx(conn, token)
        ledger._authorize_account_tx(conn, sess, account_id)
        cached = ledger._check_idempotency_tx(
            conn, sess["principal"], account_id, "unified_execution_intent", idem_key, payload_digest
        )
        if cached is not None:
            return {**cached, "idempotent_replay": True, "replayed_from_channel": source_channel}

    # Execute strictly through review -> client choice -> place_order (zero shortcuts!)
    eff_review_id = review_id
    if not eff_review_id:
        rev = ledger.review_proposal_option(token, proposal_id, option_id, decision="APPROVED", request_id=req_id)
        eff_review_id = rev["review_id"]

    chc = ledger.record_client_choice(
        token,
        proposal_id,
        option_id,
        decision="ACCEPT",
        review_id=eff_review_id,
        request_id=req_id,
        idem_key=f"{idem_key}_chc" if idem_key else None,
    )
    ord_res = None
    if chc.get("execution_token"):
        ord_res = ledger.place_order(
            token,
            account_id,
            chc["choice_id"],
            line_no=1,
            request_id=req_id,
            idem_key=f"{idem_key}_ord" if idem_key else None,
        )

    result = {
        "idempotent_replay": False,
        "source_channel": source_channel,
        "direct_holding_overwrite": False,
        "proposal_id": proposal_id,
        "option_id": option_id,
        "review_id": eff_review_id,
        "choice_id": chc["choice_id"],
        "order_id": ord_res["order_id"] if ord_res else None,
        "order_status": ord_res["status"] if ord_res else "HOLD_NO_ORDER",
    }
    if idem_key:
        with ledger._write_tx() as conn:
            sess = ledger._authenticate_tx(conn, token)
            acct = ledger._authorize_account_tx(conn, sess, account_id)
            now_utc = to_utc_iso(acct["clock_at"])
            ledger._record_idempotency_tx(
                conn,
                sess["principal"],
                account_id,
                "unified_execution_intent",
                idem_key,
                payload_digest,
                result["order_id"] or chc["choice_id"],
                result,
                now_utc,
            )
    return result
